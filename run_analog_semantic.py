#!/usr/bin/env python3
"""
run_analog_semantic.py - Analog 通道模擬（雙端語意）
修復版：添加功率診斷 + 支持真實 Analog SIC 模型 + 兼容新飽和邏輯

流程：
  1. 載入本地 TX（自干擾源）- bridge_tx/
  2. 載入遠端 TX（期望信號）- bridge_tx_remote/
  3. ✅ 檢查信號相關性（避免 Digital SIC 誤判）
  4. 模擬 full-duplex 接收：主通道 + RSI 通道 + Analog SIC
  5. 🔧 添加功率診斷，驗證 RSI_SCALE 是否真正起作用
  6. 輸出到 bridge/ 供 Digital SIC 使用

配置檔：config.py
"""

import numpy as np
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

import config as C
from sdd_channel_model import simulate_full_receive_signal


def load_tx_signal(bridge_tx_dir='bridge_tx'):
    """
    載入 TX 信號
    
    Returns:
        x_tx: 複數符號 [N]
        meta_tx: TX 元數據
    """
    bridge_tx_path = Path(bridge_tx_dir)
    
    x_tx = np.load(bridge_tx_path / 'x_tx.npy')
    
    with open(bridge_tx_path / 'meta_tx.json', 'r') as f:
        meta_tx = json.load(f)
    
    if not np.iscomplexobj(x_tx):
        raise ValueError(f"{bridge_tx_dir}/x_tx.npy 必須是複數符號")
    
    return x_tx, meta_tx


def check_signal_correlation(x_self, x_remote, max_samples=8192):
    """
    ✅ 檢查兩個信號的相關性
    
    高相關性會導致 Digital SIC 無法區分自干擾和期望信號
    
    Args:
        x_self: 本地信號
        x_remote: 遠端信號
        max_samples: 用於計算的最大樣本數
    
    Returns:
        rho: 相關係數 |ρ| ∈ [0, 1]
        warning: 是否需要警告
    """
    n = min(len(x_self), len(x_remote), max_samples)
    xs = x_self[:n]
    xr = x_remote[:n]
    
    # 計算歸一化相關係數
    rho = np.abs(np.vdot(xs, xr)) / (np.linalg.norm(xs) * np.linalg.norm(xr) + 1e-12)
    
    # 判斷是否需要警告
    warning = rho > 0.1  # 經驗閾值
    
    return float(rho), warning


def save_analog_output(y_adc, y_si_after_analog, meta, output_dir='bridge'):
    """保存 Analog 階段輸出"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[保存] 輸出到 {output_dir}/")
    
    # 保存信號
    np.save(output_path / 'y_adc.npy', y_adc.astype(np.complex64))
    np.save(output_path / 'y_si_after_analog.npy', y_si_after_analog.astype(np.complex64))
    print(f"  ✓ y_adc.npy, y_si_after_analog.npy")
    
    # 保存元數據
    with open(output_path / 'meta.json', 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"  ✓ meta.json (供 Digital SIC 使用)")


def save_remote_metadata(meta_tx_remote, output_dir='bridge'):
    """保存遠端 TX 元數據（供 RX 解碼使用）"""
    output_path = Path(output_dir)
    
    with open(output_path / 'meta_tx_remote.json', 'w') as f:
        json.dump(meta_tx_remote, f, indent=2)
    print(f"  ✓ meta_tx_remote.json (供RX使用)")


def main():
    print("="*60)
    print("Analog 通道模擬 - 雙端語意（修復版 + 診斷）")
    print("="*60)
    
    # 配置
    SNR_DB = C.SNR_DB
    SIC_DB = C.SIC_DB_FIXED
    RSI_SCALE = C.RSI_SCALE
    
    # ========================================
    # 1. 載入本地 TX（自干擾源）
    # ========================================
    print(f"\n[1/4] 載入本地TX（自干擾源）...")
    
    x_self, meta_tx_self = load_tx_signal('bridge_tx')
    
    print(f"  ✓ 本地信號: {len(x_self)} 符號, 功率={np.mean(np.abs(x_self)**2):.6f}")
    
    # ========================================
    # 2. 載入遠端 TX（期望信號）
    # ========================================
    print(f"\n[2/4] 載入遠端TX（期望信號）...")
    
    x_remote, meta_tx_remote = load_tx_signal('bridge_tx_remote')
    
    print(f"  ✓ 遠端信號: {len(x_remote)} 符號, 功率={np.mean(np.abs(x_remote)**2):.6f}")
    
    # ========================================
    # ✅ 3. 檢查信號相關性（關鍵診斷）
    # ========================================
    print(f"\n[3/4] 檢查信號相關性...")
    print(f"{'='*60}")
    print(f"目的: 確保 Digital SIC 能區分自干擾和期望信號")
    print(f"建議: 相關係數 |ρ| < 0.1")
    print(f"{'='*60}")
    
    rho, needs_warning = check_signal_correlation(x_self, x_remote, max_samples=8192)
    
    print(f"\n  相關係數: |ρ| = {rho:.6f}")
    
    if needs_warning:
        print(f"\n  ⚠️  【警告】相關性過高！")
        print(f"  ")
        print(f"  可能導致 Digital SIC 把遠端信號誤判為自干擾")
        print(f"  ")
        print(f"  建議修正方案：")
        print(f"    1. 換用更不相關的圖片（如 kodim01 vs kodim24）")
        print(f"    2. 在其中一端添加隨機擾碼（符號乘以 ±1, ±j）")
        print(f"    3. 使用不同的 NTSCC 編碼器參數")
        print(f"  ")
        print(f"  ⚠️  繼續執行可能導致 Digital_supp 為負值")
    else:
        print(f"  ✅ 相關性良好！Digital SIC 應能正常工作")
    
    print(f"{'='*60}\n")
    
    # ========================================
    # 4. 通道模擬（使用修復版）
    # ========================================
    print(f"[4/4] 通道模擬...")
    print(f"  配置: SNR={SNR_DB}dB, SIC={SIC_DB}dB, RSI_SCALE={RSI_SCALE}")
    
    # 確保長度一致
    n_min = min(len(x_self), len(x_remote))
    x_self = x_self[:n_min]
    x_remote = x_remote[:n_min]
    
    # 執行通道模擬（使用真實的 Analog SIC 模型，禁用 PA 避免飽和）
    rx_out = simulate_full_receive_signal(
        x_remote=x_remote,
        x_self=x_self,
        snr_db=SNR_DB,
        rsi_scale=RSI_SCALE,
        sic_db=SIC_DB,
        use_realistic_analog_sic=True,  # 🔧 啟用真實模型
        enable_pa_nonlinearity=False    # 🔧 禁用 PA 以避免飽和（測試用）
    )
    
    # 提取信號
    y_main = rx_out['y_main']
    y_si_before = rx_out['y_rsi_before_analog']
    y_si_after = rx_out['y_rsi_after_analog']
    noise_var = rx_out['noise_var']
    analog_sic_info = rx_out['analog_sic_info']
    
    # 合成 ADC 輸出
    y_adc = (y_main + y_si_after).astype(np.complex64)
    
    print(f"  ✓ y_adc 已生成")
    
    # ========================================
    # 🔬 功率診斷（新增）
    # ========================================
    P_main = float(np.mean(np.abs(y_main)**2))
    P_si_before = float(np.mean(np.abs(y_si_before)**2))
    P_si_after = float(np.mean(np.abs(y_si_after)**2))
    Pn = float(noise_var)
    
    print(f"\n{'='*60}")
    print(f"🔬 功率診斷")
    print(f"{'='*60}")
    print(f"  P_main (期望):     {P_main:.6e}  (參考基準)")
    print(f"  P_si_before (RSI): {P_si_before:.6e}  (×{P_si_before/P_main:.1f} 主信號)")
    print(f"  P_si_after (殘餘): {P_si_after:.6e}  (×{P_si_after/P_main:.2e} 主信號)")
    print(f"  Pn (噪聲):         {Pn:.6e}")
    print(f"")
    print(f"  SI/Signal 比 (before): {10*np.log10(P_si_before/P_main):.2f} dB")
    print(f"  SI/Signal 比 (after):  {10*np.log10(P_si_after/P_main):.2f} dB")
    
    # 🔧 Analog SIC 工作狀態（兼容新舊兩種邏輯）
    if analog_sic_info['use_realistic_model']:
        print(f"\n  Analog SIC 狀態:")
        print(f"    目標抑制: {analog_sic_info['target_suppression_db']:.2f} dB")
        print(f"    實際抑制: {analog_sic_info['actual_suppression_db']:.2f} dB")
        
        if analog_sic_info['saturated']:
            # 檢查使用哪種飽和模型
            if 'rsi_to_main_db' in analog_sic_info:
                # 新版本：基於 RSI/主信號比判斷飽和
                rsi_to_main = analog_sic_info['rsi_to_main_db']
                print(f"    ⚠️  RSI 太強，Analog SIC 已飽和！")
                print(f"    RSI/主信號比: {rsi_to_main:.2f} dB (超過閾值)")
                print(f"    說明: RSI 功率過大，抑制能力降低")
            elif 'residual_floor_db' in analog_sic_info and analog_sic_info['residual_floor_db'] is not None:
                # 舊版本：基於殘餘功率下限判斷飽和
                print(f"    ⚠️  已達到殘餘功率下限！")
                print(f"    下限設定: {analog_sic_info['residual_floor_db']:.2f} dB (相對主信號)")
                print(f"    說明: RSI 太強，Analog SIC 無法完全抑制")
            else:
                # 安全回退
                print(f"    ⚠️  Analog SIC 已飽和")
        else:
            print(f"    ✅ 正常工作（未飽和）")
    
    print(f"{'='*60}\n")
    
    # ========================================
    # 計算指標
    # ========================================
    
    # Analog Suppression（使用實際抑制量）
    Supp_analog = analog_sic_info['actual_suppression_db']
    
    # AA (Residual SI to Noise ratio)
    AA = 10 * np.log10((P_si_after + 1e-18) / (Pn + 1e-18))
    
    # SINR before analog
    SINR_pre = 10 * np.log10(P_main / (P_si_before + Pn + 1e-18))
    
    # SINR after analog
    SINR_analog = 10 * np.log10(P_main / (P_si_after + Pn + 1e-18))
    
    # ========================================
    # 輸出報告
    # ========================================
    print(f"\n{'='*5} ANALOG SIC REPORT {'='*5}")
    print(f"功率: 期望={P_main:.3e}, SI_before={P_si_before:.3e}, SI_after={P_si_after:.3e}")
    print(f"Supp_analog = {Supp_analog:.2f} dB")
    print(f"AA = {AA:.2f} dB")
    print(f"SINR: {SINR_pre:.2f} → {SINR_analog:.2f} dB")
    
    # 添加相關性信息到報告
    if needs_warning:
        print(f"\n⚠️  信號相關性: |ρ| = {rho:.4f} (過高！)")
    else:
        print(f"\n✓ 信號相關性: |ρ| = {rho:.4f} (良好)")
    
    # Analog SIC 飽和警告
    if analog_sic_info.get('saturated', False):
        print(f"\n⚠️  Analog SIC 已飽和！")
        print(f"   實際抑制 {Supp_analog:.2f} dB < 目標抑制 {SIC_DB:.2f} dB")
        print(f"   需要更強的 Digital SIC 來補償")
    
    # ========================================
    # 保存結果（確保所有類型都是 JSON 可序列化的）
    # ========================================
    
    # 🔧 轉換 analog_sic_info 為 JSON 友好格式（兼容新舊兩種版本）
    analog_sic_info_json = {
        'use_realistic_model': bool(analog_sic_info['use_realistic_model']),
        'saturated': bool(analog_sic_info['saturated']),
        'actual_suppression_db': float(analog_sic_info['actual_suppression_db']),
        'target_suppression_db': float(analog_sic_info['target_suppression_db']),
    }
    
    # 新版本：記錄 RSI/主信號比
    if 'rsi_to_main_db' in analog_sic_info:
        analog_sic_info_json['rsi_to_main_db'] = float(analog_sic_info['rsi_to_main_db'])
    
    # 舊版本：記錄殘餘功率下限（如果存在且非 None）
    if 'residual_floor_db' in analog_sic_info and analog_sic_info['residual_floor_db'] is not None:
        analog_sic_info_json['residual_floor_db'] = float(analog_sic_info['residual_floor_db'])
        if 'residual_floor_power' in analog_sic_info and analog_sic_info['residual_floor_power'] is not None:
            analog_sic_info_json['residual_floor_power'] = float(analog_sic_info['residual_floor_power'])
    
    meta = {
        'snr_db': float(SNR_DB),
        'sic_db': float(SIC_DB),
        'rsi_scale': float(RSI_SCALE),
        'Supp_analog': float(Supp_analog),
        'AA': float(AA),
        'SINR_pre': float(SINR_pre),
        'SINR_analog': float(SINR_analog),
        'P_main': float(P_main),
        'P_si_before_analog': float(P_si_before),
        'P_si_after_analog': float(P_si_after),
        'noise_var': float(noise_var),
        'amp_scale': 1.0,
        'channel_info': rx_out['channel_info'],
        # ✅ 添加相關性信息
        'signal_correlation': {
            'rho': float(rho),
            'warning': bool(needs_warning),
            'note': 'High correlation may cause Digital SIC to misidentify desired signal as interference'
        },
        # 🔧 添加 Analog SIC 工作狀態（已轉換為 JSON 友好格式，兼容新舊版本）
        'analog_sic_info': analog_sic_info_json,
    }
    
    save_analog_output(y_adc, y_si_after, meta, output_dir='bridge')
    save_remote_metadata(meta_tx_remote, output_dir='bridge')
    
    print("="*60)


if __name__ == "__main__":
    main()