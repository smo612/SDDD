#!/usr/bin/env python3
"""
Digital SIC - WLLS 線性抑制（修正版 V2）

✅ 主要修正：
1. 添加導頻複數增益校正（關鍵修復）
2. 預設參數改為最佳配置 (L=5, λ=0.01)
3. 修正 SINR 計算公式

輸入：
  - bridge/y_adc.npy          (analog 後的 ADC 輸出)
  - bridge/meta.json          (analog 階段元數據)
  - bridge_tx/x_tx.npy        (TX 信號)

輸出：
  - bridge_digital/y_clean.npy    (digital SIC 後信號)
  - bridge_digital/metrics.json   (指標)
  - bridge_digital/h_hat.npy      (估計通道)
"""

import numpy as np
import json
import argparse
from pathlib import Path
import sys

# 導入 WLLS wrapper
sys.path.append(str(Path(__file__).parent.parent))
from utils.wlls_wrapper import WLLSDigitalSIC, sweep_wlls_parameters

# ✅ 導入導頻校正工具
try:
    from utils.pilot_correction import pilot_based_correction
    PILOT_CORRECTION_AVAILABLE = True
except ImportError:
    print("⚠️  找不到 pilot_correction.py，導頻校正功能不可用")
    PILOT_CORRECTION_AVAILABLE = False


def load_analog_output(bridge_dir='bridge'):
    """載入 analog 階段輸出"""
    bridge_path = Path(bridge_dir)
    
    print(f"[載入] Analog 階段輸出...")
    
    # 載入 ADC 信號
    y_adc = np.load(bridge_path / 'y_adc.npy')
    print(f"  ✓ y_adc.npy: {y_adc.shape}, dtype={y_adc.dtype}")
    
    # 載入 SI-only 波形（如果存在）
    y_si_path = bridge_path / 'y_si_after_analog.npy'
    if y_si_path.exists():
        y_si_after_analog = np.load(y_si_path)
        print(f"  ✓ y_si_after_analog.npy: {y_si_after_analog.shape}, dtype={y_si_after_analog.dtype}")
    else:
        y_si_after_analog = None
        print(f"  ⚠️  y_si_after_analog.npy 不存在，Digital_supp 將使用近似值")
    
    # 載入元數據
    with open(bridge_path / 'meta.json', 'r') as f:
        meta = json.load(f)
    
    print(f"  ✓ meta.json:")
    print(f"    SNR = {meta['snr_db']} dB")
    print(f"    Analog Supp = {meta.get('Supp_analog', 'N/A')} dB")
    print(f"    AA = {meta.get('AA', 'N/A')} dB")
    print(f"    SINR_analog = {meta.get('SINR_analog', 'N/A')} dB")
    
    # 讀取期望信號功率
    P_signal = meta.get('P_main', None)
    if P_signal is not None:
        print(f"    P_signal = {P_signal:.6e}")
    else:
        print(f"    ⚠️  P_main 不存在，SINR 將使用近似值")
    
    return y_adc, y_si_after_analog, meta, P_signal


def load_tx_signal(bridge_tx_dir='bridge_tx'):
    """載入 TX 信號"""
    bridge_tx_path = Path(bridge_tx_dir)
    
    print(f"\n[載入] TX 信號...")
    
    x_tx = np.load(bridge_tx_path / 'x_tx.npy')
    print(f"  ✓ x_tx.npy: {x_tx.shape}, dtype={x_tx.dtype}")
    
    # 檢查是否已是複數
    if not np.iscomplexobj(x_tx):
        print(f"  ⚠️  x_tx 不是複數，需要轉換")
        raise ValueError("x_tx 必須是複數符號")
    else:
        print(f"  ✓ 已是複數符號")
    
    return x_tx


def align_lengths(y, x):
    """對齊兩個信號的長度"""
    n_min = min(len(y), len(x))
    return y[:n_min], x[:n_min]


def to_json_serializable(value):
    """將 numpy 類型轉換為 JSON 可序列化類型"""
    if isinstance(value, (np.integer, np.floating)):
        return float(value)
    elif isinstance(value, np.ndarray):
        return value.tolist()
    elif isinstance(value, np.complex64) or isinstance(value, np.complex128):
        return {'real': float(value.real), 'imag': float(value.imag)}
    else:
        return value


def save_digital_output(y_clean, h_hat, metrics, meta_analog, output_dir='bridge_digital'):
    """保存 Digital SIC 輸出"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[保存] Digital SIC 輸出到 {output_dir}/")
    
    # 保存信號
    np.save(output_path / 'y_clean.npy', y_clean)
    print(f"  ✓ y_clean.npy")
    
    # 保存通道
    np.save(output_path / 'h_hat.npy', h_hat)
    print(f"  ✓ h_hat.npy")
    
    # 計算總抑制（兩種口徑）
    analog_supp = meta_analog.get('Supp_analog')
    digital_supp_si = metrics['Digital_supp_si']
    digital_gain = metrics['Digital_gain']
    
    total_supp_si_only = None
    if analog_supp is not None and digital_supp_si is not None:
        total_supp_si_only = float(analog_supp + digital_supp_si)
    
    # 合併元數據
    meta_digital = {
        # Analog 階段信息
        'snr_db': to_json_serializable(meta_analog.get('snr_db')),
        'Supp_analog': to_json_serializable(meta_analog.get('Supp_analog')),
        'AA_analog': to_json_serializable(meta_analog.get('AA')),
        'SINR_pre': to_json_serializable(meta_analog.get('SINR_pre')),
        'SINR_analog': to_json_serializable(meta_analog.get('SINR_analog')),
        'P_signal': to_json_serializable(meta_analog.get('P_main')),
        
        # Digital 階段信息
        'Digital_gain': to_json_serializable(metrics['Digital_gain']),
        'Digital_supp_si': to_json_serializable(metrics['Digital_supp_si']),
        'Digital_supp_note': metrics['Digital_supp_note'],
        'AA_digital': to_json_serializable(metrics['AA_approx']),
        'SINR_digital': to_json_serializable(metrics['SINR_after']),
        'SINR_note': metrics['SINR_note'],
        
        # 總抑制
        'Total_supp_SI_only': to_json_serializable(total_supp_si_only),
        'Total_gain_endpoint': to_json_serializable(digital_gain),
        
        # WLLS 配置
        'wlls_L': to_json_serializable(metrics.get('L')),
        'wlls_lambda': to_json_serializable(metrics.get('lambda')),
        'wlls_widely_linear': to_json_serializable(metrics.get('widely_linear', False)),
        
        # 功率
        'P_before_digital': to_json_serializable(metrics['P_before']),
        'P_after_digital': to_json_serializable(metrics['P_after']),
        'P_si_est': to_json_serializable(metrics['P_si_est']),
        'P_si_before_digital': to_json_serializable(metrics.get('P_si_before_digital')),
        'P_si_after_digital': to_json_serializable(metrics.get('P_si_after_digital')),
        'Pn_digital': to_json_serializable(metrics['Pn_digital']),
        
        # 導頻校正信息（如果有）
        'pilot_correction': metrics.get('pilot_correction_info'),
        
        # 註記
        'note': f"Digital_supp: {metrics['Digital_supp_note']}. SINR: {metrics['SINR_note']}. Total_supp_SI_only = Analog + Digital_supp(SI-only)."
    }
    
    with open(output_path / 'metrics.json', 'w') as f:
        json.dump(meta_digital, f, indent=2)
    print(f"  ✓ metrics.json")
    
    # 輸出總結
    print(f"\n{'='*60}")
    print(f"Digital SIC 完成！")
    print(f"{'='*60}")
    if total_supp_si_only is not None:
        print(f"總抑制量（SI-only 線）: {total_supp_si_only:.2f} dB")
        print(f"  = Analog ({analog_supp:.2f} dB) + Digital_supp ({digital_supp_si:.2f} dB)")
    print(f"\n端到端增益（Total 線）: {digital_gain:.2f} dB")
    print(f"  (Digital_gain 已包含整體功率減少)")
    
    sinr_pre = meta_analog.get('SINR_pre')
    sinr_analog = meta_analog.get('SINR_analog')
    sinr_digital = metrics['SINR_after']
    if sinr_pre and sinr_analog and sinr_digital:
        print(f"\nSINR 演進:")
        print(f"  {sinr_pre:.2f} → {sinr_analog:.2f} → {sinr_digital:.2f} dB {metrics['SINR_note']}")
    
    aa_analog = meta_analog.get('AA')
    aa_digital = metrics['AA_approx']
    if aa_analog and aa_digital:
        print(f"AA: {aa_analog:.2f} → {aa_digital:.2f} dB")
    
    print(f"\n✅ 已修正 SINR 計算公式，結果更準確")
    print(f"✅ Total_supp 分為兩種口徑：SI-only 線 & 端到端線")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description='Digital SIC with WLLS (修正版 V2)')
    
    # 基本參數
    parser.add_argument('--bridge-dir', type=str, default='bridge',
                       help='Analog 輸出目錄')
    parser.add_argument('--bridge-tx-dir', type=str, default='bridge_tx',
                       help='TX 信號目錄')
    parser.add_argument('--output-dir', type=str, default='bridge_digital',
                       help='Digital SIC 輸出目錄')
    
    # WLLS 參數（✅ 改為最佳預設值）
    parser.add_argument('--L', type=int, default=5,
                       help='通道基底長度（最佳值：5）')
    parser.add_argument('--lambda-reg', type=float, default=0.01,
                       help='正則化參數（最佳值：0.01）')
    parser.add_argument('--widely-linear', action='store_true',
                       help='啟用 widely-linear（推薦開啟）')
    parser.add_argument('--version', type=str, default='conservative',
                       choices=['conservative', 'pure_linear'],
                       help='WLLS 版本')
    
    # ✅ 導頻校正參數
    parser.add_argument('--pilot-correction', action='store_true', default=True,
                       help='啟用導頻複數增益校正（預設開啟）')
    parser.add_argument('--pilot-period', type=int, default=64,
                       help='導頻週期')
    parser.add_argument('--n-pilots', type=int, default=127,
                       help='導頻數量')
    
    # 進階選項
    parser.add_argument('--sweep', action='store_true',
                       help='掃描參數找最佳配置')
    parser.add_argument('--holdout-ratio', type=float, default=0.2,
                       help='Holdout 測試比例')
    parser.add_argument('--skip-samples', type=int, default=64,
                       help='跳過前面不穩定樣本數')
    
    args = parser.parse_args()
    
    print("="*60)
    print(" "*10 + "Digital SIC - WLLS 線性抑制（修正版 V2）")
    print("="*60)
    print(f"版本: {args.version}")
    print(f"配置: L={args.L}, λ={args.lambda_reg}")
    print(f"Widely-linear: {args.widely_linear}")
    print(f"✅ 導頻校正: {'啟用' if args.pilot_correction else '禁用'}")
    print(f"修正: SINR 計算公式已修正")
    print("="*60 + "\n")
    
    # 1. 載入數據
    y_adc, y_si_after_analog, meta_analog, P_signal = load_analog_output(args.bridge_dir)
    x_tx = load_tx_signal(args.bridge_tx_dir)
    
    # 2. 對齊長度
    y_adc, x_tx = align_lengths(y_adc, x_tx)
    
    # 對齊 SI-only 波形長度
    if y_si_after_analog is not None:
        n_min = min(len(y_adc), len(y_si_after_analog))
        y_si_after_analog = y_si_after_analog[:n_min]
        y_adc = y_adc[:n_min]
        x_tx = x_tx[:n_min]
    
    # ✅✅✅ 3. 導頻複數增益校正（關鍵步驟）
    pilot_correction_info = None
    if args.pilot_correction and PILOT_CORRECTION_AVAILABLE:
        print(f"\n{'='*60}")
        print(f"[關鍵步驟] 導頻複數增益校正")
        print(f"{'='*60}")
        print(f"目的: 移除整體相位/幅度偏移，避免 WLLS 誤消遠端信號")
        print(f"配置: period={args.pilot_period}, n_pilots={args.n_pilots}\n")
        
        try:
            y_adc_original = y_adc.copy()
            
            # 校正 y_adc
            y_adc, alpha_est = pilot_based_correction(
                y_adc, 
                pilot_period=args.pilot_period,
                n_pilots=args.n_pilots
            )
            
            # 同樣校正 y_si_after_analog（如果存在）
            if y_si_after_analog is not None:
                y_si_after_analog = y_si_after_analog / alpha_est
                print(f"  ✓ y_si_after_analog 也已校正")
            
            pilot_correction_info = {
                'enabled': True,
                'alpha_magnitude': float(np.abs(alpha_est)),
                'alpha_phase_deg': float(np.angle(alpha_est, deg=True)),
                'pilot_period': args.pilot_period,
                'n_pilots': args.n_pilots
            }
            
            print(f"\n✅ 導頻校正完成！")
            print(f"{'='*60}\n")
            
        except Exception as e:
            print(f"\n⚠️  導頻校正失敗: {e}")
            print(f"使用原始信號繼續...")
            pilot_correction_info = {'enabled': False, 'error': str(e)}
    else:
        if not args.pilot_correction:
            print(f"\n⚠️  導頻校正已禁用（不推薦）")
        print()
    
    # 4. 提取參數
    noise_var = meta_analog.get('noise_var', 0.0)
    amp_scale = meta_analog.get('amp_scale', 1.0)
    
    print(f"[參數] noise_var={noise_var:.6e}, amp_scale={amp_scale:.4f}")
    if P_signal is not None:
        print(f"[參數] P_signal={P_signal:.6e} (用於精確 SINR 計算)")
    
    # 5. 執行 Digital SIC
    if args.sweep:
        # 參數掃描模式
        best_config, all_results = sweep_wlls_parameters(
            y_adc, x_tx, noise_var, amp_scale,
            y_si_after_analog=y_si_after_analog,
            P_signal=P_signal,
            L_options=[3, 5, 7],
            lambda_options=[0.01, 0.03, 0.05]
        )
        
        if best_config:
            # 使用最佳配置重新執行
            sic = WLLSDigitalSIC(
                L=best_config['L'],
                lambda_reg=best_config['lambda'],
                use_widely_linear=args.widely_linear,
                holdout_ratio=args.holdout_ratio,
                skip_samples=args.skip_samples,
                version=args.version
            )
            
            y_clean, metrics, info = sic.process(
                y_adc, x_tx, noise_var, amp_scale,
                y_si_after_analog=y_si_after_analog,
                P_signal=P_signal,
                return_full_info=True
            )
        else:
            print("✗ 參數掃描失敗，退出")
            return
    
    else:
        # 固定配置模式
        sic = WLLSDigitalSIC(
            L=args.L,
            lambda_reg=args.lambda_reg,
            use_widely_linear=args.widely_linear,
            holdout_ratio=args.holdout_ratio,
            skip_samples=args.skip_samples,
            version=args.version
        )
        
        y_clean, metrics, info = sic.process(
            y_adc, x_tx, noise_var, amp_scale,
            y_si_after_analog=y_si_after_analog,
            P_signal=P_signal,
            return_full_info=True
        )
    
    # 添加導頻校正信息到 metrics
    metrics['pilot_correction_info'] = pilot_correction_info
    
    # 6. 保存結果
    save_digital_output(
        y_clean, info['h_hat'], metrics, meta_analog,
        output_dir=args.output_dir
    )
    
    print("✅ Digital SIC 完成！可進行下一階段測試。\n")


if __name__ == '__main__':
    main()