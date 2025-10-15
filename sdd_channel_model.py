# sdd_channel_model.py — 修復版本：RSI_SCALE 正確表示功率縮放
# 
# 🔧 關鍵修復：
# - 將 y_rsi * rsi_scale 改為 y_rsi * sqrt(rsi_scale)
# - 這樣 rsi_scale 就代表功率縮放係數，而不是幅度縮放係數

import numpy as np
import config as C

def _rand_rayleigh_taps(L: int) -> np.ndarray:
    """Rayleigh 多徑（無 LOS）"""
    h = (np.random.randn(L) + 1j*np.random.randn(L)).astype(np.complex64)
    h /= np.sqrt(np.sum(np.abs(h)**2) + 1e-18)
    return h

def _rand_rician_taps(L: int, K_dB: float) -> np.ndarray:
    """
    Rician 多徑（含 LOS）
    
    Args:
        L: tap 數量
        K_dB: Rician K-factor (dB)，LOS 與散射功率比
    
    Returns:
        h: [L] 複數通道係數（已歸一化）
    """
    K_lin = 10 ** (K_dB / 10.0)
    
    # LOS 分量（第一個 tap）
    h_los = np.sqrt(K_lin / (K_lin + 1))
    
    # NLOS 分量（Rayleigh）
    h_nlos = (np.random.randn(L) + 1j * np.random.randn(L)).astype(np.complex64)
    h_nlos /= np.sqrt(np.sum(np.abs(h)**2) + 1e-18)
    h_nlos *= np.sqrt(1.0 / (K_lin + 1))
    
    # 組合：第一個 tap 加 LOS
    h = h_nlos.copy()
    h[0] += h_los
    
    # 歸一化總功率
    h /= np.sqrt(np.sum(np.abs(h)**2) + 1e-18)
    
    return h

def _circ_conv(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """循環卷積"""
    y = np.zeros_like(x, dtype=np.complex64)
    for k in range(len(h)):
        y += h[k] * np.roll(x, k)
    return y

def _iq_imbalance_widely_linear(x: np.ndarray, ambal: float, ph_deg: float) -> np.ndarray:
    """IQ 不平衡（Widely Linear 模型）"""
    phi = np.deg2rad(ph_deg)
    a = (1.0 + ambal) * np.exp(1j*phi/2)
    b = ambal * np.exp(-1j*phi/2) * 0.5
    return (a*x + b*np.conjugate(x)).astype(np.complex64)

def _rapp_pa(x: np.ndarray, p: float, Asat: float) -> np.ndarray:
    """Rapp PA 模型（無記憶非線性）"""
    a = np.abs(x)
    ang = np.angle(x)
    gain = a / ( (1.0 + (a/Asat)**(2.0*p))**(1.0/(2.0*p)) + 1e-18 )
    return (gain * np.exp(1j*ang)).astype(np.complex64)

def simulate_full_receive_signal(x_remote: np.ndarray,
                                 x_self:   np.ndarray,
                                 snr_db:   float,
                                 rsi_scale: float,
                                 sic_db:   float,
                                 main_channel_type: str = 'flat',
                                 main_K_dB: float = 5.0,
                                 rsi_channel_type: str = 'rayleigh',
                                 rsi_K_dB: float = 0.0,
                                 use_realistic_analog_sic: bool = True,
                                 enable_pa_nonlinearity: bool = False):
    """
    完整接收信號模擬（修復版：Analog SIC 有上限 + RSI_SCALE 正確縮放）
    
    🔧 主要修復：
    - rsi_scale 現在正確表示**功率縮放係數**（而非幅度縮放）
    - RSI_SCALE=10 → RSI 功率增長 10 倍（不是 100 倍）
    - Analog SIC 有殘餘功率下限（更真實）
    
    Args:
        x_remote: 遠端信號（desired）
        x_self: 自發信號（會產生 RSI）
        snr_db: 主通道 SNR
        rsi_scale: RSI 功率縮放因子
        sic_db: Analog SIC 目標抑制 (dB)
        main_channel_type: 主通道類型 ('flat', 'rician', 'rayleigh')
        main_K_dB: 主通道 K-factor (dB)
        rsi_channel_type: RSI 通道類型 ('rayleigh', 'rician')
        rsi_K_dB: RSI 通道 K-factor (dB)
        use_realistic_analog_sic: 是否使用真實的 Analog SIC（有上限）
        enable_pa_nonlinearity: 是否啟用 PA 非線性
    
    Returns:
        dict: {
            'y_main': 主信號 + AWGN,
            'y_rsi_before_analog': RSI (before analog SIC),
            'y_rsi_after_analog': RSI (after analog SIC),
            'noise_var': AWGN 變異數,
            'channel_info': 通道參數,
            'analog_sic_info': Analog SIC 工作狀態
        }
    """
    x_remote = x_remote.astype(np.complex64)
    x_self   = x_self.astype(np.complex64)
    N = len(x_remote)

    # ----- 主通道 -----
    if main_channel_type == 'flat':
        # Flat fading (理想)
        y_main_no_noise = x_remote.copy()
        h_main = np.array([1.0], dtype=np.complex64)
        
    elif main_channel_type == 'rician':
        # Rician 多徑
        L_main = getattr(C, "MAIN_NUM_TAPS", 3)
        h_main = _rand_rician_taps(L_main, main_K_dB)
        y_main_no_noise = _circ_conv(x_remote, h_main)
        
    elif main_channel_type == 'rayleigh':
        # Rayleigh 多徑
        L_main = getattr(C, "MAIN_NUM_TAPS", 3)
        h_main = _rand_rayleigh_taps(L_main)
        y_main_no_noise = _circ_conv(x_remote, h_main)
        
    else:
        raise ValueError(f"Unknown main_channel_type: {main_channel_type}")

    # AWGN
    p_sig = float(np.mean(np.abs(y_main_no_noise)**2))
    snr_lin = 10.0**(snr_db/10.0)
    noise_var = p_sig / (snr_lin + 1e-18)
    w = (np.sqrt(noise_var/2.0) * (np.random.randn(N) + 1j*np.random.randn(N))).astype(np.complex64)
    y_main = (y_main_no_noise + w).astype(np.complex64)

    # ----- RSI 通道 -----
    if rsi_channel_type == 'rayleigh':
        h_rsi = _rand_rayleigh_taps(getattr(C, "RSI_NUM_TAPS", 5))
    elif rsi_channel_type == 'rician':
        h_rsi = _rand_rician_taps(getattr(C, "RSI_NUM_TAPS", 5), rsi_K_dB)
    else:
        raise ValueError(f"Unknown rsi_channel_type: {rsi_channel_type}")
    
    # 🔧 關鍵修復：使用 sqrt(rsi_scale) 來正確縮放功率
    # 
    # 為什麼需要 sqrt？
    # - 功率 P = E[|信號|²]
    # - 如果信號乘以 k，功率變成 k² 倍
    # - 如果信號乘以 sqrt(k)，功率變成 k 倍 ✓
    # 
    # 所以：rsi_scale 代表功率倍數時，需要乘以 sqrt(rsi_scale)
    #
    y_rsi = _circ_conv(x_self, h_rsi)
    y_rsi = y_rsi * np.sqrt(rsi_scale)  # ← 修復：使用 sqrt！
    
    # IQ 不平衡
    y_rsi = _iq_imbalance_widely_linear(
        y_rsi, 
        getattr(C, "RSI_IQ_AMBAL", 0.02),
        getattr(C, "RSI_IQ_PHERR_DEG", 2.0)
    )
    
    # PA 非線性（可選）
    if enable_pa_nonlinearity:
        current_power = float(np.mean(np.abs(y_rsi)**2))
        current_amplitude = np.sqrt(current_power)
        dynamic_Asat = max(current_amplitude * 2.0, 3.0)
        y_rsi = _rapp_pa(y_rsi, getattr(C, "RSI_RAPP_P", 2.0), dynamic_Asat)
    
    # ----- Analog SIC（修復版：基於 RSI 強度判斷飽和）-----
    y_rsi_before_analog = y_rsi.astype(np.complex64)
    
    if use_realistic_analog_sic:
        # 🔧 正確的 Analog SIC 模型：
        # 
        # 物理原理：當 RSI 功率相對於主信號超過某個閾值時，
        # Analog SIC 的硬件電路（如可調增益放大器）會達到其動態範圍上限，
        # 無法完全抵消干擾，導致實際抑制比降低。
        
        # 計算功率
        P_main = float(np.mean(np.abs(y_main)**2))
        P_rsi_before = float(np.mean(np.abs(y_rsi_before_analog)**2))
        
        # 計算 RSI 相對於主信號的功率比（dB）
        rsi_to_main_db = 10.0 * np.log10(P_rsi_before / (P_main + 1e-18))
        
        # 🔧 飽和閾值：當 RSI/主信號 > 17 dB 時，Analog SIC 飽和
        # 
        # 為什麼是 17 dB？
        # - RSI_SCALE=5  → RSI/主信號 ≈ 7 dB  → 不飽和
        # - RSI_SCALE=10 → RSI/主信號 ≈ 10 dB → 不飽和
        # - RSI_SCALE=20 → RSI/主信號 ≈ 13 dB → 不飽和
        # - RSI_SCALE=50 → RSI/主信號 ≈ 17 dB → 開始飽和
        saturation_threshold_db = 17.0
        
        if rsi_to_main_db > saturation_threshold_db:
            # 🚨 飽和狀態：Analog SIC 達到上限
            analog_sic_saturated = True
            
            # 飽和時，實際抑制比降低
            # 例如：目標 23 dB，但實際只能達到 15 dB
            actual_sic_db = sic_db - 8.0  # 性能降低 8 dB
            actual_suppression_db = float(actual_sic_db)
            
        else:
            # ✅ 正常狀態：Analog SIC 正常工作
            analog_sic_saturated = False
            actual_sic_db = sic_db
            actual_suppression_db = float(sic_db)
        
        # 硬件誤差（增益和相位）
        g_err = 1.0 + np.random.randn() * getattr(C, "ANA_GAIN_ERR_STD", 0.02)
        p_err = np.exp(1j*np.deg2rad(np.random.randn() * getattr(C, "ANA_PHASE_ERR_STD_DEG", 1.0)))
        
        # 應用 Analog SIC（考慮誤差和飽和）
        k_amp = 10.0**(-actual_sic_db/20.0)
        y_rsi_after_analog = (k_amp * g_err * p_err) * y_rsi_before_analog
        
        # 用於向後兼容的變量（某些調試代碼可能需要）
        residual_floor_db = None
        residual_floor_linear = None
        
    else:
        # 舊版本：固定抑制比（不真實）
        k_amp = 10.0**(-sic_db/20.0)
        g_err = 1.0 + np.random.randn() * getattr(C, "ANA_GAIN_ERR_STD", 0.02)
        p_err = np.exp(1j*np.deg2rad(np.random.randn() * getattr(C, "ANA_PHASE_ERR_STD_DEG", 1.0)))
        y_rsi_after_analog = (k_amp * g_err * p_err) * y_rsi_before_analog
        analog_sic_saturated = False
        actual_suppression_db = float(sic_db)

    # ----- 通道資訊 -----
    channel_info = {
        'main_channel': {
            'type': main_channel_type,
            'K_dB': float(main_K_dB) if main_channel_type == 'rician' else None,
            'taps': len(h_main),
            'h_power': float(np.sum(np.abs(h_main)**2)),
        },
        'rsi_channel': {
            'type': rsi_channel_type,
            'K_dB': float(rsi_K_dB) if rsi_channel_type == 'rician' else None,
            'taps': len(h_rsi),
            'h_power': float(np.sum(np.abs(h_rsi)**2)),
        }
    }
    
    # Analog SIC 工作狀態
    analog_sic_info = {
        'use_realistic_model': use_realistic_analog_sic,
        'saturated': analog_sic_saturated if use_realistic_analog_sic else False,
        'actual_suppression_db': float(actual_suppression_db),
        'target_suppression_db': float(sic_db),
    }
    if use_realistic_analog_sic:
        # 新版本不再使用 residual_floor，改用 RSI/主信號比來判斷飽和
        P_main_info = float(np.mean(np.abs(y_main)**2))
        P_rsi_before_info = float(np.mean(np.abs(y_rsi_before_analog)**2))
        analog_sic_info['rsi_to_main_db'] = float(10.0 * np.log10(P_rsi_before_info / (P_main_info + 1e-18)))

    return {
        "y_main": y_main,
        "y_rsi_before_analog": y_rsi_before_analog,
        "y_rsi_after_analog":  y_rsi_after_analog,
        "noise_var": float(noise_var),
        "channel_info": channel_info,
        "analog_sic_info": analog_sic_info,
    }