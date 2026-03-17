import numpy as np
import pandas as pd
import neurokit2 as nk
import os
import glob
from scipy import signal
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 設定中文字體 (終端機顯示)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft JhengHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def safe_array(arr):
    """安全轉換為numpy array並過濾NaN"""
    if arr is None:
        return np.array([])
    arr = np.array(arr, dtype=float)
    if len(arr) == 0:
        return np.array([])
    # 過濾NaN值並轉換為整數索引
    valid_arr = arr[~np.isnan(arr)]
    return valid_arr.astype(int) if len(valid_arr) > 0 else np.array([])

def advanced_ecg_preprocessing(ecg_signal, fs=500):
    """
    ECG 預處理方法
    """
    # 1. 去除明顯異常值
    ecg_signal = np.clip(ecg_signal,
                         np.percentile(ecg_signal, 1),
                         np.percentile(ecg_signal, 99))

    # 2. 基線漂移移除
    def highpass_filter(data, cutoff, fs, order=2):
        nyq = 0.5 * fs
        normal_cutoff = cutoff / nyq
        b, a = butter(order, normal_cutoff, btype='high', analog=False)
        return filtfilt(b, a, data)
    baseline_removed = highpass_filter(ecg_signal, 0.5, fs)

    # 3. 雜訊濾除
    def lowpass_filter(data, cutoff, fs, order=2):
        nyq = 0.5 * fs
        normal_cutoff = cutoff / nyq
        b, a = butter(order, normal_cutoff, btype='low', analog=False)
        return filtfilt(b, a, data)
    noise_filtered = lowpass_filter(baseline_removed, 50, fs)

    return noise_filtered

def plot_filtering_comparison(original_signal, filtered_signal, sampling_rate, filename, file_index):
    """濾波前後對比圖"""
    time_axis = np.arange(len(original_signal)) / sampling_rate
    
    plt.figure(figsize=(15, 8))
    
    # 上圖：原始信號
    plt.subplot(2, 1, 1)
    plt.plot(time_axis, original_signal, 'b-', linewidth=1, alpha=0.8)
    plt.title(f'File {file_index+1}: {filename} - Original ECG Signal', fontsize=14)
    plt.xlabel('Time (seconds)', fontsize=12)
    plt.ylabel('Amplitude (mV)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 6)
    
    # 下圖：濾波後信號
    plt.subplot(2, 1, 2)
    plt.plot(time_axis, filtered_signal, 'g-', linewidth=1, alpha=0.8)
    plt.title(f'File {file_index+1}: {filename} - Filtered ECG Signal', fontsize=14)
    plt.xlabel('Time (seconds)', fontsize=12)
    plt.ylabel('Amplitude (mV)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 6)
    
    plt.tight_layout()
    plt.show()

def calculate_pr_interval_simple(p_peaks, r_peaks, sampling_rate):
    """簡化計算PR間期"""
    try:
        p_peaks = safe_array(p_peaks)
        r_peaks = safe_array(r_peaks)
        
        if len(p_peaks) == 0 or len(r_peaks) == 0:
            return np.nan
        
        pr_intervals = []
        
        # 方法1: 配對最近的P和R波
        for r_peak in r_peaks:
            preceding_p = p_peaks[p_peaks < r_peak]
            if len(preceding_p) > 0:
                closest_p = preceding_p[-1]
                pr_interval = (r_peak - closest_p) / sampling_rate
                if 0.08 <= pr_interval <= 0.35:
                    pr_intervals.append(pr_interval)
        
        # 方法2: 如果方法1失敗，使用順序配對
        if len(pr_intervals) == 0:
            min_len = min(len(p_peaks), len(r_peaks))
            for i in range(min_len):
                if p_peaks[i] < r_peaks[i]:
                    pr_interval = (r_peaks[i] - p_peaks[i]) / sampling_rate
                    if 0.08 <= pr_interval <= 0.35:
                        pr_intervals.append(pr_interval)
        
        return np.mean(pr_intervals) if len(pr_intervals) > 0 else np.nan
        
    except Exception:
        return np.nan

def calculate_qrs_width_simple(r_onsets, r_offsets, q_peaks, s_peaks, sampling_rate):
    """簡化計算QRS寬度"""
    try:
        # 方法1: 使用R波起始和結束點
        r_onsets = safe_array(r_onsets)
        r_offsets = safe_array(r_offsets)
        
        if len(r_onsets) > 0 and len(r_offsets) > 0:
            qrs_widths = []
            min_len = min(len(r_onsets), len(r_offsets))
            for i in range(min_len):
                width = (r_offsets[i] - r_onsets[i]) / sampling_rate
                if 0.04 <= width <= 0.25:
                    qrs_widths.append(width)
            if len(qrs_widths) > 0:
                return np.mean(qrs_widths)
        
        # 方法2: 使用Q和S波峰值
        q_peaks = safe_array(q_peaks)
        s_peaks = safe_array(s_peaks)
        
        if len(q_peaks) > 0 and len(s_peaks) > 0:
            qrs_widths = []
            min_len = min(len(q_peaks), len(s_peaks))
            for i in range(min_len):
                width = abs(s_peaks[i] - q_peaks[i]) / sampling_rate
                if 0.04 <= width <= 0.25:
                    qrs_widths.append(width)
            if len(qrs_widths) > 0:
                return np.mean(qrs_widths)
        
        return np.nan
        
    except Exception:
        return np.nan

def calculate_qt_interval_simple(r_peaks, t_offsets, sampling_rate):
    """簡化計算QT間期"""
    try:
        r_peaks = safe_array(r_peaks)
        t_offsets = safe_array(t_offsets)
        
        if len(r_peaks) == 0 or len(t_offsets) == 0:
            return np.nan, np.nan
        
        qt_intervals = []
        min_len = min(len(r_peaks), len(t_offsets))
        
        for i in range(min_len):
            qt = (t_offsets[i] - r_peaks[i]) / sampling_rate
            if 0.25 <= qt <= 0.60:
                qt_intervals.append(qt)
        
        if len(qt_intervals) == 0:
            return np.nan, np.nan
        
        mean_qt = np.mean(qt_intervals)
        
        # 計算平均RR間期來校正QT
        if len(r_peaks) > 1:
            rr_intervals = np.diff(r_peaks) / sampling_rate
            mean_rr = np.mean(rr_intervals)
        else:
            mean_rr = 0.8  # 預設值
        
        # Bazett校正公式
        qtc = mean_qt / np.sqrt(mean_rr) if mean_rr > 0 else np.nan
        
        return mean_qt, qtc
        
    except Exception:
        return np.nan, np.nan

def calculate_p_duration_simple(p_onsets, p_offsets, sampling_rate):
    """簡化計算P波持續時間"""
    try:
        p_onsets = safe_array(p_onsets)
        p_offsets = safe_array(p_offsets)
        
        if len(p_onsets) == 0 or len(p_offsets) == 0:
            return np.nan
        
        p_durations = []
        min_len = min(len(p_onsets), len(p_offsets))
        
        for i in range(min_len):
            duration = (p_offsets[i] - p_onsets[i]) / sampling_rate
            if 0.06 <= duration <= 0.20:
                p_durations.append(duration)
        
        return np.mean(p_durations) if len(p_durations) > 0 else np.nan
        
    except Exception:
        return np.nan

def calculate_st_depression_simple(ecg_signal, r_peaks, sampling_rate):
    """簡化ST段分析"""
    try:
        r_peaks = safe_array(r_peaks)
        
        if len(r_peaks) == 0:
            return np.nan
        
        st_measurements = []
        st_offset_samples = int(0.08 * sampling_rate)  # 80ms after R peak
        
        for r_peak in r_peaks:
            if r_peak + st_offset_samples < len(ecg_signal) and r_peak > int(0.05 * sampling_rate):
                st_point = r_peak + st_offset_samples
                
                # 基線計算
                baseline_start = max(0, r_peak - int(0.05 * sampling_rate))
                baseline_end = max(baseline_start + 1, r_peak - int(0.01 * sampling_rate))
                
                baseline = np.mean(ecg_signal[baseline_start:baseline_end])
                st_amplitude = ecg_signal[st_point] - baseline
                st_measurements.append(st_amplitude * 1000)  # 轉換為毫伏
        
        return np.mean(st_measurements) if len(st_measurements) > 0 else np.nan
        
    except Exception:
        return np.nan

def analyze_p_wave_morphology_simple(ecg_signal, p_peaks):
    """簡化P波形態分析"""
    try:
        p_peaks = safe_array(p_peaks)
        
        if len(p_peaks) == 0:
            return 0
        
        upright_count = 0
        total_valid = 0
        
        for p_idx in p_peaks:
            if 20 <= p_idx < len(ecg_signal) - 20:
                window = ecg_signal[p_idx-10:p_idx+11]
                center = window[10]
                sides = np.mean([window[0], window[-1]])
                
                if center > sides + 0.05:
                    upright_count += 1
                total_valid += 1
        
        if total_valid == 0:
            return 0
        elif upright_count / total_valid >= 0.7:
            return 2  # 主要向上
        elif upright_count / total_valid >= 0.3:
            return 1  # 混合
        else:
            return 0  # 主要向下
            
    except Exception:
        return 0

def analyze_t_wave_inversion_simple(ecg_signal, t_peaks, r_peaks):
    """簡化T波倒立分析"""
    try:
        t_peaks = safe_array(t_peaks)
        r_peaks = safe_array(r_peaks)
        
        if len(t_peaks) == 0:
            return 0
        
        inverted_count = 0
        total_valid = 0
        
        for i, t_idx in enumerate(t_peaks):
            if 20 <= t_idx < len(ecg_signal) - 20:
                if i < len(r_peaks) and t_idx > r_peaks[i]:
                    t_window = ecg_signal[t_idx-15:t_idx+16]
                    min_idx = np.argmin(t_window)
                    
                    if 12 <= min_idx <= 18 and t_window[min_idx] < np.mean(t_window) - 0.1:
                        inverted_count += 1
                    total_valid += 1
        
        return 1 if total_valid > 0 and (inverted_count / total_valid) >= 0.5 else 0
        
    except Exception:
        return 0

def plot_ecg_with_annotations(filtered_signal, info, sampling_rate, filename, file_index):
    """繪製濾波後的ECG信號並標註P波、R波和T波"""

    # 獲取峰值位置
    r_peaks = safe_array(info.get('ECG_R_Peaks', []))
    p_peaks = safe_array(info.get('ECG_P_Peaks', []))
    t_peaks = safe_array(info.get('ECG_T_Peaks', []))
    
    # 時間軸（秒）
    time_axis = np.arange(len(filtered_signal)) / sampling_rate
    
    # 創建圖形
    plt.figure(figsize=(15, 6))
    
    # 繪製濾波後的ECG信號
    plt.plot(time_axis, filtered_signal, 'b-', linewidth=1, alpha=0.8, label='Filtered ECG Signal')
    
    # 標註R波（紅點）
    if len(r_peaks) > 0:
        plt.scatter(r_peaks / sampling_rate, filtered_signal[r_peaks], 
                   color='red', s=80, marker='o', label=f'R-peaks ({len(r_peaks)} detected)', zorder=5)
    
    # 標註P波（綠點）
    if len(p_peaks) > 0:
        plt.scatter(p_peaks / sampling_rate, filtered_signal[p_peaks], 
                   color='green', s=60, marker='o', label=f'P-peaks ({len(p_peaks)} detected)', zorder=5)
    
    # 標註T波（藍點）
    if len(t_peaks) > 0:
        plt.scatter(t_peaks / sampling_rate, filtered_signal[t_peaks], 
                   color='blue', s=60, marker='o', label=f'T-peaks ({len(t_peaks)} detected)', zorder=5)
    
    plt.xlabel('Time (seconds)', fontsize=12)
    plt.ylabel('Amplitude (mV)', fontsize=12)
    plt.title(f'File {file_index+1}: {filename} - Filtered ECG Waveform with P/R/T Peak Annotations\n', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    
    # 設定x軸範圍為0-6秒
    plt.xlim(0, 6)
    
    plt.tight_layout()
    plt.show()
    
    return r_peaks, p_peaks, t_peaks

def extract_features_improved(ecg_signal, info, sampling_rate, filename):
    """改進的ECG特徵提取函數"""
    try:
        # 從info中提取基本波形信息
        r_peaks = safe_array(info.get('ECG_R_Peaks', []))
        p_peaks = safe_array(info.get('ECG_P_Peaks', []))
        q_peaks = safe_array(info.get('ECG_Q_Peaks', []))
        s_peaks = safe_array(info.get('ECG_S_Peaks', []))
        t_peaks = safe_array(info.get('ECG_T_Peaks', []))
        
        p_onsets = safe_array(info.get('ECG_P_Onsets', []))
        p_offsets = safe_array(info.get('ECG_P_Offsets', []))
        r_onsets = safe_array(info.get('ECG_R_Onsets', []))
        r_offsets = safe_array(info.get('ECG_R_Offsets', []))
        t_offsets = safe_array(info.get('ECG_T_Offsets', []))
        
        # 1. P_QRS_1to1
        p_qrs_1to1 = 1 if len(p_peaks) > 0 and len(r_peaks) > 0 and abs(len(p_peaks) - len(r_peaks)) <= 1 else 0
        
        # 2. P_Upright
        p_upright = analyze_p_wave_morphology_simple(ecg_signal, p_peaks)
        
        # 3. PR_Interval
        pr_interval = calculate_pr_interval_simple(p_peaks, r_peaks, sampling_rate)
        
        # 4. QRS_Width
        qrs_width = calculate_qrs_width_simple(r_onsets, r_offsets, q_peaks, s_peaks, sampling_rate)
        
        # 5. ST_Depression
        st_depression = calculate_st_depression_simple(ecg_signal, r_peaks, sampling_rate)
        
        # 6. T_Inverted
        t_inverted = analyze_t_wave_inversion_simple(ecg_signal, t_peaks, r_peaks)
        
        # 7. Heart Rate and HRV
        rr_intervals = info.get('ECG_fixpeaks_rr', [])
        if rr_intervals is not None and len(rr_intervals) > 0:
            rr_intervals = np.array(rr_intervals, dtype=float)
            rr_intervals = rr_intervals[~np.isnan(rr_intervals)]
            
            if len(rr_intervals) > 0:
                heart_rate = 60 / np.mean(rr_intervals)
                hrv_sdnn = np.std(rr_intervals) * 1000
                
                if len(rr_intervals) > 1:
                    diff_rr = np.diff(rr_intervals)
                    hrv_rmssd = np.sqrt(np.mean(diff_rr**2)) * 1000
                    nn50 = np.sum(np.abs(diff_rr) > 0.05)
                    hrv_pnn50 = (nn50 / len(diff_rr)) * 100 if len(diff_rr) > 0 else 0
                else:
                    hrv_rmssd = np.nan
                    hrv_pnn50 = np.nan
            else:
                heart_rate = np.nan
                hrv_sdnn = np.nan
                hrv_rmssd = np.nan
                hrv_pnn50 = np.nan
        else:
            heart_rate = np.nan
            hrv_sdnn = np.nan
            hrv_rmssd = np.nan
            hrv_pnn50 = np.nan
        
        # 8. QT Interval and QTc
        qt_interval, qtc_bazett = calculate_qt_interval_simple(r_peaks, t_offsets, sampling_rate)
        
        # 9. P Duration
        p_duration = calculate_p_duration_simple(p_onsets, p_offsets, sampling_rate)
        
        # 組合所有特徵
        features = {
            'File': filename,
            'P_QRS_1to1': p_qrs_1to1,
            'P_Upright': p_upright,
            'PR_Interval': pr_interval,
            'QRS_Width': qrs_width,
            'ST_Depression': st_depression,
            'T_Inverted': t_inverted,
            'HeartRate_bpm': heart_rate,
            'HRV_SDNN': hrv_sdnn,
            'HRV_RMSSD': hrv_rmssd,
            'HRV_pNN50': hrv_pnn50,
            'QT_Interval': qt_interval,
            'QTc_Bazett': qtc_bazett,
            'P_Duration': p_duration,
            'Label': ''
        }
        
        return features
        
    except Exception as e:
        print(f"    特徵提取錯誤: {str(e)}")
        # 返回空白特徵
        return {
            'File': filename,
            'P_QRS_1to1': np.nan,
            'P_Upright': np.nan,
            'PR_Interval': np.nan,
            'QRS_Width': np.nan,
            'ST_Depression': np.nan,
            'T_Inverted': np.nan,
            'HeartRate_bpm': np.nan,
            'HRV_SDNN': np.nan,
            'HRV_RMSSD': np.nan,
            'HRV_pNN50': np.nan,
            'QT_Interval': np.nan,
            'QTc_Bazett': np.nan,
            'P_Duration': np.nan,
            'Label': ''
        }

def print_neurokit_info(info, filename, file_index):
    """印出neurokit2的info資訊"""
    print(f"\n{'='*60}")
    print(f"檔案 {file_index+1}: {filename} - NeuroKit2 分析結果")
    print(f"{'='*60}")
    
    # 重要的波形檢測結果
    wave_info = {
        'ECG_R_Peaks': 'R波峰值位置',
        'ECG_P_Peaks': 'P波峰值位置',
        'ECG_Q_Peaks': 'Q波峰值位置', 
        'ECG_S_Peaks': 'S波峰值位置',
        'ECG_T_Peaks': 'T波峰值位置',
        'ECG_P_Onsets': 'P波起始點',
        'ECG_P_Offsets': 'P波結束點',
        'ECG_R_Onsets': 'R波起始點',
        'ECG_R_Offsets': 'R波結束點',
        'ECG_T_Offsets': 'T波結束點'
    }
    
    for key, description in wave_info.items():
        if key in info:
            peaks = safe_array(info[key])
            if len(peaks) > 0:
                print(f"{description:15}: {len(peaks):2d}個點 -> {list(peaks)}")
            else:
                print(f"{description:15}: 0個點 -> []")
        else:
            print(f"{description:15}: 未檢測到")
    
    # RR間期資訊
    if 'ECG_fixpeaks_rr' in info:
        rr_intervals = info['ECG_fixpeaks_rr']
        if rr_intervals is not None and len(rr_intervals) > 0:
            rr_array = np.array(rr_intervals)
            rr_valid = rr_array[~np.isnan(rr_array)]
            if len(rr_valid) > 0:
                print(f"\nRR間期統計:")
                print(f"  有效RR間期數量: {len(rr_valid)}")
                print(f"  平均RR間期: {np.mean(rr_valid):.4f}秒")
                print(f"  心率估算: {60/np.mean(rr_valid):.1f} bpm")
                print(f"  RR間期標準差: {np.std(rr_valid):.4f}秒")
    
    print(f"{'='*60}")

def process_ecg_files(data_folder, output_csv="ecg_features_improved.csv"):
    """處理資料夾中的所有ECG檔案"""
    
    file_patterns = ['*.txt', '*.csv', '*.dat']
    all_features = []
    
    print("開始處理ECG檔案...")
    
    # 尋找所有ECG檔案
    ecg_files = []
    for pattern in file_patterns:
        ecg_files.extend(glob.glob(os.path.join(data_folder, pattern)))
    
    if not ecg_files:
        print(f"在 {data_folder} 中找不到ECG檔案")
        return None
    
    # 按檔案名稱排序
    ecg_files.sort()
    print(f"找到 {len(ecg_files)} 個檔案")
    
    sampling_rate = 500
    successful_files = 0
    
    for i, file_path in enumerate(ecg_files):
        try:
            print(f"\n處理檔案 {i+1}/{len(ecg_files)}: {os.path.basename(file_path)}")
            
            # 讀取ECG信號
            if file_path.endswith('.csv'):
                ecg_signal = pd.read_csv(file_path).values.flatten()
            else:
                ecg_signal = np.loadtxt(file_path)
            
            # 確保信號是一維的
            if ecg_signal.ndim > 1:
                ecg_signal = ecg_signal.flatten()
            
            # 檢查數據長度
            if len(ecg_signal) < 1000:  # 至少2秒的數據
                print(f"  ⚠ 跳過 {os.path.basename(file_path)}: 數據長度太短 ({len(ecg_signal)} 點)")
                continue
            
            print(f"  信號長度: {len(ecg_signal)} 點 ({len(ecg_signal)/sampling_rate:.2f} 秒)")
            
            # 處理ECG信號
            try:
                signals, info = nk.ecg_process(ecg_signal, sampling_rate=sampling_rate)
                print(f"  ✓ NeuroKit2 分析完成")
            except Exception as e:
                print(f"  ⚠ neurokit2處理失敗: {str(e)}")
                continue
            
            filename = os.path.basename(file_path)
            
            # 對前三個檔案進行特殊處理：顯示圖形和詳細info
            if i < 3:
                # 印出neurokit2的詳細info
                print_neurokit_info(info, filename, i)
                
                # 執行濾波處理
                filtered_signal = advanced_ecg_preprocessing(ecg_signal, sampling_rate)
                
                # 繪製濾波前後對比圖
                print(f"\n繪製檔案 {i+1} 的濾波前後對比圖...")
                plot_filtering_comparison(ecg_signal, filtered_signal, sampling_rate, filename, i)
                print(f"濾波對比圖顯示完成")
                
                # 繪製帶標註的濾波後ECG圖形（包含T波）
                print(f"\n繪製檔案 {i+1} 的濾波後ECG波形圖...")
                r_peaks_corrected, p_peaks_corrected, t_peaks_corrected = plot_ecg_with_annotations(
                    filtered_signal, info, sampling_rate, filename, i
                )
                print(f"ECG標註圖顯示完成 - 修正後R波: {len(r_peaks_corrected)}個, P波: {len(p_peaks_corrected)}個, T波: {len(t_peaks_corrected)}個")
            
            # 提取特徵
            features = extract_features_improved(ecg_signal, info, sampling_rate, filename)
            all_features.append(features)
            successful_files += 1
            
            print(f"  ✓ 成功處理 {filename}")
            
        except Exception as e:
            print(f"  ✗ 處理 {os.path.basename(file_path)} 時發生錯誤: {str(e)}")
            continue
    
    # 創建DataFrame並儲存
    if all_features:
        df = pd.DataFrame(all_features)
        df.to_csv(output_csv, index=False, encoding="utf-8-sig")
        print(f"\n{'='*60}")
        print(f"特徵提取完成！")
        print(f"成功處理: {successful_files}/{len(ecg_files)} 個檔案")
        print(f"結果已儲存至: {output_csv}")
        print(f"特徵欄位: {list(df.columns)}")
        
        # 顯示統計摘要
        print(f"\n特徵統計摘要:")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        summary_stats = df[numeric_cols].describe().round(4)
        print(summary_stats)
        
        # 檢查空值情況
        print(f"\n空值統計:")
        null_counts = df.isnull().sum()
        null_percentages = (null_counts / len(df) * 100).round(2)
        null_summary = pd.DataFrame({
            'Null_Count': null_counts,
            'Null_Percentage': null_percentages
        })
        non_zero_nulls = null_summary[null_summary['Null_Count'] > 0]
        if len(non_zero_nulls) > 0:
            print(non_zero_nulls)
        else:
            print("沒有空值！")
        
        return df
    else:
        print("沒有成功處理任何檔案")
        return None

# 主程式執行
if __name__ == "__main__":
    data_folder = "data/train_cc"  #"D:/CNN_PEAK/dog/Dog_18"

    print("=== ECG特徵提取與波形標註程式 ===")
    print(f"處理資料夾: {data_folder}")
    print("注意：前三個檔案將顯示詳細的NeuroKit2分析結果、濾波對比圖和波形標註圖（包含P、R、T波）")
    
    # 檢查資料夾是否存在
    if not os.path.exists(data_folder):
        print(f"錯誤: 資料夾 '{data_folder}' 不存在")
        print("請確認路徑正確，或將資料夾重新命名為 'data'")
    else:
        df = process_ecg_files(data_folder, "ecg_features.csv")
        
        if df is not None:
            print(f"\n處理完成！共產生 {len(df)} 筆特徵記錄")
        else:
            print("\n處理失敗，請檢查資料檔案格式")