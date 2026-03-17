import os
# 解決Intel OpenMP庫衝突問題
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
# 設置matplotlib後端避免Qt相關錯誤
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, filtfilt, find_peaks
import math
import matplotlib
matplotlib.use('Agg')  # 使用非GUI後端
import matplotlib.pyplot as plt

# 設定設備
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用設備: {device}")

def advanced_ecg_preprocessing(ecg_signal, fs=500):
    """
    統一且增強的 ECG 前處理 - 與訓練時完全一致
    """
    # 1. 去除異常值 - 使用更保守的百分位數
    ecg_signal = np.clip(ecg_signal,
                         np.percentile(ecg_signal, 0.5),
                         np.percentile(ecg_signal, 99.5))

    # 2. 基線漂移移除
    def highpass_filter(data, cutoff, fs, order=3):
        nyq = 0.5 * fs
        normal_cutoff = cutoff / nyq
        b, a = butter(order, normal_cutoff, btype='high', analog=False)
        return filtfilt(b, a, data)
    baseline_removed = highpass_filter(ecg_signal, 0.8, fs)

    # 3. 雜訊濾除
    def lowpass_filter(data, cutoff, fs, order=3):
        nyq = 0.5 * fs
        normal_cutoff = cutoff / nyq
        b, a = butter(order, normal_cutoff, btype='low', analog=False)
        return filtfilt(b, a, data)
    noise_filtered = lowpass_filter(baseline_removed, 40, fs)

    # 4. 增強的 Pan-Tompkins 特徵增強
    def enhanced_pan_tompkins(signal, fs):
        # QRS 帶通濾波
        def bandpass_filter(data, low, high, fs, order=3):
            nyq = 0.5 * fs
            low_norm = low / nyq
            high_norm = high / nyq
            b, a = butter(order, [low_norm, high_norm], btype='band')
            return filtfilt(b, a, data)
        
        filtered = bandpass_filter(signal, 8, 20, fs)

        # 導數運算
        derivative = np.gradient(filtered)

        # 平方運算
        squared = derivative ** 2

        # 移動窗積分
        window_size = int(0.08 * fs)  # 80ms 窗口
        integrated = np.convolve(squared, np.ones(window_size)/window_size, mode='same')
        
        # 增強峰值
        enhanced = integrated ** 1.5
        
        return enhanced

    enhanced_signal = enhanced_pan_tompkins(noise_filtered, fs)

    # 5. 改進的標準化 - 使用更穩定的方法
    median_val = np.median(enhanced_signal)
    mad_val = np.median(np.abs(enhanced_signal - median_val))
    
    if mad_val > 1e-8:
        enhanced_signal = (enhanced_signal - median_val) / (mad_val * 1.4826)
    else:
        enhanced_signal = enhanced_signal - median_val
    
    # 6. 將負值設為零
    enhanced_signal = np.maximum(enhanced_signal, 0)

    # 7. 最終正規化到 [0, 1] - 使用固定的方法來確保一致性
    p99 = np.percentile(enhanced_signal, 99)
    p1 = np.percentile(enhanced_signal, 1)
    
    if p99 > p1:
        enhanced_signal = np.clip((enhanced_signal - p1) / (p99 - p1), 0, 1)

    return enhanced_signal, noise_filtered

# 重新定義模型架構（與訓練程式完全相同）
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
    def forward(self, query, key, value):
        batch_size, seq_len, _ = query.size()
        
        Q = self.W_q(query).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attention_weights = F.softmax(scores, dim=-1)
        attention_output = torch.matmul(attention_weights, V)
        
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )
        
        return self.W_o(attention_output)

class ImprovedCNNModel(nn.Module):
    """
    改進的 CNN 模型，專門針對 R-peak 檢測優化
    """
    def __init__(self, input_length):
        super(ImprovedCNNModel, self).__init__()
        
        # 多尺度卷積分支
        # 分支1：捕捉 R-peak 的尖峰特徵 (高頻)
        self.branch1_conv1 = nn.Conv1d(1, 64, kernel_size=3, padding=1)
        self.branch1_bn1 = nn.BatchNorm1d(64)
        self.branch1_conv2 = nn.Conv1d(64, 64, kernel_size=5, padding=2)
        self.branch1_pool = nn.MaxPool1d(kernel_size=2)
        
        # 分支2：捕捉 QRS 波群特徵 (中頻)
        self.branch2_conv1 = nn.Conv1d(1, 64, kernel_size=9, padding=4)
        self.branch2_bn1 = nn.BatchNorm1d(64)
        self.branch2_conv2 = nn.Conv1d(64, 64, kernel_size=11, padding=5)
        self.branch2_pool = nn.MaxPool1d(kernel_size=2)
        
        # 分支3：捕捉心拍節律特徵 (低頻)
        self.branch3_conv1 = nn.Conv1d(1, 64, kernel_size=21, padding=10)
        self.branch3_bn1 = nn.BatchNorm1d(64)
        self.branch3_conv2 = nn.Conv1d(64, 64, kernel_size=25, padding=12)
        self.branch3_pool = nn.MaxPool1d(kernel_size=2)
        
        # 注意力機制
        self.attention = MultiHeadAttention(d_model=192, num_heads=8)
        self.attention_bn = nn.BatchNorm1d(192)
        
        # 深層特徵提取
        self.conv1 = nn.Conv1d(192, 128, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(128)
        self.dropout1 = nn.Dropout(0.15)
        
        self.conv2 = nn.Conv1d(128, 256, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(256)
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        self.dropout2 = nn.Dropout(0.15)
        
        self.conv3 = nn.Conv1d(256, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.dropout3 = nn.Dropout(0.1)
        
        # 上採樣回到原始長度
        self.upsample = nn.Upsample(scale_factor=4, mode='linear', align_corners=False)
        
        # 最終特徵精煉層
        self.refine_conv1 = nn.Conv1d(128, 64, kernel_size=7, padding=3)
        self.refine_bn1 = nn.BatchNorm1d(64)
        
        self.refine_conv2 = nn.Conv1d(64, 32, kernel_size=5, padding=2)
        self.refine_bn2 = nn.BatchNorm1d(32)
        
        self.refine_conv3 = nn.Conv1d(32, 16, kernel_size=3, padding=1)
        self.refine_bn3 = nn.BatchNorm1d(16)
        
        # Peak enhancement layer
        self.peak_enhance = nn.Conv1d(16, 8, kernel_size=3, padding=1)
        
        # 最終輸出層
        self.output_conv = nn.Conv1d(8, 1, kernel_size=1)
        
    def forward(self, x):
        # x shape: (batch_size, 1, seq_len)
        
        # 多尺度特徵提取
        branch1 = F.relu(self.branch1_bn1(self.branch1_conv1(x)))
        branch1 = F.relu(self.branch1_conv2(branch1))
        branch1 = self.branch1_pool(branch1)
        
        branch2 = F.relu(self.branch2_bn1(self.branch2_conv1(x)))
        branch2 = F.relu(self.branch2_conv2(branch2))
        branch2 = self.branch2_pool(branch2)
        
        branch3 = F.relu(self.branch3_bn1(self.branch3_conv1(x)))
        branch3 = F.relu(self.branch3_conv2(branch3))
        branch3 = self.branch3_pool(branch3)
        
        # 合併多尺度特徵
        merged = torch.cat([branch1, branch2, branch3], dim=1)  # (batch_size, 192, seq_len/2)
        
        # 注意力機制
        merged_for_attention = merged.transpose(1, 2)  # (batch_size, seq_len/2, 192)
        attention_output = self.attention(merged_for_attention, merged_for_attention, merged_for_attention)
        attention_output = attention_output.transpose(1, 2)  # (batch_size, 192, seq_len/2)
        
        # 殘差連接
        x = merged + attention_output
        x = self.attention_bn(x)
        
        # 深層特徵提取
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dropout1(x)
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        x = self.dropout2(x)
        
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.dropout3(x)
        
        # 上採樣回到原始長度
        x = self.upsample(x)
        
        # 特徵精煉
        x = F.relu(self.refine_bn1(self.refine_conv1(x)))
        x = F.relu(self.refine_bn2(self.refine_conv2(x)))
        x = F.relu(self.refine_bn3(self.refine_conv3(x)))
        
        # Peak enhancement
        x = F.relu(self.peak_enhance(x))
        
        # 最終輸出 - 使用改進的激活策略
        raw_output = self.output_conv(x)
        
        # 使用更穩定的激活函數組合
        # 1. 基礎sigmoid
        sigmoid_out = torch.sigmoid(raw_output)
        
        # 2. Peak sharpening: 增強高置信度區域，抑制低置信度區域
        # 使用更溫和的增強函數來避免梯度爆炸
        enhanced_out = sigmoid_out * (1 + torch.tanh(3 * (sigmoid_out - 0.4)))
        
        # 3. 最終標準化確保輸出在 [0, 1] 範圍內
        final_out = torch.clamp(enhanced_out, 0, 1)
        
        return final_out

def load_data(file_path):
    """從指定的路徑載入文字檔資料。"""
    return np.loadtxt(file_path)

def load_pytorch_model(model_path):
    """
    載入PyTorch模型，包含全局統計資料
    """
    try:
        # 載入模型檢查點
        checkpoint = torch.load(model_path, map_location=device)
        
        # 獲取模型參數
        if 'max_length' in checkpoint:
            max_length = checkpoint['max_length']
        else:
            print("警告: 模型檢查點中未找到max_length，使用預設值3000")
            max_length = 3000
        
        # 獲取全局統計資料
        global_stats = checkpoint.get('global_stats', {})
        unified_threshold = global_stats.get('unified_threshold', 0.5)
        
        # 創建模型
        model = ImprovedCNNModel(max_length).to(device)
        
        # 載入模型權重
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # 假設直接儲存的是state_dict
            model.load_state_dict(checkpoint)
        
        model.eval()
        print(f"成功載入PyTorch模型: {model_path}")
        print(f"模型期望的輸入長度為: {max_length}")
        print(f"統一閾值: {unified_threshold:.4f}")
        
        if global_stats:
            print(f"全局統計: mean={global_stats.get('mean', 'N/A'):.4f}, "
                  f"std={global_stats.get('std', 'N/A'):.4f}")
        
        return model, max_length, unified_threshold, global_stats
        
    except Exception as e:
        print(f"載入模型失敗: {e}")
        return None, None, None, None

def detect_r_peaks_unified(predictions, unified_threshold=0.5, fs=500, global_stats=None):
    """
    使用統一閾值的 R-peak 檢測方法
    """
    print(f"使用統一閾值: {unified_threshold:.4f}")
    print(f"預測結果統計: mean={np.mean(predictions):.4f}, std={np.std(predictions):.4f}, max={np.max(predictions):.4f}")
    
    # 最小距離基於心率範圍 (30-220 BPM)
    min_distance = int(0.27 * fs)  # 270ms，對應220 BPM
    
    # 第一階段：使用統一閾值進行初始檢測
    initial_peaks, properties = find_peaks(
        predictions,
        height=unified_threshold,
        distance=min_distance,
        prominence=unified_threshold * 0.2,  # 相對突出度
        width=None
    )
    
    print(f"初始檢測到 {len(initial_peaks)} 個候選peaks")
    
    # 第二階段：基於局部最大值的精煉
    if len(initial_peaks) > 0:
        refined_peaks = []
        window_size = int(0.05 * fs)  # 50ms 窗口用於局部最大值檢查
        
        for peak in initial_peaks:
            # 在小窗口內尋找局部最大值
            start_idx = max(0, peak - window_size)
            end_idx = min(len(predictions), peak + window_size + 1)
            
            local_region = predictions[start_idx:end_idx]
            local_max_idx = np.argmax(local_region)
            actual_peak = start_idx + local_max_idx
            
            # 確保這個peak確實是局部最大值且超過閾值
            if predictions[actual_peak] >= unified_threshold:
                refined_peaks.append(actual_peak)
        
        # 去除重複的peaks (距離太近的)
        if len(refined_peaks) > 1:
            refined_peaks = sorted(refined_peaks)
            final_peaks = [refined_peaks[0]]
            
            for peak in refined_peaks[1:]:
                if peak - final_peaks[-1] >= min_distance:
                    final_peaks.append(peak)
            
            refined_peaks = final_peaks
    else:
        refined_peaks = []
    
    # 第三階段：生理合理性檢查
    if len(refined_peaks) > 2:
        # 計算R-R間隔
        rr_intervals = np.diff(refined_peaks)
        median_rr = np.median(rr_intervals)
        
        # 移除明顯不合理的R-peak
        final_peaks = [refined_peaks[0]]
        for i in range(1, len(refined_peaks)):
            interval = refined_peaks[i] - final_peaks[-1]
            # 允許的R-R間隔範圍：0.3到3倍中位數
            if 0.3 * median_rr <= interval <= 3.0 * median_rr:
                final_peaks.append(refined_peaks[i])
        
        refined_peaks = final_peaks
    
    print(f"最終檢測到 {len(refined_peaks)} 個 R-peaks")
    
    detection_info = {
        'threshold': unified_threshold,
        'initial_count': len(initial_peaks) if 'initial_peaks' in locals() else 0,
        'final_count': len(refined_peaks),
        'method': 'unified_threshold'
    }
    
    return np.array(refined_peaks), detection_info

def predict_and_save_r_peaks(test_data_dir, output_dir, model_path, visualize=True):
    """
    載入已訓練的模型，對測試資料進行預測，並將 R-peak 儲存到指定目錄。
    """
    # 檢查並建立輸出目錄
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"已建立輸出目錄: {output_dir}")

    # 載入已訓練好的 PyTorch 模型
    model, input_length, unified_threshold, global_stats = load_pytorch_model(model_path)
    if model is None:
        return
        
    # 找出所有要測試的電生理訊號檔案
    electro_files = sorted([f for f in os.listdir(test_data_dir) 
                           if f.startswith("electrography_") and f.endswith(".txt")])
    
    if not electro_files:
        print(f"在 '{test_data_dir}' 中找不到任何 'electrography_' 開頭的測試檔案。")
        return

    total_peaks_detected = 0
    successful_files = 0

    for i, electro_file in enumerate(electro_files):
        print(f"\n處理檔案 {i+1}/{len(electro_files)}: {electro_file}")
        
        electro_path = os.path.join(test_data_dir, electro_file)
        electro_data = load_data(electro_path)
        
        print(f"原始訊號長度: {len(electro_data)}")
        
        # 應用與訓練時相同的前處理
        processed_electro_data, filtered_data = advanced_ecg_preprocessing(electro_data)
        
        print(f"處理後訊號長度: {len(processed_electro_data)}")
        print(f"處理後訊號範圍: [{np.min(processed_electro_data):.4f}, {np.max(processed_electro_data):.4f}]")

        # 確保處理後的資料與模型期望的輸入長度一致
        original_length = len(processed_electro_data)
        if len(processed_electro_data) != input_length:
            if len(processed_electro_data) > input_length:
                processed_electro_data = processed_electro_data[:input_length]
                print(f"訊號截斷至: {input_length}")
            else:
                pad_width = input_length - len(processed_electro_data)
                processed_electro_data = np.pad(processed_electro_data, (0, pad_width), 'constant')
                print(f"訊號填充至: {input_length}")

        # 重新塑形以符合模型輸入格式 (PyTorch: batch_size, channels, sequence_length)
        electro_data_reshaped = torch.FloatTensor(processed_electro_data.reshape(1, 1, len(processed_electro_data))).to(device)
        
        # 進行預測
        print("進行模型預測...")
        with torch.no_grad():
            predictions_3d = model(electro_data_reshaped)  # shape: (1, 1, seq_len)
            predictions_1d = predictions_3d.cpu().numpy().flatten()
        
        print(f"預測結果範圍: [{np.min(predictions_1d):.4f}, {np.max(predictions_1d):.4f}]")
        print(f"預測結果平均值: {np.mean(predictions_1d):.4f}")
        print(f"預測結果標準差: {np.std(predictions_1d):.4f}")
        
        # 截斷預測結果以匹配原始訊號長度
        if len(predictions_1d) > original_length:
            predictions_1d = predictions_1d[:original_length]
        
        # 使用統一閾值檢測方法
        best_peaks, detection_info = detect_r_peaks_unified(
            predictions_1d, unified_threshold, fs=500, global_stats=global_stats
        )
        
        print(f"檢測資訊: {detection_info}")
        print(f"檢測到 {len(best_peaks)} 個 R-peaks")
        
        if len(best_peaks) > 0:
            total_peaks_detected += len(best_peaks)
            successful_files += 1
        
        # 處理檔案命名與儲存
        base_name, _ = os.path.splitext(electro_file)
        output_file_name = base_name.replace("electrography_", "peaks_") + ".txt"
        output_path = os.path.join(output_dir, output_file_name)
        
        # 儲存預測出的 R-peak 位置
        if len(best_peaks) > 0:
            np.savetxt(output_path, best_peaks, fmt="%d")
            print(f"已儲存 {len(best_peaks)} 個 R-peaks 至: {output_path}")
        else:
            # 創建空檔案
            with open(output_path, 'w') as f:
                pass
            print(f"未檢測到 R-peaks，已創建空檔案: {output_path}")
        
        # 視覺化結果
        if visualize and i < 5:  # 視覺化前5個檔案
            try:
                plt.figure(figsize=(16, 10))
                
                # 子圖1：原始和濾波後的訊號
                plt.subplot(4, 1, 1)
                plot_length = min(3000, len(electro_data))
                plt.plot(electro_data[:plot_length], label='Original', alpha=0.7, linewidth=1)
                plt.plot(filtered_data[:plot_length], label='Filtered', alpha=0.8, linewidth=1)
                plt.title(f'{electro_file} - Original vs Filtered Signal', fontsize=12)
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.ylabel('Amplitude')
                
                # 子圖2：預處理後的訊號
                plt.subplot(4, 1, 2)
                processed_plot = processed_electro_data[:min(plot_length, original_length)]
                plt.plot(processed_plot, label='Preprocessed Signal', color='green', linewidth=1)
                plt.title('Preprocessed Signal (Model Input)', fontsize=12)
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.ylabel('Normalized')
                
                # 子圖3：模型預測結果
                plt.subplot(4, 1, 3)
                pred_plot = predictions_1d[:plot_length]
                plt.plot(pred_plot, label='Model Prediction Probability', color='blue', linewidth=1.5)
                plt.axhline(y=unified_threshold, color='red', linestyle='--', alpha=0.8, 
                           linewidth=2, label=f'Unified Threshold ({unified_threshold:.3f})')
                plt.title('Model Prediction Results', fontsize=12)
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.ylabel('Probability')
                
                # 子圖4：檢測結果疊加
                plt.subplot(4, 1, 4)
                plt.plot(pred_plot, label='Prediction Probability', color='blue', alpha=0.7, linewidth=1.5)
                
                # 標記檢測到的 R-peaks
                valid_peaks = [p for p in best_peaks if p < plot_length]
                if valid_peaks:
                    peak_values = pred_plot[valid_peaks]
                    plt.scatter(valid_peaks, peak_values, 
                               color='red', s=60, label=f'Detected R-peaks ({len(valid_peaks)} peaks)', 
                               zorder=5, marker='^', edgecolors='darkred', linewidth=1)
                
                plt.axhline(y=unified_threshold, color='orange', linestyle='--', alpha=0.7, 
                           linewidth=2, label=f'Threshold ({unified_threshold:.3f})')
                
                plt.title(f'Final Detection Results (Total: {len(best_peaks)} R-peaks)', fontsize=12)
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.xlabel('Sample Index')
                plt.ylabel('Probability')
                
                plt.tight_layout()
                viz_path = os.path.join(output_dir, f'visualization_{base_name}.png')
                plt.savefig(viz_path, dpi=150, bbox_inches='tight')
                plt.close()  # 關閉圖形避免記憶體洩漏
                print(f"視覺化圖表已儲存至: {viz_path}")
                
            except Exception as e:
                print(f"視覺化過程發生錯誤: {e}")
                plt.close('all')  # 關閉所有圖形

    # 總結檢測結果
    print(f"\n=== 檢測總結 ===")
    print(f"總檔案數: {len(electro_files)}")
    print(f"成功檢測到R-peaks的檔案數: {successful_files}")
    print(f"總檢測到的R-peaks數量: {total_peaks_detected}")
    if successful_files > 0:
        print(f"平均每檔案R-peaks數: {total_peaks_detected / successful_files:.1f}")

def analyze_prediction_quality(test_data_dir, output_dir):
    """
    分析預測品質的統計資訊
    """
    print("\n=== 預測品質分析 ===")
    
    predicted_files = [f for f in os.listdir(output_dir) if f.startswith('peaks_') and f.endswith('.txt')]
    
    if not predicted_files:
        print("沒有找到預測結果檔案")
        return
    
    total_peaks = 0
    non_empty_files = 0
    peak_counts = []
    
    for pred_file in predicted_files:
        pred_path = os.path.join(output_dir, pred_file)
        try:
            peaks = np.loadtxt(pred_path)
            if peaks.size > 0:
                if peaks.ndim == 0:  # 單一數值
                    peak_count = 1
                else:
                    peak_count = len(peaks)
                total_peaks += peak_count
                non_empty_files += 1
                peak_counts.append(peak_count)
                print(f"{pred_file}: {peak_count} 個 R-peaks")
            else:
                print(f"{pred_file}: 0 個 R-peaks (空檔案)")
        except:
            print(f"{pred_file}: 0 個 R-peaks (空檔案)")
    
    print(f"\n總結:")
    print(f"- 總檔案數: {len(predicted_files)}")
    print(f"- 有檢測到 R-peaks 的檔案數: {non_empty_files}")
    print(f"- 總 R-peak 數量: {total_peaks}")
    
    if non_empty_files > 0:
        print(f"- 平均每檔案 R-peak 數: {total_peaks / non_empty_files:.1f}")
        print(f"- R-peak 數量範圍: {min(peak_counts)} - {max(peak_counts)}")
        print(f"- R-peak 數量中位數: {np.median(peak_counts):.1f}")
    
    # 檢測率分析
    detection_rate = non_empty_files / len(predicted_files) * 100
    print(f"- 檢測成功率: {detection_rate:.1f}%")
    
    
    return {
        'total_files': len(predicted_files),
        'successful_files': non_empty_files,
        'total_peaks': total_peaks,
        'detection_rate': detection_rate,
        'peak_counts': peak_counts
    }

def batch_predict_with_validation(test_data_dir, output_dir, model_path, visualize_count=5):
    """
    批量預測並進行結果驗證
    """
    print("=== 開始批量 R-peak 預測 (統一閾值版本) ===")
    
    # 執行預測
    predict_and_save_r_peaks(test_data_dir, output_dir, model_path, visualize=(visualize_count > 0))
    
    # 分析結果
    analysis_results = analyze_prediction_quality(test_data_dir, output_dir)

def interactive_threshold_tuning(test_data_dir, model_path, sample_file=None):
    """
    互動式閾值調整工具
    """
    print("\n=== 互動式閾值調整工具 ===")
    
    # 載入模型
    model, input_length, default_threshold, global_stats = load_pytorch_model(model_path)
    if model is None:
        return
    
    # 選擇測試檔案
    electro_files = [f for f in os.listdir(test_data_dir) if f.startswith("electrography_") and f.endswith(".txt")]
    
    if sample_file:
        test_file = sample_file
    elif electro_files:
        test_file = electro_files[0]  # 使用第一個檔案
    else:
        print("找不到測試檔案")
        return
    
    print(f"使用測試檔案: {test_file}")
    
    # 載入並處理數據
    electro_path = os.path.join(test_data_dir, test_file)
    electro_data = load_data(electro_path)
    processed_data, _ = advanced_ecg_preprocessing(electro_data)
    
    # 調整長度
    original_length = len(processed_data)
    if len(processed_data) != input_length:
        if len(processed_data) > input_length:
            processed_data = processed_data[:input_length]
        else:
            pad_width = input_length - len(processed_data)
            processed_data = np.pad(processed_data, (0, pad_width), 'constant')
    
    # 預測
    electro_tensor = torch.FloatTensor(processed_data.reshape(1, 1, len(processed_data))).to(device)
    with torch.no_grad():
        predictions = model(electro_tensor).cpu().numpy().flatten()
    
    if len(predictions) > original_length:
        predictions = predictions[:original_length]
    
    # 測試不同閾值
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    
    print(f"\n預測統計: mean={np.mean(predictions):.4f}, std={np.std(predictions):.4f}, max={np.max(predictions):.4f}")
    print(f"建議的統一閾值: {default_threshold:.4f}")
    
    print("\n不同閾值的檢測結果:")
    for threshold in thresholds:
        peaks, info = detect_r_peaks_unified(predictions, threshold, fs=500)
        print(f"閾值 {threshold:.1f}: 檢測到 {len(peaks)} 個 R-peaks")
    
    return predictions, electro_data

if __name__ == '__main__':
    # 設定輸入與輸出路徑
    test_data_dir = 'data/test'
    output_dir    = 'data/test/predict'
    model_path    = 'best_rpeak_model_complete.pth'  # PyTorch模型檔案
    
    print("=== 開始 R-peak 預測 (改進版本 - 統一閾值) ===")
    
    # 檢查模型檔案是否存在
    if not os.path.exists(model_path):
        print(f"錯誤: 找不到模型檔案 {model_path}")
        print("請確保已完成模型訓練")
        exit()
    
    # 檢查測試數據目錄
    if not os.path.exists(test_data_dir):
        print(f"錯誤: 找不到測試數據目錄 {test_data_dir}")
        exit()
    
    try:
        # 執行批量預測
        batch_predict_with_validation(test_data_dir, output_dir, model_path, visualize_count=5)
        
        # 可選：互動式閾值調整（用於調試）
        # interactive_threshold_tuning(test_data_dir, model_path)
        
    except Exception as e:
        print(f"預測過程中發生錯誤: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n=== 預測完成 ===")