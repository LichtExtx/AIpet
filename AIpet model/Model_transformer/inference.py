import torch
import torch.nn as nn
import numpy as np
import math
from scipy.signal import butter, filtfilt
try:
    from neurokit2.ecg import ecg_process
except ImportError as e:
    print(f"無法導入 neurokit2: {e}")
    print("請確保已安裝 neurokit2: pip install neurokit2==0.2.7")
    exit(1)
from typing import Union

# ==============================================================
# === Transformer 模型 =========================================
# ==============================================================

class MultiHeadAttention(nn.Module):
    def __init__(self, model_dimension, num_heads, return_attention=False):
        super(MultiHeadAttention, self).__init__()
        assert model_dimension % num_heads == 0
        self.model_dimension = model_dimension
        self.num_heads = num_heads
        self.dimension_kqv = model_dimension // num_heads
        self.return_attention = return_attention

        self.W_q = nn.Linear(model_dimension, model_dimension)
        self.W_k = nn.Linear(model_dimension, model_dimension)
        self.W_v = nn.Linear(model_dimension, model_dimension)
        self.W_output = nn.Linear(model_dimension, model_dimension)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        attention_score = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.dimension_kqv)
        if mask is not None:
            attention_score = attention_score.masked_fill(mask == 0, -1e9)
        attention_probs = torch.softmax(attention_score, dim=-1)
        output = torch.matmul(attention_probs, V)
        if self.return_attention:
            return output, attention_probs
        return output, None

    def split_heads(self, x):
        batch_size, sequence_length, model_dimension = x.size()
        return x.view(batch_size, sequence_length, self.num_heads, self.dimension_kqv).transpose(1, 2)

    def combine_heads(self, x):
        batch_size, _, sequence_length, dimension = x.size()
        return x.transpose(1, 2).reshape(batch_size, sequence_length, self.model_dimension)

    def forward(self, Q, K, V, mask=None):
        Q = self.split_heads(self.W_q(Q))
        K = self.split_heads(self.W_k(K))
        V = self.split_heads(self.W_v(V))

        attention_output, attention_probs = self.scaled_dot_product_attention(Q, K, V, mask)
        output = self.W_output(self.combine_heads(attention_output))
        return output, attention_probs
class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super(PositionWiseFeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))
class PositionalEncoding(nn.Module):
    def __init__(self, model_dimension, max_sequence_length):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_sequence_length, model_dimension)
        position = torch.arange(0, max_sequence_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, model_dimension, 2).float() * -(math.log(10000.0) / model_dimension))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]
class EncoderLayer(nn.Module):
    def __init__(self, model_dimension, num_heads, feed_forward_dimension, return_attention=False):
        super(EncoderLayer, self).__init__()
        self.self_attention = MultiHeadAttention(model_dimension, num_heads, return_attention)
        self.feed_forward = PositionWiseFeedForward(model_dimension, feed_forward_dimension)
        self.norm1 = nn.LayerNorm(model_dimension)
        self.norm2 = nn.LayerNorm(model_dimension)
        self.return_attention = return_attention

    def forward(self, x, mask=None):
        attention_output, attention_probs = self.self_attention(x, x, x, mask)
        x = self.norm1(x + attention_output)
        feedforward_output = self.feed_forward(x)
        x = self.norm2(x + feedforward_output)
        if self.return_attention:
            return x, attention_probs
        return x, None
class ECGTransformerClassifier(nn.Module):
    def __init__(self, feature_dim, num_classes, model_dimension=64, num_heads=4, num_layers=2, feed_forward_dimension=128, return_attention=True):
        super(ECGTransformerClassifier, self).__init__()
        self.input_fc = nn.Linear(1, model_dimension)
        self.positional_encoding = PositionalEncoding(model_dimension, max_sequence_length=feature_dim)
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(model_dimension, num_heads, feed_forward_dimension, return_attention) for _ in range(num_layers)
        ])
        self.classifier = nn.Linear(model_dimension, num_classes)
        self.return_attention = return_attention

    def forward(self, x, mask=None):
        # x: [batch, seq_len, 1]
        x = self.input_fc(x)
        x = self.positional_encoding(x)

        attentions = []
        for enc_layer in self.encoder_layers:
            x, attn = enc_layer(x, mask)
            if self.return_attention:
                attentions.append(attn)

        x = x.mean(dim=1)  # Global average pooling
        logits = self.classifier(x)

        if self.return_attention:
            return logits, attentions
        return logits

# ==============================================================
# === ECG 特徵提取相關函數 =====================================
# ==============================================================

def safe_array(arr):
    """安全轉換為 numpy 陣列並過濾 NaN"""
    if arr is None:
        return np.array([])
    arr = np.array(arr, dtype=float)
    if len(arr) == 0:
        return np.array([])
    valid_arr = arr[~np.isnan(arr)]
    return valid_arr.astype(int) if len(valid_arr) > 0 else np.array([])

def advanced_ecg_preprocessing(ecg_signal, fs=500):
    """ECG 預處理"""
    ecg_signal = np.ascontiguousarray(ecg_signal, dtype=float)
    ecg_signal = np.clip(ecg_signal, np.percentile(ecg_signal, 1), np.percentile(ecg_signal, 99))

    def highpass_filter(data, cutoff, fs, order=2):
        nyq = 0.5 * fs
        normal_cutoff = cutoff / nyq
        b, a = butter(order, normal_cutoff, btype='high', analog=False)
        return filtfilt(b, a, data)

    def lowpass_filter(data, cutoff, fs, order=2):
        nyq = 0.5 * fs
        normal_cutoff = cutoff / nyq
        b, a = butter(order, normal_cutoff, btype='low', analog=False)
        return filtfilt(b, a, data)

    baseline_removed = highpass_filter(ecg_signal, 0.5, fs)
    baseline_removed = np.ascontiguousarray(baseline_removed)
    noise_filtered = lowpass_filter(baseline_removed, 50, fs)
    return np.ascontiguousarray(noise_filtered)

def calculate_pr_interval_simple(p_peaks, r_peaks, sampling_rate):
    """簡化計算 PR 間期"""
    try:
        p_peaks = safe_array(p_peaks)
        r_peaks = safe_array(r_peaks)
        
        if len(p_peaks) == 0 or len(r_peaks) == 0:
            return np.nan
        
        pr_intervals = []
        for r_peak in r_peaks:
            preceding_p = p_peaks[p_peaks < r_peak]
            if len(preceding_p) > 0:
                closest_p = preceding_p[-1]
                pr_interval = (r_peak - closest_p) / sampling_rate
                if 0.08 <= pr_interval <= 0.35:
                    pr_intervals.append(pr_interval)
        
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
    """簡化計算 QRS 寬度"""
    try:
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
    """簡化計算 QT 間期"""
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
        
        if len(r_peaks) > 1:
            rr_intervals = np.diff(r_peaks) / sampling_rate
            mean_rr = np.mean(rr_intervals)
        else:
            mean_rr = 0.8
        
        qtc = mean_qt / np.sqrt(mean_rr) if mean_rr > 0 else np.nan
        return mean_qt, qtc
    except Exception:
        return np.nan, np.nan

def calculate_p_duration_simple(p_onsets, p_offsets, sampling_rate):
    """簡化計算 P 波持續時間"""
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
    """簡化 ST 段分析"""
    try:
        r_peaks = safe_array(r_peaks)
        
        if len(r_peaks) == 0:
            return np.nan
        
        st_measurements = []
        st_offset_samples = int(0.08 * sampling_rate)
        
        for r_peak in r_peaks:
            if r_peak + st_offset_samples < len(ecg_signal) and r_peak > int(0.05 * sampling_rate):
                st_point = r_peak + st_offset_samples
                baseline_start = max(0, r_peak - int(0.05 * sampling_rate))
                baseline_end = max(baseline_start + 1, r_peak - int(0.01 * sampling_rate))
                
                baseline = np.mean(ecg_signal[baseline_start:baseline_end])
                st_amplitude = ecg_signal[st_point] - baseline
                st_measurements.append(st_amplitude * 1000)
        
        return np.mean(st_measurements) if len(st_measurements) > 0 else np.nan
    except Exception:
        return np.nan

def analyze_p_wave_morphology_simple(ecg_signal, p_peaks):
    """簡化 P 波形態分析"""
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
            return 2
        elif upright_count / total_valid >= 0.3:
            return 1
        else:
            return 0
    except Exception:
        return 0

def analyze_t_wave_inversion_simple(ecg_signal, t_peaks, r_peaks):
    """簡化 T 波倒立分析"""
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

def featureExtract(ecg_signal: np.ndarray, sampling_rate: int = 500) -> np.ndarray:
    """從原始 ECG 波形提取 13 個特徵"""
    try:
        # 確保輸入是連續的 1D 陣列
        ecg_signal = np.ascontiguousarray(ecg_signal, dtype=float).flatten()
        
        # 預處理 ECG 信號
        filtered_signal = advanced_ecg_preprocessing(ecg_signal, sampling_rate)
        
        # 使用 neurokit2 進行波形分析
        _, info = ecg_process(filtered_signal, sampling_rate=sampling_rate)
        
        # 提取波形特徵點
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
        p_upright = analyze_p_wave_morphology_simple(filtered_signal, p_peaks)
        
        # 3. PR_Interval
        pr_interval = calculate_pr_interval_simple(p_peaks, r_peaks, sampling_rate)
        
        # 4. QRS_Width
        qrs_width = calculate_qrs_width_simple(r_onsets, r_offsets, q_peaks, s_peaks, sampling_rate)
        
        # 5. ST_Depression
        st_depression = calculate_st_depression_simple(filtered_signal, r_peaks, sampling_rate)
        
        # 6. T_Inverted
        t_inverted = analyze_t_wave_inversion_simple(filtered_signal, t_peaks, r_peaks)
        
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
        
        # 組合 13 個特徵
        features = np.array([
            p_qrs_1to1, p_upright, pr_interval, qrs_width, st_depression,
            t_inverted, heart_rate, hrv_sdnn, hrv_rmssd, hrv_pnn50,
            qt_interval, qtc_bazett, p_duration
        ], dtype=float)
        
        # 處理 NaN 值，替換為 0
        features = np.nan_to_num(features, nan=0.0)
        
        # 重塑為 [13, 1] 以匹配模型輸入
        features = features.reshape(13, 1)
        
        return np.ascontiguousarray(features)
    except Exception as e:
        print(f"特徵提取錯誤: {str(e)}")
        return np.zeros((13, 1), dtype=float)

# ==============================================================
# === Inference ================================================
# ==============================================================

def inference(model: nn.Module, data: torch.Tensor, device: str = 'cpu') -> tuple[torch.Tensor, list]:
    model.eval()
    data = data.to(device)
    with torch.no_grad():
        if model.return_attention:
            logits, attentions = model(data)
            probabilities = torch.softmax(logits, dim=-1)
            return probabilities, attentions
        else:
            logits = model(data)
            probabilities = torch.softmax(logits, dim=-1)
            return probabilities, []

def predict_ecg(ecg_waveform: np.ndarray, model_path: str = "model.pt", device: str = 'cpu') -> int:
    """後端 API：從 ECG 波形預測類別"""
    num_to_class = {
    0 : '2nd AV block type1',
    1 : 'Inverted',
    2 : 'LBBB',
    3 : 'Myocardial Ischemia',
    4 : 'N',
    5 : 'Noise',
}
    try:
        model = ECGTransformerClassifier(
            feature_dim=13,
            num_classes=5,
            model_dimension=64,
            num_heads=8,
            num_layers=8,
            feed_forward_dimension=1024
        ).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        features = featureExtract(ecg_waveform)
        model_input = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)  # [1, 13, 1]
        probabilities, _ = inference(model, model_input, device)
        return num_to_class[torch.argmax(probabilities, dim=1).item()]
    except Exception as e:
        print(f"預測錯誤: {e}")
        return num_to_class[3]

def main():
    model_dimension = 64
    num_heads = 8  # 與 model.pt 兼容
    num_layers = 8
    feedforward_dimension = 1024
    feature_dim = 13  # 與 model.pt 兼容
    num_classes = 5
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    transformer = ECGTransformerClassifier(
        feature_dim=feature_dim,
        num_classes=num_classes,
        model_dimension=model_dimension,
        num_heads=num_heads,
        num_layers=num_layers,
        feed_forward_dimension=feedforward_dimension
    ).to(device)

    try:
        transformer.load_state_dict(torch.load("model.pt", map_location=device))
    except Exception as e:
        print(f"Error loading model weights: {e}")
        return None, None

    # 讀 ECG waveform
    try:
        with open("electrography_sp01_01.txt", 'r') as f:
            lines = f.readlines()
            dummy_waveform = [float(x) for line in lines for x in line.strip().split()]
            dummy_waveform = np.array(dummy_waveform, dtype=float)
    except Exception as e:
        print(f"Error reading ECG file: {e}")
        return None, None

    if len(dummy_waveform) < 100:
        print("Invalid ECG waveform")
        return None, None

    # 提取 13 個特徵
    processed_features = featureExtract(dummy_waveform)
    
    # 將特徵轉為 [1, 13, 1] 形狀
    model_input = torch.tensor(processed_features, dtype=torch.float32).unsqueeze(0).to(device)

    probabilities, attentions = inference(transformer, model_input, device)
    predicted_class = torch.argmax(probabilities, dim=1)
    return predicted_class, attentions

if __name__ == "__main__":
    try:
        with open("electrography_sp01_01.txt", 'r') as f:
            lines = f.readlines()
            dummy_waveform = [float(x) for line in lines for x in line.strip().split()]
            dummy_waveform = np.array(dummy_waveform, dtype=float)
    except Exception as e:
        print(f"Error reading ECG file: {e}")

    print(predict_ecg(dummy_waveform,device="cuda"))