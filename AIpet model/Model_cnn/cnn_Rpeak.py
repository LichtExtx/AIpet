import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.nn import functional as F
from scipy.signal import butter, filtfilt, medfilt, find_peaks
from sklearn.metrics import classification_report, f1_score, confusion_matrix, precision_score, recall_score, roc_auc_score
import matplotlib.pyplot as plt
import math

# 設定設備
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用設備: {device}")

def advanced_ecg_preprocessing(ecg_signal, fs=500):
    """
    ECG 前處理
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
        window_size = int(0.09 * fs)  # 80ms 窗口
        integrated = np.convolve(squared, np.ones(window_size)/window_size, mode='same')
        
        # 增強峰值
        enhanced = integrated ** 2.0
        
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

class PeakFocalLoss(nn.Module):
    """專門針對R-peak檢測的損失函數"""
    def __init__(self, alpha=2.0, gamma=3.0, peak_weight=50.0):
        super(PeakFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.peak_weight = peak_weight
    
    def forward(self, inputs, targets):
        # 標準Binary Cross Entropy
        bce_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        
        # Focal loss component
        pt = torch.where(targets >= 0.5, inputs, 1 - inputs)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        focal_loss = focal_weight * bce_loss
        
        # Peak emphasis: 對高置信度的真實peak給予更高權重
        peak_mask = targets > 0.7  # 高置信度的peak
        weights = torch.where(peak_mask, self.peak_weight, 1.0)
        
        weighted_loss = focal_loss * weights
        
        return weighted_loss.mean()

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

def create_enhanced_labels(electro_data_len, peak_indices, window_size=6):
    """
    創建更穩定的標籤，使用高斯分佈來模擬peak的影響範圍
    """
    labels = np.zeros(electro_data_len, dtype=np.float32)
    
    for idx in peak_indices:
        idx = int(idx)
        if 0 <= idx < electro_data_len:
            # 中心點設為1.0
            labels[idx] = 1.0
            
            # 使用高斯分佈為周圍點分配權重
            sigma = window_size / 3.0  # 標準差
            start = max(0, idx - window_size * 2)
            end = min(electro_data_len, idx + window_size * 2 + 1)
            
            for i in range(start, end):
                if i != idx:
                    distance = abs(i - idx)
                    # 高斯權重，確保在window_size內有合理的權重
                    weight = np.exp(-(distance**2) / (2 * sigma**2))
                    # 只有當權重大於0.1時才賦值，避免過於分散
                    if weight > 0.1:
                        labels[i] = max(labels[i], weight)
    
    return labels

def load_data(file_path):
    return np.loadtxt(file_path)

def preprocess_all_data(data_dir, apply_advanced_preprocessing=True):
    """
    使用改進的前處理方法處理所有數據
    """
    electro_files = sorted([f for f in os.listdir(data_dir) if f.startswith('electrography_') and f.endswith('.txt')])
    all_electro_data = []
    all_labels = []
    
    for electro_file in electro_files:
        base_name = '_'.join(electro_file.split('_')[1:])
        peak_file = f"peaks_{base_name}"
        
        electro_path = os.path.join(data_dir, electro_file)
        peak_path = os.path.join(data_dir, peak_file)
        
        if os.path.exists(peak_path):
            try:
                electro_data = load_data(electro_path)
                
                if apply_advanced_preprocessing:
                    processed_electro_data, _ = advanced_ecg_preprocessing(electro_data)
                else:
                    processed_electro_data = electro_data
                
                peak_indices = load_data(peak_path)

                if peak_indices.ndim == 0:
                    peak_indices = np.array([], dtype=int)
                
                # 使用改進的標籤創建方法
                labels = create_enhanced_labels(len(electro_data), peak_indices, window_size=6)
                
                # 確保處理後數據長度一致
                if len(processed_electro_data) != len(labels):
                    if len(processed_electro_data) > len(labels):
                        processed_electro_data = processed_electro_data[:len(labels)]
                    else:
                        pad_width = len(labels) - len(processed_electro_data)
                        processed_electro_data = np.pad(processed_electro_data, (0, pad_width), 'constant')
                
                all_electro_data.append(processed_electro_data)
                all_labels.append(labels)

            except Exception as e:
                print(f"處理檔案 '{electro_file}' 時發生錯誤: {e}。將跳過此檔案。")
                continue
        else:
            print(f"Warning: Peak file {peak_file} not found for {electro_file}. Skipping.")
    
    if not all_electro_data:
        return np.array([]), np.array([])
        
    return np.array(all_electro_data, dtype=object), np.array(all_labels, dtype=object)

def evaluate_model_performance(model, dataloader, threshold=0.4):
    """
    全面評估模型性能，使用固定閾值
    """
    model.eval()
    all_predictions = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_x)
            
            all_predictions.extend((outputs.cpu().numpy() > threshold).astype(int).flatten())
            all_targets.extend(batch_y.cpu().numpy().flatten())
            all_probs.extend(outputs.cpu().numpy().flatten())
    
    # 將軟標籤轉換為二進制標籤
    y_true_binary = (np.array(all_targets) > 0.5).astype(int)
    y_pred = np.array(all_predictions)
    y_prob = np.array(all_probs)
    
    # 計算各種指標
    precision = precision_score(y_true_binary, y_pred, average='binary', zero_division=0)
    recall = recall_score(y_true_binary, y_pred, average='binary', zero_division=0)
    f1 = f1_score(y_true_binary, y_pred, average='binary', zero_division=0)
    auc = roc_auc_score(y_true_binary, y_prob) if len(np.unique(y_true_binary)) > 1 else 0.0
    
    print(f"\n=== 模型性能評估 (閾值={threshold}) ===")
    print(f"精確率 (Precision): {precision:.4f}")
    print(f"召回率 (Recall): {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"AUC-ROC: {auc:.4f}")
    
    # 顯示預測統計
    total_positive_pred = np.sum(y_pred)
    total_true_positive = np.sum(y_true_binary)
    print(f"預測的正樣本數: {total_positive_pred}")
    print(f"實際的正樣本數: {total_true_positive}")
    
    return {'precision': precision, 'recall': recall, 'f1': f1, 'auc': auc}

def train_model(model, train_loader, val_loader, num_epochs=20, learning_rate=0.001):
    """
    訓練模型，使用改進的損失函數和訓練策略
    """
    criterion = PeakFocalLoss(alpha=2.0, gamma=3.0, peak_weight=30.0)
    
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, 
                                                   patience=10, min_lr=1e-8)
    
    train_losses = []
    val_losses = []
    val_f1_scores = []
    best_f1 = 0.0
    patience_counter = 0
    patience = 10
    
    print(f"訓練數據批次數: {len(train_loader)}, 驗證數據批次數: {len(val_loader)}")
    
    for epoch in range(num_epochs):
        print(f"\n開始 Epoch {epoch+1}/{num_epochs}")
        
        # 訓練階段
        model.train()
        train_loss = 0.0
        
        print("訓練階段...")
        for batch_idx, (batch_x, batch_y) in enumerate(train_loader):
            if batch_idx % 10 == 0:
                print(f"訓練批次 {batch_idx+1}/{len(train_loader)}")
            
            try:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                
                # 梯度裁剪防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                train_loss += loss.item()
                
                # 清理GPU記憶體
                del batch_x, batch_y, outputs, loss
                if batch_idx % 20 == 0:
                    torch.cuda.empty_cache()
                    
            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"GPU記憶體不足在批次 {batch_idx}")
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e
        
        print("驗證階段...")
        # 驗證階段
        model.eval()
        val_loss = 0.0
        val_predictions = []
        val_targets = []
        
        with torch.no_grad():
            for batch_idx, (batch_x, batch_y) in enumerate(val_loader):
                if batch_idx % 10 == 0:
                    print(f"驗證批次 {batch_idx+1}/{len(val_loader)}")
                
                try:
                    batch_x = batch_x.to(device)
                    batch_y = batch_y.to(device)
                    
                    outputs = model(batch_x)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
                    
                    # 使用固定閾值0.5進行評估
                    val_predictions.extend((outputs.cpu().numpy() > 0.4).astype(int).flatten())
                    val_targets.extend((batch_y.cpu().numpy().flatten() > 0.4).astype(int))
                    
                    del batch_x, batch_y, outputs, loss
                    
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        print(f"GPU記憶體不足在驗證批次 {batch_idx}")
                        torch.cuda.empty_cache()
                        continue
                    else:
                        raise e
        
        # 計算F1分數
        print("  計算評估指標...")
        val_f1 = f1_score(val_targets, val_predictions, average='binary', zero_division=0)
        
        train_losses.append(train_loss / len(train_loader))
        val_losses.append(val_loss / len(val_loader))
        val_f1_scores.append(val_f1)
        
        scheduler.step(val_loss / len(val_loader))
        
        # 顯示GPU記憶體使用情況
        if torch.cuda.is_available():
            memory_used = torch.cuda.memory_allocated(device) / 1024**3
            memory_total = torch.cuda.get_device_properties(device).total_memory / 1024**3
            print(f"GPU記憶體使用: {memory_used:.2f}GB / {memory_total:.2f}GB")
        
        print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss/len(train_loader):.4f}, '
              f'Val Loss: {val_loss/len(val_loader):.4f}, Val F1: {val_f1:.4f}')
        
        # Early stopping based on F1 score
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_counter = 0
            torch.save(model.state_dict(), 'best_rpeak_model.pth')
            print(f'New best model saved with F1: {best_f1:.4f}')
        else:
            patience_counter += 1
            print(f'沒有改善，耐心計數器: {patience_counter}/{patience}')
            
        if patience_counter >= patience:
            print(f'Early stopping triggered after {epoch+1} epochs')
            break
        
        # 每個epoch後清理記憶體
        torch.cuda.empty_cache()
    
    # 載入最佳模型
    model.load_state_dict(torch.load('best_rpeak_model.pth'))
    
    return {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'val_f1_scores': val_f1_scores
    }

if __name__ == '__main__':
    print("=== 開始訓練改進的 R-peak 檢測模型 (PyTorch版本) ===")

    # 數據準備
    train_data_dir = 'data/train'
    X_train_list, y_train_list = preprocess_all_data(train_data_dir, apply_advanced_preprocessing=True)
    
    if X_train_list.size == 0:
        print("沒有找到訓練數據，請檢查 'data/train' 目錄")
        exit()

    # 步驟 1: 找出所有訊號中最長的長度
    max_length = 0
    for x in X_train_list:
        if len(x) > max_length:
            max_length = len(x)
    print(f"找到的最長訊號長度為: {max_length}")

    # 步驟 2: 將所有訊號和標籤都填充到相同的最大長度
    X_train_padded = []
    for x in X_train_list:
        pad_width = max_length - len(x)
        X_train_padded.append(np.pad(x, (0, pad_width), 'constant'))
    
    y_train_padded = []
    for y in y_train_list:
        pad_width = max_length - len(y)
        y_train_padded.append(np.pad(y, (0, pad_width), 'constant'))

    # 步驟 3: 轉換為 NumPy 陣列並重塑形狀
    X_train = np.array(X_train_padded)
    y_train = np.array(y_train_padded)
    
    # PyTorch期望的維度順序: (batch_size, channels, sequence_length)
    X_train = X_train.reshape(X_train.shape[0], 1, X_train.shape[1])
    y_train = y_train.reshape(y_train.shape[0], 1, y_train.shape[1])
    
    print(f"數據已填充並重塑，最終訓練集形狀: X_train={X_train.shape}, y_train={y_train.shape}")
    
    # 檢查標籤分佈
    total_positive = np.sum(y_train)
    total_samples = np.prod(y_train.shape)
    positive_ratio = total_positive / total_samples
    print(f"正樣本比例: {positive_ratio:.4f} ({total_positive}/{total_samples})")

    # 轉換為 PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train)
    
    # 創建數據集和數據加載器
    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    
    # 分割訓練和驗證集
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    # 根據GPU記憶體調整批次大小
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(device).total_memory / 1024**3
        print(f"GPU總記憶體: {gpu_memory:.2f}GB")
        if gpu_memory < 8:  # 小於8GB
            batch_size = 2
        elif gpu_memory < 16:  # 8-16GB
            batch_size = 4
        else:  # 大於16GB
            batch_size = 8
    else:
        batch_size = 2
    
    print(f"使用批次大小: {batch_size}")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # 創建改進的模型
    model = ImprovedCNNModel(max_length).to(device)
    
    print("\n=== 模型架構 ===")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型總參數數量: {total_params:,}")
    
    # 訓練模型
    print("\n=== 開始訓練 ===")
    history = train_model(
        model, train_loader, val_loader, num_epochs=20, learning_rate=0.001
    )
    
    # 最終評估
    print("\n=== 最終模型評估 ===")
    final_metrics = evaluate_model_performance(model, val_loader, threshold=0.4)
    
    # 繪製訓練曲線
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(history['train_losses'], label='Train Loss')
    plt.plot(history['val_losses'], label='Val Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.xticks(np.arange(0, len(history['train_losses']), 2))
    
    plt.subplot(1, 3, 2)
    plt.plot(history['val_f1_scores'], label='Val F1')
    plt.title('F1-Score')
    plt.xlabel('Epoch')
    plt.ylabel('F1-Score')
    plt.legend()
    plt.xticks(np.arange(0, len(history['train_losses']), 2))
    
    # 添加學習率曲線圖
    plt.subplot(1, 3, 3)
    if len(history['train_losses']) > 0:
        epochs = range(1, len(history['train_losses']) + 1)
        improvement_points = []
        for i, f1 in enumerate(history['val_f1_scores']):
            if i == 0 or f1 > max(history['val_f1_scores'][:i]):
                improvement_points.append((i+1, f1))
        
        if improvement_points:
            imp_epochs, imp_f1s = zip(*improvement_points)
            plt.scatter(imp_epochs, imp_f1s, color='red', s=50, zorder=5)
            plt.plot(epochs, history['val_f1_scores'], 'b-', alpha=0.7)
            plt.title('Model Improvement Points')
            plt.xlabel('Epoch')
            plt.ylabel('F1-Score')
            plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n=== 正在儲存最終的最佳模型 ===")
    # 計算全局統計資料以供預測時使用
    all_predictions = []
    model.eval()
    with torch.no_grad():
        for batch_x, _ in val_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            all_predictions.extend(outputs.cpu().numpy().flatten())
    
    # 計算統一的閾值統計資料
    all_predictions = np.array(all_predictions)
    global_mean = np.mean(all_predictions)
    global_std = np.std(all_predictions)
    global_percentiles = {
        'p50': np.percentile(all_predictions, 50),
        'p75': np.percentile(all_predictions, 75),
        'p90': np.percentile(all_predictions, 90),
        'p95': np.percentile(all_predictions, 95)
    }
    
    # 建議的統一閾值
    unified_threshold = max(0.5, min(0.8, global_mean + 1.5 * global_std))
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'max_length': max_length,
        'model_class': 'ImprovedCNNModel',
        'global_stats': {
            'mean': global_mean,
            'std': global_std,
            'percentiles': global_percentiles,
            'unified_threshold': unified_threshold
        },
        'training_history': history,
        'final_metrics': final_metrics
    }, 'best_rpeak_model_complete.pth')
    
    print("已將包含最佳權重和統計資料的完整模型儲存為 'best_rpeak_model_complete.pth'")
    print(f"建議的統一閾值: {unified_threshold:.4f}")
    print(f"全局預測統計: mean={global_mean:.4f}, std={global_std:.4f}")
    
    print("\n=== 訓練完成 ===")
    print(f"最終 F1-Score: {final_metrics['f1']:.4f}")
    print(f"最終 AUC-ROC: {final_metrics['auc']:.4f}")
    print(f"最終 Precision: {final_metrics['precision']:.4f}")
    print(f"最終 Recall: {final_metrics['recall']:.4f}")
    
    # 提供模型改進建議
    print("\n=== 模型改進建議 ===")
    if final_metrics['precision'] < 0.7:
        print("- 精確率較低，建議增加更嚴格的峰值檢測條件")
    if final_metrics['recall'] < 0.7:
        print("- 召回率較低，建議降低檢測閾值或增強特徵提取")
    if final_metrics['f1'] < 0.8:
        print("- 整體性能有待提升，建議增加更多訓練數據或調整模型架構")
    else:
        print("- 模型性能良好，可以進行實際預測測試")