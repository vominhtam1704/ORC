"""
CRNN Model cho OCR Recognition

================================================================================
THUẬT TOÁN CHÍNH: CRNN (Convolutional Recurrent Neural Network)
================================================================================

Tên đầy đủ: Convolutional Recurrent Neural Network
Năm ra đời: 2015
Tác giả: Baoguang Shi, Xiang Bai, Cong Yao (Huazhong University of Science and Technology)
Paper: "An End-to-End Trainable Neural Network for Image-based Sequence Recognition and Its Application to Scene Text Recognition"

Mô tả:
CRNN là kiến trúc mạng neural kết hợp CNN và RNN được thiết kế đặc biệt cho bài toán
nhận dạng chuỗi ký tự từ hình ảnh (OCR). Kiến trúc này có khả năng xử lý input có 
độ dài thay đổi mà không cần resize về kích thước cố định.

Ưu điểm:
- End-to-end trainable: Không cần phân đoạn ký tự trước khi nhận dạng
- Xử lý được text với độ dài bất kỳ
- Mạnh mẽ với noise và biến dạng
- Hiệu quả cao với text in và text viết tay

Ứng dụng:
- Scene text recognition (biển báo, bảng hiệu)
- Document OCR (hóa đơn, chứng từ)
- License plate recognition
- Handwriting recognition

================================================================================
CẤU TRÚC MÔ HÌNH:
================================================================================

1. CNN Feature Extraction (dựa trên VGG architecture - 2014)
   - Tác giả VGG: Karen Simonyan, Andrew Zisserman (Oxford)
   - Chức năng: Trích xuất đặc trưng không gian từ ảnh
   - 5 blocks Convolution + Pooling
   - Output: Feature maps (512 channels)

2. Bidirectional LSTM (Long Short-Term Memory - 1997)
   - Tác giả: Sepp Hochreiter, Jürgen Schmidhuber
   - Chức năng: Mô hình hóa sequence dependencies từ 2 chiều
   - Giải quyết vanishing gradient problem của RNN
   - Bidirectional để capture context từ cả trước và sau

3. CTC Loss (Connectionist Temporal Classification - 2006)
   - Tác giả: Alex Graves, Santiago Fernández, Faustino Gomez, Jürgen Schmidhuber
   - Chức năng: Loss function cho sequence prediction không cần alignment
   - Cho phép training mà không cần đánh nhãn từng time step
   - Tự động học correspondence giữa input và output sequences

================================================================================
WORKFLOW:
================================================================================

Input: Ảnh text (batch_size, 1, height=32, width=variable)
  ↓
CNN Feature Extraction (VGG-like)
  → Conv(64) → Pool → Conv(128) → Pool → Conv(256) → Pool → Conv(512) → Pool
  ↓
Feature Maps (batch_size, 512, sequence_length)
  ↓
Bidirectional LSTM Layers (2 layers, 256 hidden units)
  → Capture temporal dependencies từ cả 2 chiều
  ↓
Linear Classifier
  → Project to character classes
  ↓
Log Softmax
  ↓
Output: Character probabilities (batch_size, sequence_length, num_classes)
  ↓
CTC Decoding (Greedy hoặc Beam Search)
  ↓
Final Text Output

================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


class CNNFeatureExtractor(nn.Module):
    """
    CNN Feature Extractor dựa trên VGG architecture
    
    ============================================================================
    THUẬT TOÁN: VGG (Visual Geometry Group)
    ============================================================================
    Năm ra đời: 2014
    Tác giả: Karen Simonyan, Andrew Zisserman (University of Oxford)
    Paper: "Very Deep Convolutional Networks for Large-Scale Image Recognition"
    
    Đặc điểm:
    - Sử dụng convolution filter nhỏ (3x3) stacked nhiều lớp
    - Đơn giản nhưng hiệu quả cao
    - Tăng depth của network để tăng khả năng học
    
    Trong CRNN:
    - Chuyển đổi ảnh text (32xW) thành feature maps
    - 5 blocks convolution với filter size tăng dần: 64→128→256→512
    - Pooling strategies: Ban đầu pool cả 2 chiều, sau chỉ pool theo height
    - Output: Feature sequence (512 channels × W/4 time steps)
    ============================================================================
    
    Architecture: Conv → Pool → Conv → Pool → Conv → Conv → Pool → Conv → Pool
    """
    
    def __init__(self, input_channels: int = 1):
        """
        Args:
            input_channels: Số channels đầu vào (1 cho grayscale, 3 cho RGB)
        """
        super(CNNFeatureExtractor, self).__init__()
        
        # Block 1: Conv(64) -> Pool
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 32x? -> 16x?
        )
        
        # Block 2: Conv(128) -> Pool  
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 16x? -> 8x?
        )
        
        # Block 3: Conv(256) -> Conv(256) -> Pool(2x1)
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            # Pool chỉ theo chiều height để giữ sequence length
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))  # 8x? -> 4x?
        )
        
        # Block 4: Conv(512) -> Pool(2x1)
        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))  # 4x? -> 2x?
        )
        
        # Block 5: Conv(512) -> Pool(2x1)
        self.conv5 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))  # 2x? -> 1x?
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass qua CNN
        
        Args:
            x: Input tensor (batch_size, channels, height, width)
            
        Returns:
            Feature tensor (batch_size, feature_dim, sequence_length)
        """
        # CNN feature extraction
        x = self.conv1(x)  # (B, 64, 16, W/2)
        x = self.conv2(x)  # (B, 128, 8, W/4)
        x = self.conv3(x)  # (B, 256, 4, W/4)
        x = self.conv4(x)  # (B, 512, 2, W/4)
        x = self.conv5(x)  # (B, 512, 1, W/4)
        
        # Reshape cho RNN: (batch, features, sequence)
        batch_size, channels, height, width = x.size()
        assert height == 1, f"Height phải bằng 1 sau CNN, nhận được {height}"
        
        # Flatten height dimension và transpose
        x = x.squeeze(2)  # (B, 512, W/4)
        
        return x


class BidirectionalLSTM(nn.Module):
    """
    Bidirectional LSTM layer cho sequence modeling
    
    ============================================================================
    THUẬT TOÁN: LSTM (Long Short-Term Memory)
    ============================================================================
    Năm ra đời: 1997
    Tác giả: Sepp Hochreiter, Jürgen Schmidhuber
    Paper: "Long Short-Term Memory"
    
    Vấn đề giải quyết:
    - Vanishing/Exploding Gradient Problem của RNN truyền thống
    - Không thể học được long-term dependencies trong sequences dài
    
    Cơ chế hoạt động:
    - Memory Cell: Lưu trữ thông tin dài hạn
    - Input Gate: Quyết định thông tin nào được cập nhật vào cell
    - Forget Gate: Quyết định thông tin nào bị xóa khỏi cell
    - Output Gate: Quyết định thông tin nào được xuất ra
    
    Bidirectional LSTM:
    - Xử lý sequence theo cả 2 chiều (forward và backward)
    - Capture context từ quá khứ và tương lai
    - Hiệu quả cho bài toán sequence labeling (OCR, NER, POS tagging)
    - Output size = 2 × hidden_size (kết hợp 2 chiều)
    
    Trong CRNN:
    - Input: CNN features (batch_size, sequence_length, 512)
    - LSTM layers: 2 layers, 256 hidden units mỗi chiều
    - Output: Contextualized features (batch_size, sequence_length, 512)
    ============================================================================
    """
    
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """
        Args:
            input_size: Kích thước input features
            hidden_size: Số hidden units trong LSTM
            output_size: Kích thước output
        """
        super(BidirectionalLSTM, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size, hidden_size, 
            bidirectional=True, batch_first=True
        )
        
        # Linear layer để project LSTM output
        # Bidirectional LSTM có output size = 2 * hidden_size
        self.linear = nn.Linear(hidden_size * 2, output_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass qua BiLSTM
        
        Args:
            x: Input tensor (batch_size, sequence_length, input_size)
            
        Returns:
            Output tensor (batch_size, sequence_length, output_size)
        """
        # LSTM forward
        lstm_out, _ = self.lstm(x)  # (B, T, 2*hidden_size)
        
        # Linear projection
        output = self.linear(lstm_out)  # (B, T, output_size)
        
        return output


class CRNN(nn.Module):
    """
    CRNN Model hoàn chỉnh cho OCR
    
    Architecture:
    1. CNN Feature Extractor
    2. Bidirectional LSTM layers  
    3. Linear classifier
    
    Loss function: CTC Loss (Connectionist Temporal Classification)
    """
    
    def __init__(self, 
                 input_channels: int = 1,
                 num_classes: int = None,
                 hidden_size: int = 256,
                 num_lstm_layers: int = 2):
        """
        Args:
            input_channels: Số channels input (1 cho grayscale)
            num_classes: Số classes (alphabet size + blank)
            hidden_size: Kích thước hidden trong LSTM
            num_lstm_layers: Số lớp LSTM
        """
        super(CRNN, self).__init__()
        
        if num_classes is None:
            # Mặc định: a-z, A-Z, 0-9, space, các ký tự đặc biệt + Vietnamese
            # Sẽ được định nghĩa trong alphabet.py
            num_classes = 256  # Placeholder
            
        self.num_classes = num_classes
        
        # 1. CNN Feature Extraction
        self.cnn = CNNFeatureExtractor(input_channels)
        
        # Kích thước feature từ CNN (512 channels sau conv5)
        cnn_output_size = 512
        
        # 2. Bidirectional LSTM layers
        self.lstm_layers = nn.ModuleList()
        
        # First LSTM layer
        self.lstm_layers.append(
            BidirectionalLSTM(cnn_output_size, hidden_size, hidden_size)
        )
        
        # Additional LSTM layers
        for _ in range(num_lstm_layers - 1):
            self.lstm_layers.append(
                BidirectionalLSTM(hidden_size, hidden_size, hidden_size)
            )
        
        # 3. Final classifier
        self.classifier = nn.Linear(hidden_size, num_classes)
        
        # Dropout cho regularization
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass qua toàn bộ CRNN
        
        Args:
            x: Input images (batch_size, channels, height, width)
            
        Returns:
            Predictions (batch_size, sequence_length, num_classes)
        """
        # 1. CNN feature extraction
        cnn_features = self.cnn(x)  # (B, 512, T)
        
        # Transpose cho LSTM: (batch, time, features)
        cnn_features = cnn_features.transpose(1, 2)  # (B, T, 512)
        
        # 2. LSTM sequence modeling
        lstm_out = cnn_features
        for lstm_layer in self.lstm_layers:
            lstm_out = lstm_layer(lstm_out)
            lstm_out = self.dropout(lstm_out)
        
        # 3. Classification
        predictions = self.classifier(lstm_out)  # (B, T, num_classes)
        
        # Apply log_softmax cho CTC loss
        predictions = F.log_softmax(predictions, dim=2)
        
        return predictions
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Inference mode - trả về raw predictions không qua log_softmax
        
        Args:
            x: Input images
            
        Returns:
            Raw predictions
        """
        self.eval()
        with torch.no_grad():
            # Forward pass
            cnn_features = self.cnn(x)
            cnn_features = cnn_features.transpose(1, 2)
            
            lstm_out = cnn_features
            for lstm_layer in self.lstm_layers:
                lstm_out = lstm_layer(lstm_out)
            
            predictions = self.classifier(lstm_out)
            
            # Softmax cho probability distribution
            predictions = F.softmax(predictions, dim=2)
            
        return predictions


class CTCLoss(nn.Module):
    """
    CTC Loss implementation
    
    ============================================================================
    THUẬT TOÁN: CTC (Connectionist Temporal Classification)
    ============================================================================
    Năm ra đời: 2006
    Tác giả: Alex Graves, Santiago Fernández, Faustino Gomez, Jürgen Schmidhuber
    Paper: "Connectionist Temporal Classification: Labelling Unsegmented 
            Sequence Data with Recurrent Neural Networks"
    
    Vấn đề giải quyết:
    - Training neural networks cho sequence prediction khi không biết alignment
    - Không cần phân đoạn và đánh nhãn từng time step của input
    - Xử lý variable-length inputs và outputs
    
    Cơ chế hoạt động:
    1. Blank Symbol: Thêm ký tự "blank" vào alphabet
       - Đại diện cho "no output" tại time step đó
       - Cho phép mô hình skip hoặc repeat characters
    
    2. Path Collapsing: Nhiều paths có thể map về cùng output
       - "h-e-l-l-o" và "hh-ee-ll-ll-oo" → "hello"
       - Blank ("-") giúp phân biệt: "h-e-l-l-o" vs "hell-o"
    
    3. Forward-Backward Algorithm: 
       - Tính tổng xác suất của tất cả paths dẫn đến cùng output
       - Efficient computation bằng dynamic programming
    
    4. Loss Function:
       - Loss = -log(P(label|input))
       - Minimize negative log-likelihood
    
    Ưu điểm:
    - End-to-end differentiable
    - Không cần pre-segmented training data
    - Xử lý được variable-length sequences
    - Training trực tiếp từ raw sequences
    
    Ứng dụng:
    - Speech Recognition (nhận dạng giọng nói)
    - Handwriting Recognition (chữ viết tay)
    - OCR (nhận dạng ký tự quang học)
    - Keyword Spotting
    - Video Captioning
    
    Trong CRNN:
    - Input shape: (T, B, C) - Time steps × Batch size × Classes
    - Target: Chuỗi ký tự không có alignment
    - Blank index: Thường là 0 trong alphabet
    - zero_infinity=True: Xử lý gradient infinity (numerical stability)
    ============================================================================
    """
    
    def __init__(self, blank_idx: int = 0, reduction: str = 'mean'):
        """
        Args:
            blank_idx: Index của blank symbol trong alphabet
            reduction: 'mean', 'sum', hoặc 'none'
        """
        super(CTCLoss, self).__init__()
        self.ctc_loss = nn.CTCLoss(blank=blank_idx, reduction=reduction, zero_infinity=True)
        
    def forward(self, 
                predictions: torch.Tensor,
                targets: torch.Tensor, 
                input_lengths: torch.Tensor,
                target_lengths: torch.Tensor) -> torch.Tensor:
        """
        Tính CTC loss
        
        Args:
            predictions: Model predictions (T, B, num_classes) - log probabilities
            targets: Target sequences (sum of all target lengths)
            input_lengths: Length của mỗi prediction sequence (B,)
            target_lengths: Length của mỗi target sequence (B,)
            
        Returns:
            CTC loss value
        """
        # CTC loss yêu cầu input shape (T, B, C)
        # Nếu nhận dạng (B, T, C) thì chuyển đổi sang (T, B, C)
        if predictions.dim() == 3 and predictions.size(0) == input_lengths.size(0):
            predictions = predictions.transpose(0, 1)
            
        return self.ctc_loss(predictions, targets, input_lengths, target_lengths)


def create_crnn_model(alphabet_size: int, 
                      input_channels: int = 1,
                      hidden_size: int = 256,
                      num_lstm_layers: int = 2) -> CRNN:
    """
    Factory function để tạo CRNN model
    
    Args:
        alphabet_size: Kích thước alphabet (bao gồm blank)
        input_channels: Số channels input
        hidden_size: Hidden size cho LSTM
        num_lstm_layers: Số lớp LSTM
        
    Returns:
        CRNN model instance
    """
    model = CRNN(
        input_channels=input_channels,
        num_classes=alphabet_size,
        hidden_size=hidden_size,
        num_lstm_layers=num_lstm_layers
    )
    
    # Initialize weights
    def init_weights(module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0, 0.01)
            nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LSTM):
            for param in module.parameters():
                if len(param.shape) >= 2:
                    nn.init.orthogonal_(param.data)
                else:
                    nn.init.normal_(param.data)
    
    model.apply(init_weights)
    return model


if __name__ == "__main__":
    # Test CRNN model
    
    # Tạo model
    alphabet_size = 100  # Ví dụ
    model = create_crnn_model(alphabet_size)
    
    # Test input
    batch_size = 4
    height = 32
    width = 128
    channels = 1
    
    x = torch.randn(batch_size, channels, height, width)
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        predictions = model(x)
        
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {predictions.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test CNN feature extractor riêng
    cnn = CNNFeatureExtractor(channels)
    features = cnn(x)
    print(f"CNN features shape: {features.shape}")
    
    print("CRNN model test completed!")