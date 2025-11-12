# Hệ Thống OCR Nhận Dạng Hóa Đơn Song Ngữ Anh-Việt

## 🎯 Mục tiêu
Xây dựng một hệ thống OCR hoàn toàn **offline**, **tự huấn luyện mô hình từ đầu** để nhận dạng và trích xuất dữ liệu từ hóa đơn song ngữ Anh-Việt. **KHÔNG sử dụng bất kỳ API hoặc OCR có sẵn nào** (Google Vision, Tesseract, EasyOCR, PaddleOCR, v.v.).

## ✨ Đặc điểm nổi bật

- ✅ **100% Offline** - Không cần internet
- ✅ **Tự huấn luyện** - Train model từ đầu với synthetic data
- ✅ **Song ngữ Anh-Việt** - Hỗ trợ đầy đủ ký tự tiếng Việt có dấu
- ✅ **Deep Learning** - CRNN (CNN + BiLSTM + CTC Loss)
- ✅ **Trích xuất thông tin** - NLP + Regex cho structured output
- ✅ **No API Dependencies** - Hoàn toàn độc lập

## 🏗️ Cấu trúc dự án

```
invoice_ocr_system/
├── src/
│   ├── preprocessing/      # Module tiền xử lý ảnh
│   │   ├── image_processor.py    # Xử lý ảnh, phát hiện text regions
│   │   └── __init__.py
│   ├── model/             # Mô hình CRNN (CNN + BiLSTM + CTC)
│   │   ├── crnn.py              # Kiến trúc CRNN model
│   │   ├── alphabet.py          # Bộ ký tự Anh-Việt
│   │   └── __init__.py
│   ├── training/          # Training scripts và data generators
│   │   ├── trainer.py           # Training loop
│   │   ├── data_generator.py   # Synthetic data generation
│   │   └── __init__.py
│   ├── extraction/        # Trích xuất thông tin hóa đơn
│   │   ├── invoice_extractor.py # NLP + Regex extraction
│   │   └── __init__.py
│   ├── utils/             # Utilities và helper functions
│   │   ├── helpers.py
│   │   └── __init__.py
│   ├── main_pipeline.py   # Pipeline chính
│   └── __init__.py
├── data/
│   ├── raw/              # Dữ liệu thô (ảnh hóa đơn)
│   └── processed/        # Dữ liệu đã xử lý
├── models/               # Mô hình đã huấn luyện
├── output/               # Kết quả OCR (JSON/CSV)
├── config/               # File cấu hình
│   ├── config.py
│   └── alphabet.json
├── logs/                 # Training logs
├── train.py             # Script huấn luyện
├── inference.py         # Script inference
├── examples.py          # Ví dụ sử dụng
├── requirements.txt     # Dependencies
└── README.md
```

## 🧠 Thuật toán sử dụng

### 1. CNN (Convolutional Neural Network) - 1998
- **Mục đích**: Trích xuất đặc trưng hình ảnh từ ký tự
- **Kiến trúc**: VGG-style với 5 convolutional blocks
- **Output**: Feature maps (512 channels)

### 2. LSTM (Long Short-Term Memory) - 1997
- **Mục đích**: Học ngữ cảnh tuần tự trong từ/câu
- **Kiến trúc**: Bidirectional LSTM (2 layers)
- **Output**: Sequence features với context

### 3. CTC Loss (Connectionist Temporal Classification) - 2006
- **Mục đích**: Training alignment-free (không cần align input-output)
- **Ưu điểm**: Tự động học correspondence giữa timesteps và characters
- **Sử dụng**: Blank symbol để handle variable length

### 4. NLP + Regular Expression
- **Mục đích**: Trích xuất thông tin có cấu trúc từ OCR text
- **Techniques**: Pattern matching, keyword detection, heuristics
- **Output**: Structured JSON data

## 🚀 Cài đặt

### Yêu cầu hệ thống
- Python 3.8+
- CUDA (optional, cho GPU acceleration)
- RAM: 8GB+ (16GB recommended cho training)

### Cài đặt dependencies

```bash
# Clone hoặc copy project
cd invoice_ocr_system

# Cài đặt packages
pip install -r requirements.txt
```

## � Hướng dẫn sử dụng

### 1. Chạy Examples (Khuyến nghị cho người mới)

```bash
python examples.py
```

Examples bao gồm:
- Preprocessing ảnh hóa đơn
- Làm việc với Alphabet
- Trích xuất thông tin
- Generate synthetic training data
- Full OCR pipeline

### 2. Huấn luyện Model

```bash
# Training với config mặc định
python train.py

# Training với custom config
python train.py --epochs 100 --batch-size 64 --lr 0.001

# Resume từ checkpoint
python train.py --resume models/checkpoint_epoch_50.pth
```

**Tham số training:**
- `--epochs`: Số epochs (default: 100)
- `--batch-size`: Batch size (default: 64)
- `--lr`: Learning rate (default: 0.001)
- `--model-dir`: Thư mục lưu models (default: models)
- `--log-dir`: Thư mục lưu logs (default: logs)

**Training process:**
1. Generate 100,000 synthetic text images per epoch
2. Augmentation: noise, blur, rotation
3. CTC loss optimization
4. Validation sau mỗi epoch
5. Auto save best model
6. Early stopping nếu không improve

### 3. Inference - Nhận dạng hóa đơn

```bash
# Single image
python inference.py --image data/raw/invoice.jpg --output result.json

# Batch processing
python inference.py --batch "data/raw/*.jpg" --output-dir output/

# Chỉ định model và device
python inference.py --image invoice.jpg --model models/best_model.pth --device cuda
```

### 4. Sử dụng trong Code

```python
from src.main_pipeline import InvoiceOCRPipeline

# Khởi tạo pipeline
pipeline = InvoiceOCRPipeline(
    model_path="models/best_model.pth",
    alphabet_path="config/alphabet.json"
)

# Nhận dạng single invoice
result = pipeline.process_invoice(
    "path/to/invoice.jpg",
    output_format='dict',
    save_path='output/result.json'
)

# In kết quả
print(f"Store: {result['store_name']}")
print(f"Total: {result['total_amount']}")
print(f"Items: {len(result['items'])}")

# Batch processing
results = pipeline.process_batch(
    image_paths=['invoice1.jpg', 'invoice2.jpg'],
    output_dir='output'
)
```

## 🎯 Output Format

```json
{
  "store_name": "CỬA HÀNG CAFÉ SÀI GÒN",
  "address": "123 Nguyễn Huệ, Quận 1, TP.HCM",
  "phone": "0901234567",
  "date": "2025-10-24",
  "time": "14:30:00",
  "invoice_id": "HD001234",
  "items": [
    {
      "name": "Cà phê đen",
      "quantity": 2,
      "unit_price": 25000,
      "total_price": 50000
    },
    {
      "name": "Bánh mì thịt",
      "quantity": 1,
      "unit_price": 20000,
      "total_price": 20000
    }
  ],
  "total_amount": 85000,
  "_metadata": {
    "image_path": "invoice.jpg",
    "num_text_regions": 15,
    "ocr_text": "..."
  }
}
```

## 📊 Pipeline Flow

```
Input Image (JPEG/PNG/PDF)
    ↓
┌─────────────────────────────────────┐
│  1. PREPROCESSING                   │
│  - Load image                       │
│  - Grayscale conversion             │
│  - Noise reduction (Gaussian blur)  │
│  - Thresholding (adaptive)          │
│  - Text region detection            │
│  - Crop & resize (32px height)      │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  2. OCR RECOGNITION (CRNN)          │
│  - CNN feature extraction           │
│  - BiLSTM sequence modeling         │
│  - CTC decoding                     │
│  - Text output                      │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  3. INFORMATION EXTRACTION          │
│  - Regex pattern matching           │
│  - Keyword detection                │
│  - Field extraction                 │
│  - Data structuring                 │
└─────────────────────────────────────┘
    ↓
Output JSON/CSV
```

## 🔬 Chi tiết kỹ thuật

### CRNN Architecture

```
Input: (Batch, 1, 32, Width)
    ↓
CNN Feature Extractor:
  Conv(64) → Pool(2x2)
  Conv(128) → Pool(2x2)
  Conv(256) → Conv(256) → Pool(2x1)
  Conv(512) → Pool(2x1)
  Conv(512) → Pool(2x1)
Output: (Batch, 512, Width/4)
    ↓
Reshape: (Batch, Width/4, 512)
    ↓
BiLSTM Layer 1: (Batch, Width/4, 256)
BiLSTM Layer 2: (Batch, Width/4, 256)
    ↓
Linear: (Batch, Width/4, AlphabetSize)
    ↓
Log Softmax + CTC Loss
```

### Alphabet Support

**Tổng cộng: ~256 ký tự**
- Chữ cái Latin: a-z, A-Z (52)
- Chữ số: 0-9 (10)
- Ký tự đặc biệt: ~40 (space, punctuation, currency)
- Ký tự tiếng Việt: ~150 (nguyên âm, phụ âm có dấu)
- Blank symbol: 1 (cho CTC)

## 📈 Performance Tips

### Training
- **GPU**: Training nhanh hơn 10-20x so với CPU
- **Batch size**: Tăng batch size nếu có đủ VRAM
- **Epochs**: 50-100 epochs thường đủ cho convergence
- **Data**: Càng nhiều synthetic data càng tốt

### Inference
- **Batch processing**: Xử lý nhiều ảnh cùng lúc nhanh hơn
- **GPU**: Inference nhanh hơn 5-10x
- **Image size**: Ảnh quá lớn nên resize trước khi xử lý

## 🐛 Troubleshooting

### Model chưa train
```
Error: Model not found: models/best_model.pth
Solution: python train.py --epochs 50
```

### Out of memory
```
Error: CUDA out of memory
Solution: Giảm batch_size trong config hoặc dùng CPU
```

### No text regions detected
```
Warning: No text regions found
Solution: Kiểm tra chất lượng ảnh, ánh sáng, độ tương phản
```

## 📝 Notes

- **Training time**: 2-5 giờ cho 100 epochs (GPU), 20-50 giờ (CPU)
- **Model size**: ~50-100 MB
- **Accuracy**: Phụ thuộc vào chất lượng ảnh và số epochs training
- **Vietnamese support**: Full support cho tất cả dấu thanh điệu

## 🎓 Tham khảo

- CNN: LeCun et al., 1998
- LSTM: Hochreiter & Schmidhuber, 1997
- CTC: Graves et al., 2006
- CRNN: Shi et al., 2015

## 📄 License

MIT License - Free to use and modify

## 🤝 Đóng góp

Mọi đóng góp đều được chào đón! Vui lòng tạo pull request hoặc issue.

---

**Developed with ❤️ for Vietnamese Invoice OCR**