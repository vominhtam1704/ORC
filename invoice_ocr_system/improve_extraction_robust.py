"""Script để cải thiện extraction để hoạt động với OCR output kém"""
import sys
from pathlib import Path
import json
import re

sys.path.insert(0, str(Path(__file__).parent))

from src.extraction.invoice_extractor import InvoiceExtractor

def improve_extraction():
    """Cải thiện extraction để làm việc với OCR output kém hơn"""
    
    extractor = InvoiceExtractor()
    
    # Test với OCR output hiện tại
    test_text = """G KGS X E3 E: Q E(: 9 TM 0 SX R 0. HE"""
    
    print("="*60)
    print("IMPROVING EXTRACTION FOR POOR OCR OUTPUT")
    print("="*60)
    
    print(f"\nTest OCR text: '{test_text}'")
    
    # Extract
    result = extractor.extract_all(test_text)
    
    print("\nCurrent extraction result:")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    
    # Suggestions
    print("\n" + "="*60)
    print("SUGGESTIONS TO IMPROVE:")
    print("="*60)
    print("""
1. OCR Model cần fine-tune với real invoice data
   - Hiện tại model chỉ train với synthetic data
   - Chạy: python finetune_real_data.py

2. Preprocessing cần cải thiện
   - Hiện tại không tìm được text regions tự nhiên (0 regions)
   - Phải dùng grid-based approach (48 regions nhỏ)
   - Cần text detection tốt hơn (EAST/CRAFT hoặc cải thiện contour detection)

3. Extraction có thể cải thiện để làm việc với partial text
   - Pattern matching flexible hơn
   - Sử dụng fuzzy matching
   - Tích hợp với ML-based NER
    """)

if __name__ == "__main__":
    improve_extraction()

