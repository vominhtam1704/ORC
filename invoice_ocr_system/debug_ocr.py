"""Script để debug OCR output chi tiết"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.main_pipeline import InvoiceOCRPipeline

def main():
    image_path = "data/raw/sroie/images/X51008099071.jpg"
    
    print("="*60)
    print("DEBUG OCR OUTPUT")
    print("="*60)
    
    # Khởi tạo pipeline
    pipeline = InvoiceOCRPipeline(
        model_path="models/best_model.pth",
        alphabet_path="config/alphabet.json"
    )
    
    # Preprocess
    print("\n1. Preprocessing...")
    text_images = pipeline.preprocessor.preprocess_for_ocr(image_path)
    print(f"   Found {len(text_images)} text regions")
    
    # OCR từng region
    print("\n2. OCR Recognition (tung region):")
    all_texts = []
    for i, img in enumerate(text_images[:20]):  # Show first 20
        text = pipeline.ocr_engine.recognize(img)
        if text.strip():
            print(f"   Region {i+1}: '{text}'")
            all_texts.append(text)
    
    # Combine
    print("\n3. Combined text:")
    full_text = pipeline._combine_ocr_texts(all_texts)
    print(f"   Full text ({len(full_text)} chars):")
    print(f"   {full_text}")
    print(f"   Lines: {full_text.split(chr(10))}")
    
    # Extraction
    print("\n4. Extraction:")
    extracted = pipeline.extractor.extract_all(full_text)
    print(f"   Store name: {extracted.get('store_name')}")
    print(f"   Total: {extracted.get('total_amount')}")
    print(f"   Items: {len(extracted.get('items', []))}")
    
    # In toàn bộ OCR text từ tất cả regions
    print("\n5. All OCR texts (full):")
    all_recognized = pipeline.ocr_engine.recognize_batch(text_images)
    print(f"   Total regions: {len(all_recognized)}")
    print(f"   Non-empty texts: {sum(1 for t in all_recognized if t.strip())}")
    print("\n   First 30 non-empty texts:")
    count = 0
    for i, text in enumerate(all_recognized):
        if text.strip() and count < 30:
            print(f"     [{i+1}] '{text}'")
            count += 1

if __name__ == "__main__":
    main()

