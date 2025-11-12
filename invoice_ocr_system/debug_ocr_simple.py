"""Script to debug OCR output"""
import sys
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).parent))

from src.main_pipeline import InvoiceOCRPipeline

def main():
    image_path = "data/raw/sroie/images/X51008099071.jpg"
    
    print("="*60)
    print("DEBUG OCR OUTPUT")
    print("="*60)
    
    # Initialize pipeline
    pipeline = InvoiceOCRPipeline(
        model_path="models/best_model.pth",
        alphabet_path="config/alphabet.json"
    )
    
    # Preprocess
    print("\n1. Preprocessing...")
    text_images = pipeline.preprocessor.preprocess_for_ocr(image_path)
    print(f"   Found {len(text_images)} text regions")
    
    # OCR all regions
    print("\n2. OCR Recognition (all regions):")
    all_recognized = pipeline.ocr_engine.recognize_batch(text_images)
    
    print(f"   Total regions: {len(all_recognized)}")
    non_empty = [t for t in all_recognized if t.strip()]
    print(f"   Non-empty texts: {len(non_empty)}")
    
    # Show all non-empty texts
    print("\n   All non-empty OCR texts:")
    for i, text in enumerate(all_recognized):
        if text.strip():
            print(f"     [{i+1}] '{text}'")
    
    # Combine
    print("\n3. Combined text (after filtering and combining):")
    filtered_texts = pipeline._filter_ocr_results(all_recognized)
    print(f"   After filtering: {len(filtered_texts)} texts")
    full_text = pipeline._combine_ocr_texts(filtered_texts)
    print(f"\n   Full combined text:")
    print(f"   '{full_text}'")
    print(f"\n   Lines ({len(full_text.split(chr(10)))}):")
    for i, line in enumerate(full_text.split('\n')):
        if line.strip():
            print(f"     [{i+1}] '{line}'")
    
    # Extraction
    print("\n4. Extraction results:")
    extracted = pipeline.extractor.extract_all(full_text)
    print(json.dumps(extracted, indent=2, ensure_ascii=False))
    
    print("\n" + "="*60)

if __name__ == "__main__":
    main()

