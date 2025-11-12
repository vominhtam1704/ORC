"""
Example script - Demonstration của Invoice OCR System

Ví dụ sử dụng hệ thống OCR cho các use case khác nhau
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.preprocessing import ImagePreprocessor
from src.model import get_default_alphabet
from src.extraction import InvoiceExtractor
from src.main_pipeline import InvoiceOCRPipeline


def example_1_preprocessing():
    """
    Example 1: Preprocessing ảnh hóa đơn
    """
    print("\n" + "="*60)
    print("EXAMPLE 1: Image Preprocessing")
    print("="*60)
    
    # Tạo preprocessor
    preprocessor = ImagePreprocessor(target_height=32)
    
    # Giả sử có ảnh hóa đơn
    test_image = "data/raw/test_invoice.jpg"
    
    if Path(test_image).exists():
        # Process ảnh
        text_images = preprocessor.preprocess_for_ocr(test_image)
        print(f"\nĐã tìm thấy {len(text_images)} vùng text")
        
        # Lưu debug images
        preprocessor.save_debug_images(test_image, "output/debug")
        print("Debug images đã lưu tại: output/debug")
    else:
        print(f"\nKhông tìm thấy ảnh test: {test_image}")
        print("Vui lòng thêm ảnh hóa đơn vào thư mục data/raw/")


def example_2_alphabet():
    """
    Example 2: Làm việc với Alphabet
    """
    print("\n" + "="*60)
    print("EXAMPLE 2: Alphabet System")
    print("="*60)
    
    # Tạo alphabet
    alphabet = get_default_alphabet()
    
    print(f"\nAlphabet size: {alphabet.size} characters")
    print(f"Blank index: {alphabet.blank_idx}")
    
    # Test encoding/decoding
    test_texts = [
        "Hello World",
        "Hóa đơn: 123,456 VNĐ",
        "Café Sài Gòn"
    ]
    
    print("\nEncoding/Decoding Test:")
    for text in test_texts:
        indices = alphabet.encode(text)
        decoded = alphabet.decode(indices)
        print(f"  Original: {text}")
        print(f"  Encoded:  {indices[:10]}...")
        print(f"  Decoded:  {decoded}")
        print(f"  Match:    {text == decoded}\n")
    
    # Save alphabet
    alphabet.save_alphabet("config/alphabet.json")
    print("Alphabet đã lưu tại: config/alphabet.json")


def example_3_extraction():
    """
    Example 3: Trích xuất thông tin từ OCR text
    """
    print("\n" + "="*60)
    print("EXAMPLE 3: Information Extraction")
    print("="*60)
    
    # Sample OCR text
    sample_text = """
    CỬA HÀNG CAFÉ SÀI GÒN
    Địa chỉ: 123 Nguyễn Huệ, Quận 1, TP.HCM
    ĐT: 0901234567
    
    HÓA ĐƠN BÁN HÀNG
    Số: HD001234
    Ngày: 24/10/2025
    Giờ: 14:30:00
    
    Cà phê đen         2    25,000    50,000
    Bánh mì thịt       1    20,000    20,000
    Nước cam           1    15,000    15,000
    
    Tổng cộng:                        85,000 VNĐ
    
    Cảm ơn quý khách!
    """
    
    # Extract information
    extractor = InvoiceExtractor()
    result = extractor.extract_all(sample_text)
    
    # Print results
    print("\nExtracted Information:")
    print(f"  Store Name:   {result['store_name']}")
    print(f"  Address:      {result['address']}")
    print(f"  Phone:        {result['phone']}")
    print(f"  Date:         {result['date']}")
    print(f"  Time:         {result['time']}")
    print(f"  Invoice ID:   {result['invoice_id']}")
    print(f"  Total Amount: {result['total_amount']}")
    
    if result['items']:
        print(f"\n  Items ({len(result['items'])}):")
        for i, item in enumerate(result['items'], 1):
            print(f"    {i}. {item['name']}: "
                  f"{item['quantity']} x {item['unit_price']:,} = "
                  f"{item['total_price']:,} VNĐ")
    
    # Save as JSON
    import json
    with open('output/example_extraction.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("\nKết quả đã lưu tại: output/example_extraction.json")


def example_4_full_pipeline():
    """
    Example 4: Complete OCR Pipeline
    """
    print("\n" + "="*60)
    print("EXAMPLE 4: Full OCR Pipeline")
    print("="*60)
    
    # Check if model exists
    model_path = "models/best_model.pth"
    
    if not Path(model_path).exists():
        print(f"\nModel chưa được train: {model_path}")
        print("Vui lòng chạy training trước:")
        print("  python train.py --epochs 50 --batch-size 32")
        return
    
    # Initialize pipeline
    print("\nInitializing pipeline...")
    pipeline = InvoiceOCRPipeline(model_path=model_path)
    
    # Process invoice
    test_image = "data/raw/test_invoice.jpg"
    
    if Path(test_image).exists():
        print(f"\nProcessing: {test_image}")
        
        result = pipeline.process_invoice(
            test_image,
            output_format='dict',
            save_path='output/example_result.json'
        )
        
        print("\nResults:")
        print(f"  Store: {result.get('store_name')}")
        print(f"  Total: {result.get('total_amount')}")
        print(f"  Items: {len(result.get('items', []))}")
        print("\nFull results saved to: output/example_result.json")
        
    else:
        print(f"\nKhông tìm thấy ảnh test: {test_image}")
        print("Vui lòng thêm ảnh hóa đơn để test")


def example_5_training_data():
    """
    Example 5: Generate synthetic training data
    """
    print("\n" + "="*60)
    print("EXAMPLE 5: Synthetic Training Data")
    print("="*60)
    
    from src.training import SyntheticTextGenerator, TextRenderer
    from src.model import get_default_alphabet
    import cv2
    
    # Create generators
    alphabet = get_default_alphabet()
    text_gen = SyntheticTextGenerator(alphabet)
    renderer = TextRenderer(target_height=32)
    
    # Generate some examples
    print("\nGenerating 10 synthetic text images...")
    
    import os
    os.makedirs('output/synthetic_samples', exist_ok=True)
    
    for i in range(10):
        # Generate text
        text = text_gen.generate_random_text()
        
        # Render image
        pil_img = renderer.render_text(text)
        
        # Apply augmentation effects
        pil_img = renderer.apply_effects(pil_img)
        
        # Convert PIL to OpenCV format
        import numpy as np
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        # Save
        cv2.imwrite(f'output/synthetic_samples/sample_{i+1}.jpg', img)
        print(f"  {i+1}. {text}")
    
    print("\nSynthetic images saved to: output/synthetic_samples/")


def main():
    """Run all examples"""
    print("\n" + "="*70)
    print(" "*15 + "INVOICE OCR SYSTEM - EXAMPLES")
    print("="*70)
    
    # Tạo directories
    Path('output').mkdir(exist_ok=True)
    Path('data/raw').mkdir(exist_ok=True, parents=True)
    Path('config').mkdir(exist_ok=True)
    
    # Run examples
    try:
        example_1_preprocessing()
        example_2_alphabet()
        example_3_extraction()
        example_5_training_data()
        example_4_full_pipeline()  # Last vì cần trained model
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*70)
    print("Examples completed!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()