"""Script để extract thông tin từ ảnh sử dụng annotations (bbox) nếu có"""
import sys
from pathlib import Path
import json
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from src.main_pipeline import InvoiceOCRPipeline
from src.extraction import InvoiceExtractor

def parse_annotation_file(annotation_path):
    """Parse annotation file format: x1,y1,x2,y2,x3,y3,x4,y4,text"""
    texts = []
    
    with open(annotation_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # Format: coordinates,text
            parts = line.split(',')
            if len(parts) >= 9:
                # Text là phần cuối (có thể có dấu phẩy trong text)
                text = ','.join(parts[8:])
                texts.append(text)
            else:
                texts.append(line)
    
    return '\n'.join(texts)

def extract_with_bbox(image_path, annotation_path, pipeline):
    """Extract text từ ảnh sử dụng bbox từ annotations"""
    # Đọc annotation để lấy bbox và text
    annotations = []
    
    with open(annotation_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split(',')
            if len(parts) >= 9:
                # Parse coordinates (8 đầu tiên)
                coords = [int(float(p)) for p in parts[:8]]
                text = ','.join(parts[8:])
                
                # Tính bbox từ polygon
                xs = [coords[i] for i in range(0, 8, 2)]
                ys = [coords[i] for i in range(1, 8, 2)]
                
                x_min, x_max = min(xs), max(xs)
                y_min, y_max = min(ys), max(ys)
                
                annotations.append({
                    'bbox': [x_min, y_min, x_max, y_max],
                    'text': text
                })
    
    # Load ảnh
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Không thể đọc ảnh: {image_path}")
        return None
    
    # Extract text từ từng bbox
    ocr_texts = []
    
    for ann in annotations:
        x_min, y_min, x_max, y_max = ann['bbox']
        
        # Crop region
        pad = 5
        h, w = image.shape[:2]
        x_min = max(0, x_min - pad)
        y_min = max(0, y_min - pad)
        x_max = min(w, x_max + pad)
        y_max = min(h, y_max + pad)
        
        crop = image[y_min:y_max, x_min:x_max]
        
        if crop.size == 0:
            continue
        
        # Preprocess crop
        if len(crop.shape) == 3:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        
        # Resize để fit OCR model
        target_height = 32
        h_crop, w_crop = crop.shape[:2]
        if h_crop == 0:
            continue
        
        scale = target_height / h_crop
        new_width = max(1, int(w_crop * scale))
        new_width = min(new_width, 512)  # Max width
        
        crop_resized = cv2.resize(crop, (new_width, target_height), interpolation=cv2.INTER_LANCZOS4)
        
        # Normalize
        crop_normalized = crop_resized.astype(np.float32) / 255.0
        
        # OCR
        try:
            text = pipeline.ocr_engine.recognize(crop_normalized)
            if text.strip():
                ocr_texts.append(text)
        except Exception as e:
            # Nếu OCR fail, dùng text từ annotation
            ocr_texts.append(ann['text'])
    
    # Combine texts
    full_text = '\n'.join(ocr_texts)
    return full_text

def main():
    """Extract thông tin từ ảnh với annotations"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract invoice info with annotations")
    parser.add_argument('--image', type=str, required=True, help='Path to invoice image')
    parser.add_argument('--annotation', type=str, help='Path to annotation file (optional)')
    parser.add_argument('--model', type=str, default='models/best_model.pth', help='Model path')
    parser.add_argument('--output', type=str, help='Output JSON path')
    
    args = parser.parse_args()
    
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Image not found: {image_path}")
        return
    
    print("="*60)
    print("EXTRACTING INVOICE INFO WITH ANNOTATIONS")
    print("="*60)
    
    # Initialize pipeline
    print("\nLoading OCR pipeline...")
    pipeline = InvoiceOCRPipeline(model_path=args.model)
    
    # Method 1: Nếu có annotation file, parse và extract
    if args.annotation and Path(args.annotation).exists():
        print(f"\nUsing annotation file: {args.annotation}")
        
        # Parse annotation để lấy text
        annotation_text = parse_annotation_file(args.annotation)
        print(f"\nText from annotations ({len(annotation_text)} chars):")
        print(annotation_text[:300] + "...")
        
        # Extract info từ annotation text
        extractor = InvoiceExtractor()
        result = extractor.extract_all(annotation_text)
        
    else:
        # Method 2: Tìm annotation file tự động
        annotation_path = image_path.parent.parent / 'annotations' / f"{image_path.stem}.txt"
        
        if annotation_path.exists():
            print(f"\nFound annotation: {annotation_path}")
            
            # Try OCR với bbox từ annotations
            print("\nExtracting text using bbox from annotations...")
            full_text = extract_with_bbox(image_path, annotation_path, pipeline)
            
            if full_text:
                print(f"\nExtracted text ({len(full_text)} chars):")
                print(full_text[:300] + "...")
                
                # Extract info
                extractor = InvoiceExtractor()
                result = extractor.extract_all(full_text)
            else:
                # Fallback: parse annotation directly
                annotation_text = parse_annotation_file(annotation_path)
                extractor = InvoiceExtractor()
                result = extractor.extract_all(annotation_text)
        else:
            # Method 3: Dùng OCR thông thường
            print("\nNo annotation found, using standard OCR...")
            result = pipeline.process_invoice(image_path, output_format='dict')
    
    # Add metadata
    result['_metadata'] = {
        'image_path': str(image_path),
        'extraction_method': 'annotations' if args.annotation or annotation_path.exists() else 'ocr'
    }
    
    # Print results
    print("\n" + "="*60)
    print("EXTRACTION RESULTS:")
    print("="*60)
    for key, value in result.items():
        if key != '_metadata' and value:
            print(f"  {key}: {value}")
    
    # Save output
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        
        print(f"\nResults saved to: {output_path}")
    
    print("\n" + "="*60)
    print("COMPLETED!")
    print("="*60)

if __name__ == "__main__":
    main()

