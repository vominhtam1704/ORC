"""Test OCR với annotation bboxes từ dataset"""
import sys
from pathlib import Path
import cv2
import json

sys.path.insert(0, str(Path(__file__).parent))

from src.main_pipeline import InvoiceOCRPipeline

def parse_annotation_line(line: str):
    """Parse annotation line: x1,y1,x2,y2,x3,y3,x4,y4,text"""
    parts = line.strip().split(',')
    if len(parts) < 9:
        return None
    
    coords = [float(p) for p in parts[:8]]
    text = ','.join(parts[8:]).strip()
    
    xs = coords[0::2]
    ys = coords[1::2]
    
    xmin, ymin = int(min(xs)), int(min(ys))
    xmax, ymax = int(max(xs)), int(max(ys))
    
    return [xmin, ymin, xmax, ymax], text

def test_with_annotations(image_name="X51008099071"):
    """Test OCR với annotation bboxes"""
    
    image_path = f"data/raw/sroie/images/{image_name}.jpg"
    annotation_path = f"data/raw/sroie/annotations/{image_name}.txt"
    
    print("="*60)
    print("TEST OCR WITH ANNOTATION BBOXES")
    print("="*60)
    print(f"Image: {image_path}")
    print(f"Annotation: {annotation_path}\n")
    
    # Load annotations
    annotations = []
    if Path(annotation_path).exists():
        with open(annotation_path, 'r', encoding='utf-8') as f:
            for line in f:
                parsed = parse_annotation_line(line)
                if parsed:
                    bbox, text = parsed
                    annotations.append({'bbox': bbox, 'label': text})
    
    print(f"Found {len(annotations)} annotations\n")
    
    # Initialize pipeline
    pipeline = InvoiceOCRPipeline(
        model_path="models/best_model.pth",
        alphabet_path="config/alphabet.json"
    )
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Cannot load image {image_path}")
        return
    
    print("Testing OCR on annotated regions:")
    print("-"*60)
    
    correct = 0
    total = 0
    
    results = []
    
    # Test với từng annotation
    for i, ann in enumerate(annotations[:20]):  # Test first 20
        bbox = ann['bbox']
        true_text = ann['label']
        
        x_min, y_min, x_max, y_max = bbox
        
        # Crop region
        padding = 5
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(image.shape[1], x_max + padding)
        y_max = min(image.shape[0], y_max + padding)
        
        cropped = image[y_min:y_max, x_min:x_max]
        
        if cropped.size == 0:
            continue
        
        # Preprocess
        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY) if len(cropped.shape) == 3 else cropped
        
        # Resize và normalize
        h, w = gray.shape
        target_h = 32
        scale = target_h / h
        new_w = max(1, int(w * scale))
        if new_w > 256:
            new_w = 256
        
        resized = cv2.resize(gray, (new_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        normalized = resized.astype(np.float32) / 255.0
        
        # OCR
        predicted_text = pipeline.ocr_engine.recognize(normalized)
        
        # Compare
        match = predicted_text.strip().upper() == true_text.strip().upper()
        if match:
            correct += 1
        
        total += 1
        
        status = "OK" if match else "NO"
        results.append({
            'index': i+1,
            'true': true_text,
            'predicted': predicted_text,
            'match': match
        })
        
        if i < 15:  # Show first 15
            print(f"[{i+1:2d}] {status} True: '{true_text[:40]}'")
            print(f"      Pred:  '{predicted_text[:40]}'")
            if not match:
                print(f"      MISMATCH")
    
    print("-"*60)
    print(f"\nAccuracy: {correct}/{total} = {correct/total*100:.1f}%")
    
    # Save results
    output_file = f"output/test_annotation_results_{image_name}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'image': image_name,
            'total_annotations': len(annotations),
            'tested': total,
            'correct': correct,
            'accuracy': correct/total if total > 0 else 0,
            'results': results
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to: {output_file}")

if __name__ == "__main__":
    import numpy as np
    test_with_annotations()

