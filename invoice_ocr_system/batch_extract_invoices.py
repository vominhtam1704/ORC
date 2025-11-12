"""Script để batch extract thông tin từ nhiều ảnh hóa đơn"""
import sys
from pathlib import Path
import json
import glob

sys.path.insert(0, str(Path(__file__).parent))

from extract_with_annotations import main as extract_single
from src.extraction import InvoiceExtractor

def batch_extract(image_dir, output_dir, model_path='models/best_model.pth', limit=None):
    """Extract thông tin từ nhiều ảnh"""
    
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Tìm tất cả ảnh
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_paths = []
    
    for ext in image_extensions:
        image_paths.extend(image_dir.glob(ext))
        image_paths.extend(image_dir.glob(ext.upper()))
    
    if limit:
        image_paths = image_paths[:limit]
    
    print("="*60)
    print(f"BATCH EXTRACTION - {len(image_paths)} images")
    print("="*60)
    
    results = []
    success_count = 0
    
    for i, image_path in enumerate(image_paths, 1):
        print(f"\n[{i}/{len(image_paths)}] Processing: {image_path.name}")
        
        try:
            # Tìm annotation
            annotation_path = image_path.parent.parent / 'annotations' / f"{image_path.stem}.txt"
            
            # Import và run extraction
            from extract_with_annotations import extract_with_bbox, parse_annotation_file
            from src.main_pipeline import InvoiceOCRPipeline
            from src.extraction import InvoiceExtractor
            
            pipeline = InvoiceOCRPipeline(model_path=model_path)
            extractor = InvoiceExtractor()
            
            # Extract text
            if annotation_path.exists():
                # Sử dụng annotations
                full_text = extract_with_bbox(image_path, annotation_path, pipeline)
                if not full_text:
                    # Fallback to parsing annotation
                    full_text = parse_annotation_file(annotation_path)
            else:
                # Dùng OCR thông thường
                result = pipeline.process_invoice(image_path, output_format='dict')
                full_text = result.get('_metadata', {}).get('ocr_text', '')
            
            # Extract info
            result = extractor.extract_all(full_text)
            result['_metadata'] = {
                'image_path': str(image_path),
                'has_annotation': annotation_path.exists()
            }
            
            results.append(result)
            success_count += 1
            
            # Print summary
            extracted = [k for k, v in result.items() if k != '_metadata' and v]
            print(f"  Extracted: {', '.join(extracted)}")
            
        except Exception as e:
            print(f"  ERROR: {str(e)}")
            results.append({
                'error': str(e),
                'image_path': str(image_path),
                '_metadata': {'failed': True}
            })
    
    # Save results
    output_file = output_dir / 'batch_results.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    # Statistics
    print("\n" + "="*60)
    print("BATCH EXTRACTION SUMMARY")
    print("="*60)
    print(f"Total images: {len(image_paths)}")
    print(f"Successful: {success_count}")
    print(f"Failed: {len(image_paths) - success_count}")
    
    # Count extracted fields
    field_counts = {}
    for result in results:
        if 'error' not in result:
            for key, value in result.items():
                if key != '_metadata' and value:
                    field_counts[key] = field_counts.get(key, 0) + 1
    
    print(f"\nFields extracted:")
    for field, count in sorted(field_counts.items(), key=lambda x: -x[1]):
        print(f"  {field}: {count}/{len(image_paths)} ({100*count/len(image_paths):.1f}%)")
    
    print(f"\nResults saved to: {output_file}")
    print("="*60)

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Batch extract invoice information")
    parser.add_argument('--image-dir', type=str, required=True, help='Directory containing invoice images')
    parser.add_argument('--output-dir', type=str, default='output/batch', help='Output directory')
    parser.add_argument('--model', type=str, default='models/best_model.pth', help='Model path')
    parser.add_argument('--limit', type=int, help='Limit number of images to process')
    
    args = parser.parse_args()
    
    batch_extract(args.image_dir, args.output_dir, args.model, args.limit)

if __name__ == "__main__":
    main()

