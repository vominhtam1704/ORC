"""Script đánh giá model trên test set"""
import sys
from pathlib import Path
import glob
import json

sys.path.insert(0, str(Path(__file__).parent))

from src.main_pipeline import InvoiceOCRPipeline

def evaluate_model(model_path="models/best_model.pth", test_dir="data/raw/sroie/images", num_samples=10):
    """Đánh giá model trên một số ảnh test"""
    
    print("="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    # Khởi tạo pipeline
    print("\nLoading model...")
    pipeline = InvoiceOCRPipeline(model_path=model_path)
    
    # Tìm ảnh test
    test_images = glob.glob(f"{test_dir}/*.jpg")[:num_samples]
    
    if not test_images:
        print(f"No test images found in {test_dir}")
        return
    
    print(f"\nTesting on {len(test_images)} images...")
    print("-"*60)
    
    results = {
        'total': len(test_images),
        'successful': 0,
        'failed': 0,
        'with_store_name': 0,
        'with_total': 0,
        'with_items': 0
    }
    
    for i, img_path in enumerate(test_images, 1):
        try:
            result = pipeline.process_invoice(img_path, output_format='dict')
            
            if result:
                results['successful'] += 1
                
                if result.get('store_name'):
                    results['with_store_name'] += 1
                
                if result.get('total_amount'):
                    results['with_total'] += 1
                
                if result.get('items') and len(result['items']) > 0:
                    results['with_items'] += 1
                
                print(f"{i:2d}. {Path(img_path).name}: ✓")
                print(f"    Store: {result.get('store_name', 'N/A')}")
                print(f"    Total: {result.get('total_amount', 'N/A')}")
                print(f"    Items: {len(result.get('items', []))}")
            else:
                results['failed'] += 1
                print(f"{i:2d}. {Path(img_path).name}: ✗ (no result)")
                
        except Exception as e:
            results['failed'] += 1
            print(f"{i:2d}. {Path(img_path).name}: ✗ Error - {str(e)}")
    
    print("-"*60)
    print("\nSUMMARY:")
    print(f"  Total images: {results['total']}")
    print(f"  Successful: {results['successful']} ({results['successful']/results['total']*100:.1f}%)")
    print(f"  Failed: {results['failed']} ({results['failed']/results['total']*100:.1f}%)")
    print(f"  With store name: {results['with_store_name']} ({results['with_store_name']/results['total']*100:.1f}%)")
    print(f"  With total amount: {results['with_total']} ({results['with_total']/results['total']*100:.1f}%)")
    print(f"  With items: {results['with_items']} ({results['with_items']/results['total']*100:.1f}%)")
    print("="*60)
    
    return results

if __name__ == "__main__":
    evaluate_model()

