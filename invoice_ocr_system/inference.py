"""
Script inference - nhận dạng hóa đơn

Usage:
    python inference.py --image path/to/invoice.jpg --model models/best_model.pth
    python inference.py --image invoice.jpg --output result.json
    python inference.py --batch data/raw/*.jpg --output-dir output/

Workflow:
1. Load trained model
2. Preprocess invoice image
3. OCR recognition
4. Extract structured information
5. Save results
"""

import argparse
import sys
from pathlib import Path
import glob

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.main_pipeline import InvoiceOCRPipeline
from src.utils import setup_logger, create_directories


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Invoice OCR Inference')
    
    parser.add_argument('--image', type=str, default=None,
                       help='Path to single invoice image')
    parser.add_argument('--batch', type=str, default=None,
                       help='Glob pattern for batch processing (e.g., data/raw/*.jpg)')
    parser.add_argument('--model', type=str, default='models/best_model.pth',
                       help='Path to trained model')
    parser.add_argument('--alphabet', type=str, default='config/alphabet.json',
                       help='Path to alphabet config')
    parser.add_argument('--output', type=str, default=None,
                       help='Output JSON file for single image')
    parser.add_argument('--output-dir', type=str, default='output',
                       help='Output directory for batch processing')
    parser.add_argument('--device', type=str, default=None,
                       help='Device: cuda or cpu (auto-detect if None)')
    parser.add_argument('--debug', action='store_true',
                       help='Save debug images')
    
    return parser.parse_args()


def main():
    """Main inference function"""
    # Parse arguments
    args = parse_args()
    
    # Validate arguments
    if args.image is None and args.batch is None:
        print("Error: Must specify either --image or --batch")
        sys.exit(1)
    
    # Setup logger
    logger = setup_logger('inference', 'logs/inference.log')
    logger.info("="*60)
    logger.info("Invoice OCR Inference")
    logger.info("="*60)
    
    # Create directories
    create_directories([args.output_dir, 'logs'])
    
    # Check model exists
    if not Path(args.model).exists():
        logger.error(f"Model not found: {args.model}")
        logger.error("Please train a model first using train.py")
        sys.exit(1)
    
    # Initialize pipeline
    logger.info("\nInitializing OCR pipeline...")
    logger.info(f"  Model: {args.model}")
    logger.info(f"  Alphabet: {args.alphabet}")
    logger.info(f"  Device: {args.device if args.device else 'auto-detect'}")
    
    try:
        pipeline = InvoiceOCRPipeline(
            model_path=args.model,
            alphabet_path=args.alphabet,
            device=args.device
        )
    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {str(e)}")
        sys.exit(1)
    
    # Single image processing
    if args.image:
        logger.info(f"\nProcessing single image: {args.image}")
        
        if not Path(args.image).exists():
            logger.error(f"Image not found: {args.image}")
            sys.exit(1)
        
        try:
            # Process
            result = pipeline.process_invoice(
                args.image,
                output_format='dict',
                save_path=args.output
            )
            
            # Print result
            logger.info("\n" + "="*60)
            logger.info("EXTRACTION RESULTS")
            logger.info("="*60)
            
            logger.info(f"Store Name: {result.get('store_name')}")
            logger.info(f"Address: {result.get('address')}")
            logger.info(f"Phone: {result.get('phone')}")
            logger.info(f"Date: {result.get('date')}")
            logger.info(f"Time: {result.get('time')}")
            logger.info(f"Invoice ID: {result.get('invoice_id')}")
            logger.info(f"Total Amount: {result.get('total_amount')}")
            
            if result.get('items'):
                logger.info(f"\nItems ({len(result['items'])}):")
                for i, item in enumerate(result['items'], 1):
                    logger.info(f"  {i}. {item.get('name')} - "
                              f"Qty: {item.get('quantity')} - "
                              f"Price: {item.get('total_price')}")
            
            logger.info("="*60)
            
            if args.output:
                logger.info(f"\nResults saved to: {args.output}")
            
        except Exception as e:
            logger.error(f"Processing failed: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            sys.exit(1)
    
    # Batch processing
    elif args.batch:
        logger.info(f"\nBatch processing: {args.batch}")
        
        # Find files
        image_files = glob.glob(args.batch)
        
        if not image_files:
            logger.error(f"No images found matching pattern: {args.batch}")
            sys.exit(1)
        
        logger.info(f"Found {len(image_files)} images")
        
        try:
            # Process batch
            results = pipeline.process_batch(
                image_files,
                output_dir=args.output_dir
            )
            
            # Summary
            logger.info("\n" + "="*60)
            logger.info("BATCH PROCESSING SUMMARY")
            logger.info("="*60)
            logger.info(f"Total images: {len(image_files)}")
            logger.info(f"Successful: {sum(1 for r in results if 'error' not in r)}")
            logger.info(f"Failed: {sum(1 for r in results if 'error' in r)}")
            logger.info(f"Results saved to: {args.output_dir}")
            logger.info("="*60)
            
        except Exception as e:
            logger.error(f"Batch processing failed: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            sys.exit(1)
    
    logger.info("\nInference completed!")


if __name__ == "__main__":
    main()