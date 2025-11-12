"""
Script huấn luyện mô hình OCR từ đầu

================================================================================
TỔNG QUAN DỰ ÁN: INVOICE OCR SYSTEM
================================================================================

Mô hình: CRNN (Convolutional Recurrent Neural Network)
Tác giả: Baoguang Shi et al. (2015)
Mục đích: Nhận dạng text từ ảnh hóa đơn (Invoice OCR)

KIẾN TRÚC:
┌────────────────────────────────────────────────────────────────────┐
│                        CRNN ARCHITECTURE                           │
├────────────────────────────────────────────────────────────────────┤
│  Input Image (1 × 32 × W)                                         │
│       ↓                                                            │
│  CNN Feature Extraction (VGG-based, 2014)                         │
│   • Conv(64) → Pool                                               │
│   • Conv(128) → Pool                                              │
│   • Conv(256) → Pool(2×1)                                         │
│   • Conv(512) → Pool(2×1)                                         │
│   • Conv(512) → Pool(2×1)                                         │
│       ↓                                                            │
│  Feature Maps (512 × T)                                           │
│       ↓                                                            │
│  Bidirectional LSTM (1997)                                        │
│   • Layer 1: 256 hidden units                                     │
│   • Layer 2: 256 hidden units                                     │
│   • Captures temporal dependencies                                │
│       ↓                                                            │
│  Linear Classifier                                                 │
│   • Projects to character classes                                 │
│       ↓                                                            │
│  CTC Loss (2006)                                                  │
│   • Alignment-free training                                       │
│   • Handles variable-length sequences                             │
│       ↓                                                            │
│  Decoded Text Output                                              │
└────────────────────────────────────────────────────────────────────┘

TRAINING COMPONENTS:

1. OPTIMIZER: Adam (2014)
   - Adaptive learning rates
   - Initial LR: 0.001
   - Beta1: 0.9, Beta2: 0.999

2. LOSS FUNCTION: CTC Loss (2006)
   - No alignment required
   - Blank symbol handling
   - Forward-Backward algorithm

3. DATA: Synthetic + Real (SROIE Dataset)
   - Synthetic: PIL/OpenCV generated text
   - Real: SROIE invoice dataset
   - Augmentation: rotation, noise, blur

4. REGULARIZATION:
   - Dropout: 0.1
   - Gradient Clipping: norm <= 5.0
   - Early Stopping: patience=10

================================================================================

Usage:
    python train.py --config config/config.yaml --epochs 100 --batch-size 64

Workflow:
1. Load alphabet và configuration
2. Create synthetic data generators
3. Initialize CRNN model
4. Train với CTC loss và Adam optimizer
5. Save model checkpoints

Arguments:
    --config: Path to YAML config file
    --epochs: Number of training epochs
    --batch-size: Batch size for training
    --lr: Learning rate
    --model-dir: Directory to save models
    --log-dir: Directory to save logs
    --resume: Path to checkpoint to resume training
    
================================================================================
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.model import get_default_alphabet
from src.training import OCRTrainer
from src.utils import setup_logger, create_directories
from config.config import Config


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train CRNN OCR Model')
    
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to config file')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of training epochs (override config)')
    parser.add_argument('--batch-size', type=int, default=None,
                       help='Batch size (override config)')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate (override config)')
    parser.add_argument('--model-dir', type=str, default='models',
                       help='Directory to save models')
    parser.add_argument('--log-dir', type=str, default='logs',
                       help='Directory to save logs')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume training')
    
    return parser.parse_args()


def main():
    """Main training function"""
    # Parse arguments
    args = parse_args()
    
    # Setup logger
    logger = setup_logger('train', f'{args.log_dir}/train.log')
    logger.info("="*60)
    logger.info("Starting OCR Training")
    logger.info("="*60)
    
    # Create directories
    create_directories([args.model_dir, args.log_dir, 'config'])
    
    # Load config
    if Path(args.config).exists():
        logger.info(f"Loading config from: {args.config}")
        Config.load_yaml(args.config)
    else:
        logger.info("Using default config")
        Config.save_yaml(args.config)
    
    # Override config với command line args
    if args.epochs is not None:
        Config.TRAINING['num_epochs'] = args.epochs
    if args.batch_size is not None:
        Config.TRAINING['batch_size'] = args.batch_size
    if args.lr is not None:
        Config.TRAINING['learning_rate'] = args.lr
    
    # Print config
    logger.info("\nTraining Configuration:")
    for key, value in Config.TRAINING.items():
        logger.info(f"  {key}: {value}")
    
    # Create alphabet
    logger.info("\nCreating alphabet...")
    alphabet = get_default_alphabet()
    logger.info(f"Alphabet size: {alphabet.size} characters")
    
    # Save alphabet
    alphabet_path = Path('config') / 'alphabet.json'
    alphabet.save_alphabet(str(alphabet_path))
    
    # Create trainer
    logger.info("\nInitializing trainer...")
    trainer = OCRTrainer(
        alphabet=alphabet,
        model_dir=args.model_dir,
        log_dir=args.log_dir,
        config=Config.TRAINING
    )
    
    # Resume from checkpoint nếu có
    if args.resume:
        logger.info(f"\nResuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Start training
    logger.info("\n" + "="*60)
    logger.info("Starting Training Loop")
    logger.info("="*60 + "\n")
    
    try:
        trainer.train()
        logger.info("\n" + "="*60)
        logger.info("Training Completed Successfully!")
        logger.info("="*60)
        
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user")
        logger.info("Saving checkpoint...")
        trainer.save_checkpoint('interrupted_checkpoint.pth')
        
    except Exception as e:
        logger.error(f"\nTraining failed with error: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()