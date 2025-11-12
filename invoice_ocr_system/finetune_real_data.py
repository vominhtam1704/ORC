"""Script để fine-tune model với real invoice data từ manifest"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.model import get_default_alphabet
from src.training import OCRTrainer
from src.utils import setup_logger, create_directories
from config.config import Config

logger = setup_logger('finetune', 'logs/finetune.log')

def main():
    """Fine-tune model với real data"""
    
    logger.info("="*60)
    logger.info("Fine-tuning Model with Real Invoice Data")
    logger.info("="*60)
    
    # Load config
    config_path = Path('config/config.yaml')
    if config_path.exists():
        Config.load_yaml(str(config_path))
        logger.info(f"Loaded config from: {config_path}")
    
    # Override config cho fine-tuning với ảnh thật (không có annotations)
    Config.TRAINING['use_synthetic'] = False  # Dùng real data
    Config.TRAINING['batch_size'] = 8  # Giảm batch size
    Config.TRAINING['learning_rate'] = 0.00003  # Learning rate nhỏ hơn (giảm từ 0.00005)
    Config.TRAINING['num_epochs'] = 30  # Tăng epochs để học tốt hơn
    Config.TRAINING['num_train_samples'] = 15000  # Tăng samples để học nhiều hơn
    Config.TRAINING['num_val_samples'] = 1500
    Config.TRAINING['save_interval'] = 5
    Config.TRAINING['early_stopping_patience'] = 15  # Tăng patience
    
    logger.info("\nFine-tuning Configuration:")
    logger.info(f"  Use synthetic: {Config.TRAINING['use_synthetic']}")
    logger.info(f"  Batch size: {Config.TRAINING['batch_size']}")
    logger.info(f"  Learning rate: {Config.TRAINING['learning_rate']}")
    logger.info(f"  Epochs: {Config.TRAINING['num_epochs']}")
    logger.info(f"  Train samples per epoch: {Config.TRAINING['num_train_samples']}")
    
    # Create alphabet
    logger.info("\nLoading alphabet...")
    alphabet = get_default_alphabet()
    logger.info(f"Alphabet size: {alphabet.size} characters")
    
    # Create trainer
    logger.info("\nInitializing trainer...")
    trainer = OCRTrainer(
        alphabet=alphabet,
        model_dir='models',
        log_dir='logs',
        config=Config.TRAINING
    )
    
    # Load best model để tiếp tục train
    best_model_path = Path('models/best_model.pth')
    if best_model_path.exists():
        logger.info(f"\nLoading best model: {best_model_path}")
        trainer.load_checkpoint(str(best_model_path))
    else:
        logger.error(f"Best model not found: {best_model_path}")
        return
    
    # Start fine-tuning
    logger.info("\n" + "="*60)
    logger.info("Starting Fine-tuning")
    logger.info("="*60 + "\n")
    
    try:
        trainer.train()
        logger.info("\n" + "="*60)
        logger.info("Fine-tuning Completed Successfully!")
        logger.info("="*60)
        
    except KeyboardInterrupt:
        logger.info("\nFine-tuning interrupted by user")
        trainer.save_checkpoint('finetuned_checkpoint.pth')
        
    except Exception as e:
        logger.error(f"\nFine-tuning failed: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    main()

