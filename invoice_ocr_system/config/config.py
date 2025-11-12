"""
Configuration File cho Invoice OCR System

Chứa tất cả hyperparameters và settings
"""

import yaml
from pathlib import Path
from typing import Dict, Any


class Config:
    """Configuration class"""
    
    # Model Configuration
    MODEL = {
        'input_channels': 1,
        'hidden_size': 256,
        'num_lstm_layers': 2,
        'target_height': 32,
        'max_width': 256
    }
    
    # Training Configuration
    TRAINING = {
        'batch_size': 64,
        'num_epochs': 100,
        'learning_rate': 0.001,
        'num_train_samples': 100000,  # Samples per epoch
        'num_val_samples': 10000,
        'num_workers': 4,
        'save_interval': 5,
        'early_stopping_patience': 15,
        'gradient_clip': 5.0,
        'use_synthetic': True,
        'train_manifest': None,
        'val_manifest': None
    }
    
    # Preprocessing Configuration
    PREPROCESSING = {
        'target_height': 32,
        'target_width': None,  # Auto-scale
        'gaussian_kernel': 3,
        'threshold_method': 'adaptive'  # 'adaptive', 'otsu', 'simple'
    }
    
    # Data Generation Configuration
    DATA_GEN = {
        'max_text_length': 25,
        'augmentation': True,
        'noise_prob': 0.3,
        'blur_prob': 0.2,
        'rotation_prob': 0.1
    }
    
    # Paths
    PATHS = {
        'data_dir': 'data',
        'raw_data': 'data/raw',
        'processed_data': 'data/processed',
        'models_dir': 'models',
        'logs_dir': 'logs',
        'output_dir': 'output',
        'config_dir': 'config'
    }
    
    # Alphabet Configuration
    ALPHABET = {
        'use_vietnamese': True,
        'custom_chars': ''
    }
    
    @classmethod
    def to_dict(cls) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            'model': cls.MODEL,
            'training': cls.TRAINING,
            'preprocessing': cls.PREPROCESSING,
            'data_gen': cls.DATA_GEN,
            'paths': cls.PATHS,
            'alphabet': cls.ALPHABET
        }
    
    @classmethod
    def save_yaml(cls, filepath: str):
        """Save config to YAML file"""
        config_dict = cls.to_dict()
        
        filepath = Path(filepath)
        filepath.parent.mkdir(exist_ok=True, parents=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
        
        print(f"Config saved to: {filepath}")
    
    @classmethod
    def load_yaml(cls, filepath: str):
        """Load config from YAML file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        
        # Update class attributes
        if 'model' in config_dict:
            cls.MODEL.update(config_dict['model'])
        if 'training' in config_dict:
            cls.TRAINING.update(config_dict['training'])
        if 'preprocessing' in config_dict:
            cls.PREPROCESSING.update(config_dict['preprocessing'])
        if 'data_gen' in config_dict:
            cls.DATA_GEN.update(config_dict['data_gen'])
        if 'paths' in config_dict:
            cls.PATHS.update(config_dict['paths'])
        if 'alphabet' in config_dict:
            cls.ALPHABET.update(config_dict['alphabet'])
        
        print(f"Config loaded from: {filepath}")


# Create default config file
if __name__ == "__main__":
    Config.save_yaml("config/config.yaml")