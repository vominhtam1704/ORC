"""
Training module initialization
"""

from .data_generator import (
    SyntheticTextGenerator, 
    TextRenderer, 
    OCRDataset, 
    create_data_loader,
    collate_fn
)
from .trainer import OCRTrainer

__all__ = [
    'SyntheticTextGenerator',
    'TextRenderer', 
    'OCRDataset',
    'create_data_loader',
    'collate_fn',
    'OCRTrainer'
]