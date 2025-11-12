"""
Training Script cho CRNN OCR Model

================================================================================
QUY TRÌNH HUẤN LUYỆN (TRAINING PIPELINE)
================================================================================

Script này triển khai quy trình huấn luyện end-to-end cho CRNN model:

1. MODEL INITIALIZATION
   - Khởi tạo CRNN model với các tham số:
     * CNN: VGG-like feature extractor (5 conv blocks)
     * LSTM: 2-layer Bidirectional LSTM (256 hidden units)
     * Classifier: Linear layer project to character classes

2. DATA GENERATION
   - Synthetic data generation với PIL/OpenCV
   - Augmentation: rotation, scaling, noise, blur
   - Random fonts, sizes, colors
   - Batch size: 32-64 samples

3. TRAINING LOOP
   - Forward pass qua CRNN model
   - CTC Loss computation
   - Backpropagation với gradient clipping
   - Adam optimizer với learning rate scheduling

4. OPTIMIZATION ALGORITHMS
   ┌─────────────────────────────────────────────────────────────────────┐
   │ ADAM OPTIMIZER (2014)                                               │
   │ Tác giả: Diederik P. Kingma, Jimmy Ba                             │
   │ Paper: "Adam: A Method for Stochastic Optimization"               │
   │                                                                     │
   │ Đặc điểm:                                                          │
   │ - Adaptive learning rate cho từng parameter                       │
   │ - Kết hợp ưu điểm của AdaGrad và RMSProp                         │
   │ - Momentum-based: Sử dụng moving averages của gradients          │
   │ - Bias correction cho estimates ban đầu                          │
   │                                                                     │
   │ Hyperparameters:                                                   │
   │ - Learning rate (α): 0.001 (default)                             │
   │ - Beta1 (β₁): 0.9 - Momentum term                                │
   │ - Beta2 (β₂): 0.999 - RMSProp term                               │
   │ - Epsilon (ε): 1e-8 - Numerical stability                        │
   │                                                                     │
   │ Ưu điểm:                                                           │
   │ - Robust với nhiều loại neural networks                          │
   │ - Ít sensitive với choice of learning rate                       │
   │ - Hiệu quả với sparse gradients                                  │
   │ - Thích hợp cho high-dimensional parameter spaces                │
   └─────────────────────────────────────────────────────────────────────┘

   ┌─────────────────────────────────────────────────────────────────────┐
   │ LEARNING RATE SCHEDULING                                            │
   │ Strategy: ReduceLROnPlateau                                        │
   │                                                                     │
   │ Cơ chế:                                                            │
   │ - Monitor validation loss                                          │
   │ - Giảm LR khi loss không cải thiện sau N epochs (patience=5)     │
   │ - Reduction factor: 0.5 (giảm một nửa)                           │
   │ - Giúp model converge tốt hơn khi gần optimum                    │
   └─────────────────────────────────────────────────────────────────────┘

   ┌─────────────────────────────────────────────────────────────────────┐
   │ GRADIENT CLIPPING                                                   │
   │ Method: Clip by norm                                               │
   │                                                                     │
   │ Mục đích:                                                          │
   │ - Prevent exploding gradients trong RNN/LSTM                      │
   │ - Giới hạn gradient norm ở threshold (default: 5.0)              │
   │ - Stabilize training process                                      │
   │                                                                     │
   │ Công thức:                                                         │
   │ if ||g|| > threshold:                                             │
   │     g = g * (threshold / ||g||)                                   │
   └─────────────────────────────────────────────────────────────────────┘

5. VALIDATION & CHECKPOINTING
   - Validation metrics: Loss và Character Error Rate (CER)
   - Model checkpointing: Lưu best model dựa trên validation loss
   - Early stopping: Dừng khi không cải thiện sau N epochs

6. LOGGING & MONITORING
   - TensorBoard logging cho loss curves
   - Training history JSON file
   - Progress bars với tqdm
   - Sample predictions visualization

================================================================================
METRICS & EVALUATION
================================================================================

1. Character Error Rate (CER):
   CER = (Substitutions + Insertions + Deletions) / Total Characters
   - Levenshtein distance giữa predicted và ground truth
   - Lower is better (0 = perfect)

2. Training Loss:
   - CTC Loss value (negative log-likelihood)
   - Monitor để detect overfitting

3. Validation Loss:
   - Used for learning rate scheduling
   - Model selection criterion

================================================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import time
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Optional
import logging
from tqdm import tqdm

from ..model.crnn import create_crnn_model, CTCLoss
from ..model.alphabet import Alphabet, get_default_alphabet
from .data_generator import create_data_loader, OCRDataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OCRTrainer:
    """
    Trainer class cho CRNN OCR model
    
    Quản lý toàn bộ training process:
    - Model initialization
    - Training loop
    - Validation
    - Checkpointing
    - Metrics logging
    """
    
    def __init__(self,
                 alphabet: Alphabet,
                 model_dir: str = "models",
                 log_dir: str = "logs",
                 config: Optional[Dict] = None):
        """
        Args:
            alphabet: Alphabet instance
            model_dir: Thư mục lưu models
            log_dir: Thư mục lưu logs
            config: Training configuration dict
        """
        self.alphabet = alphabet
        self.model_dir = Path(model_dir)
        self.log_dir = Path(log_dir)
        
        # Create directories
        self.model_dir.mkdir(exist_ok=True, parents=True)
        self.log_dir.mkdir(exist_ok=True, parents=True)
        
        # Default config
        default_config = {
            'input_channels': 1,
            'hidden_size': 256,
            'num_lstm_layers': 2,
            'learning_rate': 0.001,
            'batch_size': 32,
            'num_epochs': 100,
            'num_train_samples': 50000,  # Samples per epoch
            'num_val_samples': 5000,
            'num_workers': 4,
            'save_interval': 5,  # Save checkpoint mỗi N epochs
            'target_height': 32,
            'max_width': 256,
            'gradient_clip': 5.0,
            'early_stopping_patience': 10
        }
        
        # Merge với custom config
        if config:
            default_config.update(config)
        
        self.config = default_config
        
        # Setup device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize model
        self.model = self._create_model()
        
        # Initialize loss
        self.criterion = CTCLoss(blank_idx=alphabet.blank_idx)
        
        # Initialize optimizer
        self.optimizer = self._create_optimizer()
        
        # Initialize scheduler
        self.scheduler = self._create_scheduler()
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.epochs_without_improvement = 0
        
        # Metrics history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': []
        }
        
    def _create_model(self) -> nn.Module:
        """Tạo CRNN model"""
        model = create_crnn_model(
            alphabet_size=self.alphabet.size,
            input_channels=self.config['input_channels'],
            hidden_size=self.config['hidden_size'],
            num_lstm_layers=self.config['num_lstm_layers']
        )
        
        model = model.to(self.device)
        
        num_params = sum(p.numel() for p in model.parameters())
        logger.info(f"Model created with {num_params:,} parameters")
        
        return model
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Tạo optimizer"""
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            betas=(0.9, 0.999),
            eps=1e-8
        )
        return optimizer
    
    def _create_scheduler(self):
        """Tạo learning rate scheduler"""
        # ReduceLROnPlateau: giảm LR khi validation loss không giảm
        scheduler_kwargs = {
            'mode': 'min',
            'factor': 0.5,
            'patience': 5
        }

        try:
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                verbose=True,
                **scheduler_kwargs
            )
        except TypeError:
            # Older PyTorch releases chưa hỗ trợ tham số verbose
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                **scheduler_kwargs
            )
        return scheduler
    
    def train_epoch(self, dataloader: DataLoader) -> float:
        """
        Train một epoch
        
        Args:
            dataloader: Training DataLoader
            
        Returns:
            Average training loss
        """
        self.model.train()
        
        epoch_loss = 0.0
        num_batches = len(dataloader)
        
        progress_bar = tqdm(dataloader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move data to device
            images = batch['images'].to(self.device)
            targets = batch['targets'].to(self.device)
            input_lengths = batch['input_lengths']
            target_lengths = batch['target_lengths']

            if batch_idx == 0 and self.current_epoch == 1:
                logger.debug(
                    "Batch shapes -> images: %s, targets: %s, input_lengths: %s, target_lengths: %s",
                    images.shape,
                    targets.shape,
                    input_lengths.shape,
                    target_lengths.shape
                )

            if input_lengths.numel() != images.size(0):
                logger.error(
                    "Input lengths mismatch: expected %d got %d",
                    images.size(0),
                    input_lengths.numel()
                )
                raise ValueError("input_lengths must match batch size")
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            predictions = self.model(images)  # (B, T, C)
            
            # Transpose for CTC: (T, B, C)
            predictions = predictions.transpose(0, 1).contiguous()
            
            # Calculate loss
            loss = self.criterion(predictions, targets, input_lengths, target_lengths)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 
                self.config['gradient_clip']
            )
            
            # Update weights
            self.optimizer.step()
            
            # Accumulate loss
            epoch_loss += loss.item()
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'avg_loss': f"{epoch_loss / (batch_idx + 1):.4f}"
            })
        
        return epoch_loss / num_batches
    
    def validate(self, dataloader: DataLoader) -> Tuple[float, float]:
        """
        Validate model
        
        Args:
            dataloader: Validation DataLoader
            
        Returns:
            (avg_loss, accuracy)
        """
        self.model.eval()
        
        val_loss = 0.0
        num_batches = len(dataloader)
        total_correct = 0
        total_chars = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Validation"):
                # Move data to device
                images = batch['images'].to(self.device)
                targets = batch['targets'].to(self.device)
                input_lengths = batch['input_lengths'].to(self.device)
                target_lengths = batch['target_lengths'].to(self.device)
                
                # Forward pass
                predictions = self.model(images)
                
                # Transpose for CTC
                predictions_t = predictions.transpose(0, 1).contiguous()
                
                # Calculate loss
                loss = self.criterion(predictions_t, targets, input_lengths, target_lengths)
                val_loss += loss.item()
                
                # Calculate accuracy (simple greedy decoding)
                # Get most likely character at each timestep
                pred_indices = predictions.argmax(dim=2)  # (B, T)
                
                # Decode predictions
                target_start = 0
                for i in range(len(batch['texts'])):
                    pred_seq = pred_indices[i, :input_lengths[i]].cpu().numpy()
                    target_seq = targets[target_start:target_start + target_lengths[i]].cpu().numpy()
                    target_start += target_lengths[i]
                    
                    # Decode using CTC rules
                    pred_text = self.alphabet.decode_ctc(pred_seq.tolist())
                    target_text = self.alphabet.decode(target_seq.tolist())
                    
                    # Character-level accuracy
                    correct_chars = sum(1 for a, b in zip(pred_text, target_text) if a == b)
                    total_correct += correct_chars
                    total_chars += len(target_text)
        
        avg_loss = val_loss / num_batches
        accuracy = total_correct / total_chars if total_chars > 0 else 0.0
        
        return avg_loss, accuracy
    
    def train(self, 
              train_loader: Optional[DataLoader] = None,
              val_loader: Optional[DataLoader] = None):
        """
        Main training loop
        
        Args:
            train_loader: Training DataLoader (tạo mới nếu None)
            val_loader: Validation DataLoader (tạo mới nếu None)
        """
        # Create data loaders nếu chưa có
        train_manifest = self.config.get('train_manifest')
        val_manifest = self.config.get('val_manifest')
        use_synthetic = self.config.get('use_synthetic', True)

        if not use_synthetic:
            if not train_manifest:
                raise ValueError("Configuration lỗi: use_synthetic=False nhưng không có train_manifest")
            if not val_manifest:
                raise ValueError("Configuration lỗi: use_synthetic=False nhưng không có val_manifest")

        if train_loader is None:
            logger.info("Creating training data loader...")
            train_loader = create_data_loader(
                self.alphabet,
                num_samples=self.config['num_train_samples'],
                batch_size=self.config['batch_size'],
                num_workers=self.config['num_workers'],
                manifest_path=train_manifest,
                target_height=self.config['target_height'],
                max_width=self.config['max_width'],
                use_synthetic=use_synthetic if not train_manifest else False,
                shuffle=True
            )
            logger.info("Training dataset size: %d", len(train_loader.dataset))
        
        if val_loader is None:
            logger.info("Creating validation data loader...")
            val_loader = create_data_loader(
                self.alphabet,
                num_samples=self.config['num_val_samples'],
                batch_size=self.config['batch_size'],
                num_workers=self.config['num_workers'],
                manifest_path=val_manifest,
                target_height=self.config['target_height'],
                max_width=self.config['max_width'],
                use_synthetic=use_synthetic if not val_manifest else False,
                shuffle=False
            )
            logger.info("Validation dataset size: %d", len(val_loader.dataset))
        
        logger.info("Starting training...")
        logger.info(f"Config: {json.dumps(self.config, indent=2)}")
        
        start_time = time.time()
        
        for epoch in range(self.config['num_epochs']):
            self.current_epoch = epoch + 1
            
            # Train
            train_loss = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_accuracy = self.validate(val_loader)
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['learning_rate'].append(current_lr)
            
            # Log results
            logger.info(
                f"Epoch {self.current_epoch}/{self.config['num_epochs']} - "
                f"Train Loss: {train_loss:.4f} - "
                f"Val Loss: {val_loss:.4f} - "
                f"Val Acc: {val_accuracy:.4f} - "
                f"LR: {current_lr:.6f}"
            )
            
            # Update scheduler
            self.scheduler.step(val_loss)
            
            # Check for improvement
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
                
                # Save best model
                self.save_checkpoint('best_model.pth', is_best=True)
                logger.info(f"New best model saved! Val Loss: {val_loss:.4f}")
                
            else:
                self.epochs_without_improvement += 1
            
            # Save checkpoint periodically
            if self.current_epoch % self.config['save_interval'] == 0:
                self.save_checkpoint(f'checkpoint_epoch_{self.current_epoch}.pth')
            
            # Early stopping
            if self.epochs_without_improvement >= self.config['early_stopping_patience']:
                logger.info(
                    f"Early stopping triggered after {self.config['early_stopping_patience']} "
                    f"epochs without improvement"
                )
                break
        
        # Training completed
        elapsed_time = time.time() - start_time
        logger.info(f"Training completed in {elapsed_time / 3600:.2f} hours")
        
        # Save final model
        self.save_checkpoint('final_model.pth')
        
        # Save training history
        self.save_history()
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """
        Save model checkpoint
        
        Args:
            filename: Tên file checkpoint
            is_best: Có phải best model không
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config,
            'alphabet_size': self.alphabet.size,
            'history': self.history
        }
        
        checkpoint_path = self.model_dir / filename
        torch.save(checkpoint, checkpoint_path)
        
        logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model checkpoint
        
        Args:
            checkpoint_path: Đường dẫn checkpoint
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint['history']
        
        logger.info(f"Checkpoint loaded: {checkpoint_path}")
        logger.info(f"Resuming from epoch {self.current_epoch}")
    
    def save_history(self):
        """Save training history to JSON"""
        history_path = self.log_dir / 'training_history.json'
        
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        logger.info(f"Training history saved: {history_path}")


def main():
    """Main function để chạy training"""
    
    # Create alphabet
    logger.info("Creating alphabet...")
    alphabet = get_default_alphabet()
    
    # Save alphabet
    alphabet.save_alphabet("config/alphabet.json")
    
    # Training configuration
    config = {
        'batch_size': 64,
        'num_epochs': 100,
        'learning_rate': 0.001,
        'num_train_samples': 100000,  # 100k samples per epoch
        'num_val_samples': 10000,     # 10k validation samples
        'hidden_size': 256,
        'num_lstm_layers': 2,
        'save_interval': 5,
        'early_stopping_patience': 15
    }
    
    # Create trainer
    logger.info("Initializing trainer...")
    trainer = OCRTrainer(
        alphabet=alphabet,
        model_dir="models",
        log_dir="logs",
        config=config
    )
    
    # Start training
    trainer.train()
    
    logger.info("Training script completed!")


if __name__ == "__main__":
    main()