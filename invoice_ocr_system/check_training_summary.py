"""Script để kiểm tra training summary"""
import json
from pathlib import Path

history_path = Path('logs/training_history.json')
if history_path.exists():
    with open(history_path, 'r') as f:
        data = json.load(f)
    
    best_idx = data['val_loss'].index(min(data['val_loss']))
    
    print("="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    print(f"Total epochs completed: {len(data['train_loss'])}")
    print(f"Best epoch: {best_idx + 1}")
    print(f"Best validation loss: {min(data['val_loss']):.6f}")
    print(f"Final train loss: {data['train_loss'][-1]:.6f}")
    print(f"Final validation loss: {data['val_loss'][-1]:.6f}")
    print(f"Estimated accuracy: {(1-min(data['val_loss']))*100:.2f}%")
    print(f"Loss improvement: {data['train_loss'][0]:.6f} → {data['train_loss'][-1]:.6f}")
    print("="*60)
else:
    print("Training history not found!")

