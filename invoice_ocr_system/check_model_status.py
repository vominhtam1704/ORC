"""Script để kiểm tra và so sánh các model checkpoints"""
import json
import torch
from pathlib import Path

def analyze_training_history():
    """Phân tích training history"""
    history_path = Path('logs/training_history.json')
    if not history_path.exists():
        print("❌ Không tìm thấy training_history.json")
        return None
    
    with open(history_path, 'r') as f:
        data = json.load(f)
    
    train_loss = data['train_loss']
    val_loss = data['val_loss']
    
    best_idx = val_loss.index(min(val_loss))
    best_epoch = best_idx + 1
    best_val_loss = min(val_loss)
    
    print("="*60)
    print("TRAINING HISTORY ANALYSIS")
    print("="*60)
    print(f"Total epochs completed: {len(train_loss)}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Final train loss: {train_loss[-1]:.6f}")
    print(f"Final validation loss: {val_loss[-1]:.6f}")
    print(f"Loss improvement: {train_loss[0]:.6f} → {train_loss[-1]:.6f}")
    print(f"Val loss change: {val_loss[0]:.6f} → {val_loss[-1]:.6f}")
    
    # Check overfitting
    if val_loss[-1] > best_val_loss * 1.2:
        print(f"\n⚠️  WARNING: Possible overfitting!")
        print(f"   Val loss tăng {(val_loss[-1]/best_val_loss - 1)*100:.1f}% từ best epoch")
    
    return {
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'total_epochs': len(train_loss)
    }

def check_model_checkpoints():
    """Kiểm tra các checkpoint models"""
    models_dir = Path('models')
    
    print("\n" + "="*60)
    print("MODEL CHECKPOINTS ANALYSIS")
    print("="*60)
    
    # Check best_model
    best_model_path = models_dir / 'best_model.pth'
    if best_model_path.exists():
        try:
            ckpt = torch.load(best_model_path, map_location='cpu')
            print(f"\n✅ best_model.pth:")
            print(f"   Epoch: {ckpt.get('epoch', 'unknown')}")
            print(f"   Best val loss: {ckpt.get('best_val_loss', 'unknown')}")
            print(f"   File size: {best_model_path.stat().st_size / 1024 / 1024:.1f} MB")
        except Exception as e:
            print(f"❌ Lỗi khi load best_model.pth: {e}")
    else:
        print("❌ Không tìm thấy best_model.pth")
    
    # Check các checkpoint epochs
    checkpoints = sorted(models_dir.glob('checkpoint_epoch_*.pth'))
    if checkpoints:
        print(f"\n📦 Found {len(checkpoints)} checkpoint files:")
        for ckpt_path in checkpoints:
            try:
                ckpt = torch.load(ckpt_path, map_location='cpu')
                epoch = ckpt.get('epoch', 'unknown')
                val_loss = ckpt.get('best_val_loss', 'unknown')
                size = ckpt_path.stat().st_size / 1024 / 1024
                val_loss_str = f"{val_loss:.6f}" if isinstance(val_loss, float) else str(val_loss)
                print(f"   {ckpt_path.name}: Epoch {epoch}, Val Loss: {val_loss_str}, Size: {size:.1f} MB")
            except Exception as e:
                print(f"   ❌ {ckpt_path.name}: Lỗi - {e}")
    
    # Check final_model
    final_model_path = models_dir / 'final_model.pth'
    if final_model_path.exists():
        try:
            ckpt = torch.load(final_model_path, map_location='cpu')
            print(f"\n✅ final_model.pth:")
            print(f"   Epoch: {ckpt.get('epoch', 'unknown')}")
            print(f"   Best val loss: {ckpt.get('best_val_loss', 'unknown')}")
            print(f"   File size: {final_model_path.stat().st_size / 1024 / 1024:.1f} MB")
        except Exception as e:
            print(f"❌ Lỗi khi load final_model.pth: {e}")

def main():
    """Main function"""
    history_info = analyze_training_history()
    check_model_checkpoints()
    
    print("\n" + "="*60)
    print("RECOMMENDATION")
    print("="*60)
    
    if history_info:
        best_epoch = history_info['best_epoch']
        print(f"✅ Nên sử dụng model từ epoch {best_epoch} (best validation loss)")
        print(f"   Nếu best_model.pth không phải epoch {best_epoch}, nên load checkpoint_epoch_{best_epoch}.pth")
    
    print("\n💡 Để test model:")
    print("   python evaluate_model.py")
    print("\n💡 Để fine-tune tiếp:")
    print("   python finetune_real_data.py")

if __name__ == "__main__":
    main()

