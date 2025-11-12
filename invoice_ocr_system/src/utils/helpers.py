"""
Utility Functions cho Invoice OCR System

Các helper functions chung được sử dụng trong nhiều module
"""

import os
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging


def setup_logger(name: str, log_file: Optional[str] = None, level=logging.INFO):
    """
    Setup logger với file và console handlers
    
    Args:
        name: Logger name
        log_file: Path to log file (None = console only)
        level: Logging level
        
    Returns:
        Logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Format
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(exist_ok=True, parents=True)
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def create_directories(dirs: List[str]):
    """
    Tạo multiple directories
    
    Args:
        dirs: List các đường dẫn thư mục
    """
    for dir_path in dirs:
        Path(dir_path).mkdir(exist_ok=True, parents=True)


def save_json(data: Dict, filepath: str, indent: int = 2):
    """
    Save dictionary to JSON file
    
    Args:
        data: Dictionary data
        filepath: Output file path
        indent: JSON indentation
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(exist_ok=True, parents=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def load_json(filepath: str) -> Dict:
    """
    Load JSON file
    
    Args:
        filepath: JSON file path
        
    Returns:
        Dictionary data
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def visualize_image_with_boxes(image: np.ndarray, 
                               boxes: List[Tuple[int, int, int, int]],
                               labels: Optional[List[str]] = None,
                               title: str = "Image with Bounding Boxes") -> np.ndarray:
    """
    Vẽ bounding boxes lên ảnh
    
    Args:
        image: Image array (BGR or grayscale)
        boxes: List of (x, y, w, h) bounding boxes
        labels: Optional labels for each box
        title: Plot title
        
    Returns:
        Image with boxes drawn
    """
    # Copy image
    img_vis = image.copy()
    
    # Convert to BGR nếu grayscale
    if len(img_vis.shape) == 2:
        img_vis = cv2.cvtColor(img_vis, cv2.COLOR_GRAY2BGR)
    
    # Draw boxes
    for i, (x, y, w, h) in enumerate(boxes):
        # Random color for each box
        color = (
            np.random.randint(0, 255),
            np.random.randint(0, 255),
            np.random.randint(0, 255)
        )
        
        # Draw rectangle
        cv2.rectangle(img_vis, (x, y), (x + w, y + h), color, 2)
        
        # Draw label
        if labels and i < len(labels):
            label = labels[i]
            cv2.putText(img_vis, label, (x, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    return img_vis


def display_images(images: List[np.ndarray],
                  titles: Optional[List[str]] = None,
                  cols: int = 4,
                  figsize: Tuple[int, int] = (15, 10),
                  save_path: Optional[str] = None):
    """
    Display multiple images trong grid
    
    Args:
        images: List of images
        titles: Optional titles for each image
        cols: Number of columns
        figsize: Figure size
        save_path: Path to save figure (None = display only)
    """
    n = len(images)
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    
    if rows == 1:
        axes = [axes]
    if cols == 1:
        axes = [[ax] for ax in axes]
    
    for i, img in enumerate(images):
        row = i // cols
        col = i % cols
        ax = axes[row][col]
        
        # Display image
        if len(img.shape) == 2:
            ax.imshow(img, cmap='gray')
        else:
            # BGR to RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
        
        # Set title
        if titles and i < len(titles):
            ax.set_title(titles[i])
        
        ax.axis('off')
    
    # Hide remaining subplots
    for i in range(n, rows * cols):
        row = i // cols
        col = i % cols
        axes[row][col].axis('off')
    
    plt.tight_layout()
    
    # Save or show
    if save_path:
        Path(save_path).parent.mkdir(exist_ok=True, parents=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def calculate_image_stats(images: List[np.ndarray]) -> Dict:
    """
    Tính statistics của list images
    
    Args:
        images: List of images
        
    Returns:
        Dictionary chứa stats
    """
    heights = [img.shape[0] for img in images]
    widths = [img.shape[1] for img in images]
    
    stats = {
        'count': len(images),
        'height': {
            'min': min(heights),
            'max': max(heights),
            'mean': np.mean(heights),
            'std': np.std(heights)
        },
        'width': {
            'min': min(widths),
            'max': max(widths),
            'mean': np.mean(widths),
            'std': np.std(widths)
        },
        'aspect_ratio': {
            'min': min(w/h for w, h in zip(widths, heights)),
            'max': max(w/h for w, h in zip(widths, heights)),
            'mean': np.mean([w/h for w, h in zip(widths, heights)])
        }
    }
    
    return stats


def normalize_text(text: str) -> str:
    """
    Normalize text (lowercase, remove extra spaces, etc.)
    
    Args:
        text: Input text
        
    Returns:
        Normalized text
    """
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Strip
    text = text.strip()
    
    return text


def format_price(price: float, currency: str = 'VND') -> str:
    """
    Format giá tiền
    
    Args:
        price: Price value
        currency: Currency code
        
    Returns:
        Formatted price string
    """
    if currency == 'VND':
        # Vietnamese format: 1.234.567 VND
        return f"{price:,.0f}".replace(',', '.') + " VND"
    elif currency == 'USD':
        # USD format: $1,234.56
        return f"${price:,.2f}"
    else:
        return f"{price:,.2f} {currency}"


def levenshtein_distance(s1: str, s2: str) -> int:
    """
    Tính Levenshtein distance giữa 2 strings
    (Số operations tối thiểu để chuyển s1 thành s2)
    
    Args:
        s1: First string
        s2: Second string
        
    Returns:
        Edit distance
    """
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        
        for j, c2 in enumerate(s2):
            # Cost of insertions, deletions, or substitutions
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            
            current_row.append(min(insertions, deletions, substitutions))
        
        previous_row = current_row
    
    return previous_row[-1]


def calculate_accuracy(pred_text: str, true_text: str) -> Tuple[float, float]:
    """
    Tính accuracy metrics cho OCR
    
    Args:
        pred_text: Predicted text
        true_text: Ground truth text
        
    Returns:
        (character_accuracy, word_accuracy)
    """
    # Character-level accuracy
    if len(true_text) == 0:
        char_acc = 1.0 if len(pred_text) == 0 else 0.0
    else:
        # Normalize
        pred_text = normalize_text(pred_text)
        true_text = normalize_text(true_text)
        
        # Calculate edit distance
        distance = levenshtein_distance(pred_text, true_text)
        char_acc = 1.0 - (distance / max(len(pred_text), len(true_text)))
    
    # Word-level accuracy
    pred_words = pred_text.split()
    true_words = true_text.split()
    
    if len(true_words) == 0:
        word_acc = 1.0 if len(pred_words) == 0 else 0.0
    else:
        correct_words = sum(1 for p, t in zip(pred_words, true_words) if p == t)
        word_acc = correct_words / len(true_words)
    
    return char_acc, word_acc


def print_progress_bar(iteration: int, 
                      total: int, 
                      prefix: str = '', 
                      suffix: str = '',
                      length: int = 50,
                      fill: str = '█'):
    """
    Print progress bar
    
    Args:
        iteration: Current iteration
        total: Total iterations
        prefix: Prefix string
        suffix: Suffix string
        length: Bar length
        fill: Fill character
    """
    percent = 100 * (iteration / float(total))
    filled_length = int(length * iteration // total)
    bar = fill * filled_length + '-' * (length - filled_length)
    
    print(f'\r{prefix} |{bar}| {percent:.1f}% {suffix}', end='')
    
    if iteration == total:
        print()


def get_file_size(filepath: str) -> str:
    """
    Get human-readable file size
    
    Args:
        filepath: Path to file
        
    Returns:
        Size string (e.g., "1.5 MB")
    """
    size_bytes = os.path.getsize(filepath)
    
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    
    return f"{size_bytes:.1f} TB"


if __name__ == "__main__":
    # Test utilities
    
    print("Testing utility functions...")
    
    # Test logger
    logger = setup_logger("test_logger", "logs/test.log")
    logger.info("Test log message")
    
    # Test directories
    create_directories(['test_dir/sub1', 'test_dir/sub2'])
    print("Directories created")
    
    # Test JSON
    test_data = {'key': 'value', 'number': 123}
    save_json(test_data, 'test_dir/test.json')
    loaded_data = load_json('test_dir/test.json')
    print(f"JSON saved and loaded: {loaded_data}")
    
    # Test price format
    print(f"Price: {format_price(1234567, 'VND')}")
    print(f"Price: {format_price(1234.56, 'USD')}")
    
    # Test accuracy
    char_acc, word_acc = calculate_accuracy("hello world", "helo world")
    print(f"Accuracy - Char: {char_acc:.2%}, Word: {word_acc:.2%}")
    
    print("\nUtility functions test completed!")