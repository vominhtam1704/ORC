"""
Data Generator cho CRNN Training

Module này tạo synthetic data cho training OCR model:
1. Text generation (từ corpus hoặc random)
2. Font rendering 
3. Data augmentation (noise, distortion, rotation)
4. Dataset class cho PyTorch DataLoader

Workflow:
- Generate random text từ alphabet
- Render text thành ảnh với font ngẫu nhiên
- Apply augmentation effects
- Format data cho CRNN training
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import random
import os
import json
from typing import List, Tuple, Dict, Optional, Union
import logging
from pathlib import Path
import math

from ..model.alphabet import Alphabet

logger = logging.getLogger(__name__)


class SyntheticTextGenerator:
    """
    Generator tạo text data synthetic cho training OCR
    
    Có thể generate:
    - Random text từ alphabet
    - Text từ corpus (dictionary, common words)
    - Invoice-specific terms (shop names, addresses, etc.)
    """
    
    def __init__(self, alphabet: Alphabet, corpus_file: Optional[str] = None):
        """
        Args:
            alphabet: Alphabet instance
            corpus_file: File chứa corpus text (optional)
        """
        self.alphabet = alphabet
        self.corpus = []
        
        # Load corpus nếu có
        if corpus_file and os.path.exists(corpus_file):
            self.load_corpus(corpus_file)
        
        # Common Vietnamese words cho invoice
        self.vietnamese_invoice_terms = [
            "Hóa đơn", "Biên lai", "Phiếu thu", "Đơn hàng",
            "Cửa hàng", "Siêu thị", "Công ty", "Quán", "Shop",
            "Địa chỉ", "Điện thoại", "Email", "Website",
            "Ngày", "Giờ", "Thời gian", "Mã số",
            "Tên hàng", "Số lượng", "Đơn giá", "Thành tiền",
            "Tổng tiền", "Thuế", "Chiết khấu", "Giảm giá",
            "Tiền mặt", "Chuyển khoản", "Thẻ", "Ví điện tử",
            "Sài Gòn", "Hà Nội", "Đà Nẵng", "Cần Thơ",
            "Quận", "Huyện", "Phường", "Xã", "Đường", "Số",
            "VNĐ", "USD", "EUR", "Đồng", "Nghìn", "Triệu"
        ]
        
        # Common English terms
        self.english_invoice_terms = [
            "Invoice", "Receipt", "Bill", "Order", "Purchase",
            "Store", "Shop", "Company", "Restaurant", "Cafe",
            "Address", "Phone", "Email", "Website", "URL",
            "Date", "Time", "ID", "Number", "Code",
            "Item", "Product", "Quantity", "Price", "Amount",
            "Total", "Subtotal", "Tax", "Discount", "Sale",
            "Cash", "Card", "Credit", "Debit", "Payment",
            "Street", "Avenue", "Road", "City", "State"
        ]
        
    def load_corpus(self, corpus_file: str):
        """Load text corpus từ file"""
        try:
            with open(corpus_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self.corpus.append(line)
            logger.info(f"Loaded {len(self.corpus)} lines from corpus")
        except Exception as e:
            logger.warning(f"Cannot load corpus: {e}")
    
    def generate_random_text(self, min_length: int = 1, max_length: int = 20) -> str:
        """
        Generate random text từ alphabet
        
        Args:
            min_length: Độ dài tối thiểu
            max_length: Độ dài tối đa
            
        Returns:
            Random text string
        """
        length = random.randint(min_length, max_length)
        
        # Loại bỏ blank symbol
        chars = [c for c in self.alphabet.chars if c != '<BLANK>']
        
        # Tăng tỷ lệ xuất hiện của chữ cái và số
        weights = []
        for char in chars:
            if char.isalnum():
                weights.append(3)  # Chữ cái và số có trọng số cao hơn
            elif char == ' ':
                weights.append(2)  # Space có trọng số trung bình
            else:
                weights.append(1)  # Ký tự đặc biệt có trọng số thấp
        
        selected_chars = random.choices(chars, weights=weights, k=length)
        return ''.join(selected_chars)
    
    def generate_word_from_corpus(self) -> str:
        """Generate text từ corpus"""
        if not self.corpus:
            return self.generate_random_text()
        
        return random.choice(self.corpus)
    
    def generate_invoice_term(self) -> str:
        """Generate invoice-specific terms"""
        all_terms = self.vietnamese_invoice_terms + self.english_invoice_terms
        return random.choice(all_terms)
    
    def generate_number_text(self) -> str:
        """Generate số (giá tiền, quantity, etc.)"""
        patterns = [
            lambda: str(random.randint(1, 999)),
            lambda: f"{random.randint(1, 999)},{random.randint(100, 999)}",
            lambda: f"{random.randint(1, 999)}.{random.randint(10, 99)}",
            lambda: f"{random.randint(1, 999)},{random.randint(100, 999)}.{random.randint(10, 99)}",
            lambda: f"{random.randint(1, 99)}%",
            lambda: f"${random.randint(1, 999)}.{random.randint(10, 99)}",
            lambda: f"{random.randint(1, 999)} VNĐ",
        ]
        
        pattern = random.choice(patterns)
        return pattern()
    
    def generate_text_sample(self, text_type: str = "mixed") -> str:
        """
        Generate text sample theo loại
        
        Args:
            text_type: "random", "corpus", "invoice", "number", "mixed"
            
        Returns:
            Generated text
        """
        if text_type == "random":
            return self.generate_random_text()
        elif text_type == "corpus":
            return self.generate_word_from_corpus()
        elif text_type == "invoice":
            return self.generate_invoice_term()
        elif text_type == "number":
            return self.generate_number_text()
        else:  # mixed
            type_choice = random.choices(
                ["random", "corpus", "invoice", "number"],
                weights=[2, 3, 3, 2]  # Ưu tiên corpus và invoice terms
            )[0]
            return self.generate_text_sample(type_choice)


class TextRenderer:
    """
    Render text thành ảnh với font và style khác nhau
    
    Hỗ trợ:
    - Multiple fonts
    - Various text effects
    - Background textures
    - Color variations
    """
    
    def __init__(self, fonts_dir: Optional[str] = None, target_height: int = 32):
        """
        Args:
            fonts_dir: Thư mục chứa font files
            target_height: Chiều cao target cho text images
        """
        self.target_height = target_height
        self.fonts = self.load_fonts(fonts_dir)
        
    def load_fonts(self, fonts_dir: Optional[str]) -> List[str]:
        """Load danh sách fonts"""
        fonts = []
        
        # Default system fonts
        default_fonts = [
            "arial.ttf", "times.ttf", "courier.ttf", 
            "verdana.ttf", "tahoma.ttf", "calibri.ttf"
        ]
        
        # Thêm system fonts
        if os.name == 'nt':  # Windows
            system_fonts_dir = "C:/Windows/Fonts"
            for font in default_fonts:
                font_path = os.path.join(system_fonts_dir, font)
                if os.path.exists(font_path):
                    fonts.append(font_path)
        
        # Load custom fonts
        if fonts_dir and os.path.exists(fonts_dir):
            for font_file in os.listdir(fonts_dir):
                if font_file.lower().endswith(('.ttf', '.otf')):
                    fonts.append(os.path.join(fonts_dir, font_file))
        
        if not fonts:
            # Fallback: sử dụng default font
            fonts = [None]  # PIL sẽ dùng default font
            
        logger.info(f"Loaded {len(fonts)} fonts")
        return fonts
    
    def get_random_font(self, min_size: int = 16, max_size: int = 48) -> ImageFont.ImageFont:
        """Get random font với size ngẫu nhiên"""
        font_path = random.choice(self.fonts)
        font_size = random.randint(min_size, max_size)
        
        try:
            if font_path:
                return ImageFont.truetype(font_path, font_size)
            else:
                return ImageFont.load_default()
        except:
            return ImageFont.load_default()
    
    def get_text_size(self, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
        """Tính kích thước text với font"""
        # Tạo temporary image để đo text
        temp_img = Image.new('RGB', (1, 1))
        draw = ImageDraw.Draw(temp_img)
        
        # Get text bounding box
        bbox = draw.textbbox((0, 0), text, font=font)
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        
        return width, height
    
    def render_text(self, text: str, 
                   background_color: Tuple[int, int, int] = (255, 255, 255),
                   text_color: Tuple[int, int, int] = (0, 0, 0),
                   font: Optional[ImageFont.ImageFont] = None) -> Image.Image:
        """
        Render text thành PIL Image
        
        Args:
            text: Text cần render
            background_color: Màu nền (R, G, B)
            text_color: Màu chữ (R, G, B)
            font: Font object (random nếu None)
            
        Returns:
            PIL Image
        """
        if font is None:
            font = self.get_random_font()
        
        # Tính kích thước text
        text_width, text_height = self.get_text_size(text, font)
        
        # Tạo image với padding
        padding = 4
        img_width = text_width + 2 * padding
        img_height = text_height + 2 * padding
        
        # Tạo image
        image = Image.new('RGB', (img_width, img_height), background_color)
        draw = ImageDraw.Draw(image)
        
        # Vẽ text
        draw.text((padding, padding), text, fill=text_color, font=font)
        
        return image
    
    def apply_effects(self, image: Image.Image) -> Image.Image:
        """Apply random effects lên text image"""
        effects = [
            self.add_blur,
            self.add_noise,
            self.adjust_brightness,
            self.adjust_contrast,
            self.add_shadow
        ]
        
        # Randomly apply 0-2 effects
        num_effects = random.randint(0, 2)
        selected_effects = random.sample(effects, min(num_effects, len(effects)))
        
        for effect in selected_effects:
            image = effect(image)
            
        return image
    
    def add_blur(self, image: Image.Image) -> Image.Image:
        """Add Gaussian blur"""
        blur_radius = random.uniform(0.1, 1.0)
        return image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    
    def add_noise(self, image: Image.Image) -> Image.Image:
        """Add random noise"""
        # Convert to numpy
        img_array = np.array(image)
        
        # Add Gaussian noise
        noise = np.random.normal(0, random.randint(5, 25), img_array.shape)
        noisy_img = np.clip(img_array + noise, 0, 255).astype(np.uint8)
        
        return Image.fromarray(noisy_img)
    
    def adjust_brightness(self, image: Image.Image) -> Image.Image:
        """Adjust brightness"""
        enhancer = ImageEnhance.Brightness(image)
        factor = random.uniform(0.7, 1.3)
        return enhancer.enhance(factor)
    
    def adjust_contrast(self, image: Image.Image) -> Image.Image:
        """Adjust contrast"""
        enhancer = ImageEnhance.Contrast(image)
        factor = random.uniform(0.8, 1.5)
        return enhancer.enhance(factor)
    
    def add_shadow(self, image: Image.Image) -> Image.Image:
        """Add text shadow effect"""
        # Simple shadow by copying and shifting
        shadow_img = image.copy()
        shadow_img = ImageEnhance.Brightness(shadow_img).enhance(0.5)
        
        # Create new image for combining
        width, height = image.size
        combined = Image.new('RGB', (width + 2, height + 2), (255, 255, 255))
        
        # Paste shadow first, then original
        combined.paste(shadow_img, (2, 2))
        combined.paste(image, (0, 0))
        
        return combined


class OCRDataset(Dataset):
    """
    PyTorch Dataset cho CRNN training
    
    Generates synthetic text images on-the-fly hoặc load từ pre-generated data
    """
    
    def __init__(self, 
                 alphabet: Alphabet,
                 num_samples: int = 10000,
                 text_generator: Optional[SyntheticTextGenerator] = None,
                 text_renderer: Optional[TextRenderer] = None,
                 target_height: int = 32,
                 max_width: int = 256,
                 transform=None):
        """
        Args:
            alphabet: Alphabet instance
            num_samples: Số samples trong epoch
            text_generator: Text generator (tạo mới nếu None)
            text_renderer: Text renderer (tạo mới nếu None)
            target_height: Chiều cao chuẩn
            max_width: Chiều rộng tối đa
            transform: Additional transforms
        """
        self.alphabet = alphabet
        self.num_samples = num_samples
        self.target_height = target_height
        self.max_width = max_width
        self.transform = transform
        
        # Initialize generators
        if text_generator is None:
            text_generator = SyntheticTextGenerator(alphabet)
        self.text_generator = text_generator
        
        if text_renderer is None:
            text_renderer = TextRenderer(target_height=target_height)
        self.text_renderer = text_renderer
        
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Generate một sample
        
        Returns:
            Dict chứa:
            - image: Tensor (C, H, W)
            - target: Encoded text indices
            - target_length: Length của target
            - text: Original text string
        """
        # Generate text
        text = self.text_generator.generate_text_sample()
        
        # Render image
        image = self.render_text_image(text)
        
        # Encode target
        target = torch.tensor(self.alphabet.encode(text), dtype=torch.long)
        target_length = len(target)
        
        # Convert image to tensor
        image_tensor = self.image_to_tensor(image)
        
        return {
            'image': image_tensor,
            'target': target,
            'target_length': target_length,
            'text': text
        }
    
    def render_text_image(self, text: str) -> np.ndarray:
        """Render text thành numpy image"""
        # Random colors
        bg_color = (
            random.randint(200, 255),
            random.randint(200, 255), 
            random.randint(200, 255)
        )
        text_color = (
            random.randint(0, 100),
            random.randint(0, 100),
            random.randint(0, 100)
        )
        
        # Render text
        pil_image = self.text_renderer.render_text(
            text, background_color=bg_color, text_color=text_color
        )
        
        # Apply effects
        pil_image = self.text_renderer.apply_effects(pil_image)
        
        # Convert to numpy
        image = np.array(pil_image)
        
        # Convert to grayscale
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Resize để fit target height
        image = self.resize_image(image)
        
        return image
    
    def resize_image(self, image: np.ndarray) -> np.ndarray:
        """Resize image về target size"""
        h, w = image.shape
        
        # Scale để giữ aspect ratio
        scale = self.target_height / h
        new_width = int(w * scale)
        
        # Limit max width
        if new_width > self.max_width:
            new_width = self.max_width

        resized = cv2.resize(image, (new_width, self.target_height), 
                           interpolation=cv2.INTER_LANCZOS4)
        
        return resized
    
    def image_to_tensor(self, image: np.ndarray) -> torch.Tensor:
        """Convert numpy image to PyTorch tensor"""
        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Add channel dimension
        image = np.expand_dims(image, axis=0)  # (1, H, W)
        
        # Convert to tensor
        tensor = torch.from_numpy(image)
        
        return tensor


class RealOCRDataset(Dataset):
    """Dataset đọc các text patches từ manifest JSONL (SROIE)."""

    def __init__(self,
                 alphabet: Alphabet,
                 manifest_path: Union[str, Path],
                 target_height: int = 32,
                 max_width: int = 256,
                 padding: int = 2):
        self.alphabet = alphabet
        self.target_height = target_height
        self.max_width = max_width
        self.padding = padding

        manifest_path = Path(manifest_path)
        if not manifest_path.exists():
            raise FileNotFoundError(f"Không tìm thấy manifest: {manifest_path}")

        self.samples: List[Dict] = []
        missing_images = 0
        skipped = 0

        base_dir = manifest_path.parent

        with manifest_path.open('r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                data = json.loads(line)
                label = data.get('label', '').strip()
                bbox = data.get('bbox')

                if not label or not bbox:
                    skipped += 1
                    continue

                encoded = self.alphabet.encode(label)
                if not encoded:
                    skipped += 1
                    continue

                img_path = Path(data.get('image_path', ''))
                if not img_path.is_absolute():
                    img_path = (base_dir / img_path).resolve()

                if not img_path.exists():
                    missing_images += 1
                    continue

                self.samples.append({
                    'image_path': img_path,
                    'label': label,
                    'bbox': [int(c) for c in bbox],
                    'encoded': encoded
                })

        if not self.samples:
            raise RuntimeError(f"Manifest {manifest_path} không chứa sample hợp lệ")

        logger.info(
            "Loaded %d samples from %s (missing images: %d, skipped entries: %d)",
            len(self.samples), manifest_path, missing_images, skipped
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        image_path: Path = sample['image_path']
        text: str = sample['label']
        bbox = sample['bbox']

        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Không thể đọc ảnh: {image_path}")

        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        x_min, y_min, x_max, y_max = bbox
        pad = self.padding

        x_min = max(0, x_min - pad)
        y_min = max(0, y_min - pad)
        x_max = min(image.shape[1], x_max + pad)
        y_max = min(image.shape[0], y_max + pad)

        cropped = image[y_min:y_max, x_min:x_max]
        if cropped.size == 0:
            cropped = image

        resized = self.resize_image(cropped)
        image_tensor = self.image_to_tensor(resized)

        encoded = sample['encoded']
        target = torch.tensor(encoded, dtype=torch.long)
        target_length = len(encoded)

        return {
            'image': image_tensor,
            'target': target,
            'target_length': target_length,
            'text': text
        }

    def resize_image(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        if h == 0 or w == 0:
            raise ValueError("Ảnh trống sau khi crop")

        scale = self.target_height / h
        new_width = max(1, int(round(w * scale)))

        if new_width > self.max_width:
            new_width = self.max_width

        resized = cv2.resize(image, (new_width, self.target_height), interpolation=cv2.INTER_LANCZOS4)
        return resized

    @staticmethod
    def image_to_tensor(image: np.ndarray) -> torch.Tensor:
        image = image.astype(np.float32) / 255.0
        if image.ndim == 2:
            image = np.expand_dims(image, axis=0)
        else:
            image = image.transpose(2, 0, 1)
        return torch.from_numpy(image)

        
        # Resize
        resized = cv2.resize(image, (new_width, self.target_height), 
                           interpolation=cv2.INTER_LANCZOS4)
        
        return resized
    
    def image_to_tensor(self, image: np.ndarray) -> torch.Tensor:
        """Convert numpy image to PyTorch tensor"""
        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Add channel dimension
        image = np.expand_dims(image, axis=0)  # (1, H, W)
        
        # Convert to tensor
        tensor = torch.from_numpy(image)
        
        return tensor


def collate_fn(batch: List[Dict]) -> Dict:
    """
    Custom collate function cho DataLoader
    
    Handles variable-width images and targets
    """
    images = [item['image'] for item in batch]
    targets = [item['target'] for item in batch]
    target_lengths = [item['target_length'] for item in batch]
    texts = [item['text'] for item in batch]
    
    # Pad images to same width
    max_width = max(img.size(2) for img in images)
    batch_size = len(images)
    channels = images[0].size(0)
    height = images[0].size(1)
    
    # Create padded image tensor
    padded_images = torch.zeros(batch_size, channels, height, max_width)
    
    for i, img in enumerate(images):
        padded_images[i, :, :, :img.size(2)] = img
    
    # Concatenate targets
    targets_concat = torch.cat(targets)
    
    # Input lengths (sequence length từ images)
    input_lengths = torch.tensor([img.size(2) // 4 for img in images], dtype=torch.long)  # Chia 4 vì CNN downsampling
    target_lengths = torch.tensor(target_lengths, dtype=torch.long)
    
    return {
        'images': padded_images,
        'targets': targets_concat,
        'input_lengths': input_lengths,
        'target_lengths': target_lengths,
        'texts': texts
    }


def create_data_loader(alphabet: Alphabet,
                      num_samples: int = 10000,
                      batch_size: int = 32,
                      num_workers: int = 4,
                      manifest_path: Optional[Union[str, Path]] = None,
                      target_height: int = 32,
                      max_width: int = 256,
                      use_synthetic: bool = True,
                      shuffle: bool = True,
                      **kwargs) -> DataLoader:
    """
    Tạo DataLoader cho training
    
    Args:
        alphabet: Alphabet instance
        num_samples: Số samples per epoch
        batch_size: Batch size
        num_workers: Số workers cho data loading
        **kwargs: Additional arguments cho OCRDataset
        
    Returns:
        DataLoader instance
    """
    if manifest_path:
        dataset = RealOCRDataset(
            alphabet=alphabet,
            manifest_path=manifest_path,
            target_height=target_height,
            max_width=max_width
        )
    elif use_synthetic:
        dataset = OCRDataset(
            alphabet,
            num_samples=num_samples,
            target_height=target_height,
            max_width=max_width,
            **kwargs
        )
    else:
        raise ValueError("Không có nguồn dữ liệu cho DataLoader")
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    return dataloader


if __name__ == "__main__":
    # Test data generator
    from ..model.alphabet import get_default_alphabet
    
    # Create alphabet
    alphabet = get_default_alphabet()
    
    # Test text generator
    text_gen = SyntheticTextGenerator(alphabet)
    
    print("Generated texts:")
    for i in range(5):
        text = text_gen.generate_text_sample()
        print(f"  {i+1}: '{text}'")
    
    # Test text renderer
    renderer = TextRenderer()
    
    # Test dataset
    dataset = OCRDataset(alphabet, num_samples=100)
    
    print(f"\nDataset size: {len(dataset)}")
    
    # Test sample
    sample = dataset[0]
    print(f"Sample image shape: {sample['image'].shape}")
    print(f"Sample text: '{sample['text']}'")
    print(f"Sample target: {sample['target'][:10]}...")
    print(f"Target length: {sample['target_length']}")
    
    # Test dataloader
    dataloader = create_data_loader(alphabet, num_samples=100, batch_size=4)
    
    for batch in dataloader:
        print(f"\nBatch images shape: {batch['images'].shape}")
        print(f"Batch targets shape: {batch['targets'].shape}")
        print(f"Input lengths: {batch['input_lengths']}")
        print(f"Target lengths: {batch['target_lengths']}")
        print(f"Texts: {batch['texts']}")
        break
    
    print("Data generator test completed!")