"""
Image Preprocessing Module cho Invoice OCR System

Module này chứa các function tiền xử lý ảnh hóa đơn:
- Đọc ảnh từ file (JPEG, PNG, PDF)
- Chuyển đổi grayscale
- Resize và normalize
- Lọc nhiễu (Gaussian blur)
- Thresholding (adaptive và Otsu)
- Phát hiện vùng chứa văn bản (text region detection)

Thuật toán sử dụng:
- OpenCV cho xử lý ảnh cơ bản
- Morphological operations cho làm sạch ảnh
- Contour detection cho tìm text regions
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ExifTags
import pdf2image
from typing import List, Tuple, Union, Optional
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """
    Class chính cho tiền xử lý ảnh hóa đơn
    
    Workflow:
    1. Load image (support JPEG, PNG, PDF)
    2. Convert to grayscale
    3. Noise reduction (Gaussian blur)
    4. Resize to standard size
    5. Thresholding (binary conversion)
    6. Text region detection
    7. Crop text regions
    """
    
    def __init__(self, target_height: int = 32, target_width: int = None):
        """
        Khởi tạo preprocessor
        
        Args:
            target_height: Chiều cao chuẩn cho text images (32px phù hợp cho CRNN)
            target_width: Chiều rộng tối đa (None = auto scale theo tỷ lệ)
        """
        self.target_height = target_height
        self.target_width = target_width
        
    def load_image(self, image_path: Union[str, Path]) -> np.ndarray:
        """
        Đọc ảnh từ file, hỗ trợ JPEG, PNG, PDF
        
        Args:
            image_path: Đường dẫn đến file ảnh
            
        Returns:
            numpy array của ảnh (BGR format)
        """
        image_path = Path(image_path)
        
        if not image_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {image_path}")
            
        file_extension = image_path.suffix.lower()
        
        try:
            if file_extension == '.pdf':
                # Chuyển PDF thành ảnh (lấy trang đầu tiên)
                pages = pdf2image.convert_from_path(image_path)
                if not pages:
                    raise ValueError("PDF không có trang nào")
                
                # Chuyển PIL Image thành numpy array
                pil_image = pages[0]
                image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                
            elif file_extension in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
                # Đọc ảnh thông thường (ưu tiên giữ EXIF orientation)
                try:
                    pil = Image.open(str(image_path))
                    # Sửa xoay theo EXIF nếu có
                    try:
                        exif = pil._getexif() if hasattr(pil, '_getexif') else None
                        if exif is not None:
                            for k, v in ExifTags.TAGS.items():
                                if v == 'Orientation' and k in exif:
                                    orientation = exif[k]
                                    if orientation == 3:
                                        pil = pil.rotate(180, expand=True)
                                    elif orientation == 6:
                                        pil = pil.rotate(270, expand=True)
                                    elif orientation == 8:
                                        pil = pil.rotate(90, expand=True)
                                    break
                    except Exception:
                        pass
                    image = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
                except Exception:
                    image = cv2.imread(str(image_path))
                    if image is None:
                        raise ValueError(f"Không thể đọc ảnh: {image_path}")
                    
            else:
                raise ValueError(f"Định dạng file không được hỗ trợ: {file_extension}")
                
            logger.info(f"Đã load ảnh: {image_path}, size: {image.shape}")
            
            # Resize nếu quá lớn để tránh memory issues
            max_dimension = 3000
            h, w = image.shape[:2]
            if max(h, w) > max_dimension:
                scale = max_dimension / max(h, w)
                new_w = int(w * scale)
                new_h = int(h * scale)
                image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
                logger.info(f"Resized image from ({h}, {w}) to ({new_h}, {new_w}) to avoid memory issues")
            
            return image
            
        except Exception as e:
            logger.error(f"Lỗi khi load ảnh {image_path}: {str(e)}")
            raise
    
    def convert_to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Chuyển ảnh sang grayscale
        
        Args:
            image: Ảnh BGR input
            
        Returns:
            Ảnh grayscale
        """
        if len(image.shape) == 3:
            # Chuyển từ BGR sang Grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            # Đã là grayscale
            gray = image.copy()
            
        logger.debug(f"Converted to grayscale, shape: {gray.shape}")
        return gray

    def deskew_image(self, gray: np.ndarray) -> np.ndarray:
        """Ước lượng góc nghiêng và xoay lại ảnh cho thẳng.
        Áp dụng khi ảnh có chữ nghiêng nhẹ (|-20°, 20°)."""
        try:
            # Binarize nhẹ để tìm biên
            _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            binary = _[1]
            # Tìm edges và minAreaRect
            edges = cv2.Canny(binary, 50, 150)
            lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
            angle_deg = 0.0
            if lines is not None and len(lines) > 0:
                angles = []
                for rho, theta in lines[:,0,:]:
                    deg = (theta * 180.0 / np.pi) - 90.0
                    if -45 <= deg <= 45:
                        angles.append(deg)
                if angles:
                    angle_deg = float(np.median(angles))
            # Nếu không có HoughLines, fallback bằng minAreaRect
            if abs(angle_deg) < 0.1:
                coords = np.column_stack(np.where(binary > 0))
                if len(coords) > 0:
                    rect = cv2.minAreaRect(coords)
                    angle_deg = rect[-1]
                    if angle_deg < -45:
                        angle_deg = 90 + angle_deg
            # Xoay nếu cần
            if abs(angle_deg) >= 0.5 and abs(angle_deg) <= 20:
                (h, w) = gray.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
                rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                return rotated
        except Exception:
            pass
        return gray
    
    def reduce_noise(self, image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        """
        Giảm nhiễu bằng Gaussian blur
        
        Args:
            image: Ảnh grayscale input
            kernel_size: Kích thước kernel cho blur (phải là số lẻ)
            
        Returns:
            Ảnh đã giảm nhiễu
        """
        # Đảm bảo kernel_size là số lẻ
        if kernel_size % 2 == 0:
            kernel_size += 1
            
        # Áp dụng Gaussian blur để giảm nhiễu
        blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        
        logger.debug(f"Applied Gaussian blur with kernel size: {kernel_size}")
        return blurred

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Tăng tương phản bằng CLAHE cho ảnh chữ mờ/nhạt."""
        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(image)
            return enhanced
        except Exception:
            return image
    
    def apply_thresholding(self, image: np.ndarray, method: str = 'adaptive') -> np.ndarray:
        """
        Áp dụng thresholding để chuyển thành ảnh binary
        
        Args:
            image: Ảnh grayscale input
            method: Phương pháp threshold ('adaptive', 'otsu', 'simple')
            
        Returns:
            Ảnh binary (0-255)
        """
        if method == 'adaptive':
            # Adaptive threshold - tốt cho ảnh có độ sáng không đều
            thresh = cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 11, 2
            )
            
        elif method == 'otsu':
            # Otsu's method - tự động tìm threshold tối ưu
            _, thresh = cv2.threshold(
                image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            
        elif method == 'simple':
            # Simple threshold với ngưỡng cố định
            _, thresh = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
            
        else:
            raise ValueError(f"Phương pháp threshold không hỗ trợ: {method}")
            
        logger.debug(f"Applied {method} thresholding")
        return thresh
    
    def find_text_regions(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Tìm các vùng chứa văn bản trong ảnh
        
        Thuật toán cải thiện:
        1. Thử nhiều phương pháp morphological operations
        2. Sử dụng horizontal projection để tìm text lines
        3. Find contours với parameters linh hoạt hơn
        4. Merge nearby regions
        5. Thử nhiều scale để tìm text regions
        
        Args:
            image: Ảnh binary input
            
        Returns:
            List các bounding box (x, y, w, h) của text regions
        """
        h, w = image.shape[:2]
        
        # Phương pháp 1: Morphological operations với nhiều kernel sizes
        kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        
        # Tinh chỉnh kích thước kernel theo độ rộng ảnh
        kh = max(15, int(w * 0.015))  # 1.5% chiều rộng (tăng từ 1%)
        kernel_horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (kh, 1))
        
        # Thử nhiều cách
        # Cách 1: Horizontal dilation (ưu tiên text lines) - tăng iterations
        dilated_h = cv2.dilate(image, kernel_horizontal, iterations=2)
        closed_h = cv2.morphologyEx(dilated_h, cv2.MORPH_CLOSE, kernel_small)
        
        # Cách 2: Standard approach - tăng iterations
        closed = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel_small)
        dilated = cv2.dilate(closed, kernel_small, iterations=3)  # Tăng từ 2 lên 3
        
        # Cách 3: Thử với kernel lớn hơn cho ảnh lớn
        if w > 1000:
            kernel_medium = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            dilated_m = cv2.dilate(closed, kernel_medium, iterations=2)
            combined = cv2.bitwise_or(cv2.bitwise_or(dilated_h, dilated), dilated_m)
        else:
            # Kết hợp cả 2
            combined = cv2.bitwise_or(dilated_h, dilated)
        
        # Tìm contours
        contours, _ = cv2.findContours(
            combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        text_regions = []
        
        for contour in contours:
            # Lấy bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter theo size - giảm threshold để capture nhiều hơn
            min_width = max(3, image.shape[1] * 0.003)  # Giảm từ 0.5% xuống 0.3% width
            min_height = max(3, image.shape[0] * 0.005)  # Giảm từ 1% xuống 0.5% height
            
            if w < min_width or h < min_height:
                continue
            if (w > image.shape[1] * 0.95 and h > image.shape[0] * 0.95):
                continue
                
            # Filter theo aspect ratio - mở rộng range hơn nữa
            aspect_ratio = w / h if h > 0 else 0
            if aspect_ratio < 0.01 or aspect_ratio > 100:  # Mở rộng từ 50 lên 100
                continue
                
            # Kiểm tra diện tích tối thiểu - giảm threshold
            area = w * h
            min_area = image.shape[0] * image.shape[1] * 0.00005  # Giảm từ 0.01% xuống 0.005%
            if area < min_area:
                continue
                
            text_regions.append((x, y, w, h))
        
        # Merge nearby regions (theo chiều ngang)
        text_regions = self._merge_nearby_regions(text_regions, image.shape)
        
        # Sắp xếp regions từ trên xuống dưới, trái sang phải
        text_regions.sort(key=lambda region: (region[1] // 10, region[0]))  # Group theo y (10px tolerance)
        
        logger.info(f"Found {len(text_regions)} text regions")
        return text_regions
    
    def _merge_nearby_regions(self, regions: List[Tuple[int, int, int, int]], 
                             image_shape: Tuple[int, int]) -> List[Tuple[int, int, int, int]]:
        """Merge các regions gần nhau theo chiều ngang"""
        if not regions:
            return []
        
        # Sắp xếp theo y trước
        regions = sorted(regions, key=lambda r: (r[1], r[0]))
        
        merged = []
        current = list(regions[0])
        
        for x, y, w, h in regions[1:]:
            # Kiểm tra xem có gần nhau không (cùng dòng)
            y_tolerance = max(current[3], h) * 0.5  # 50% của chiều cao lớn hơn
            
            if abs(y - current[1]) < y_tolerance:
                # Merge: mở rộng bounding box
                new_x = min(current[0], x)
                new_y = min(current[1], y)
                new_w = max(current[0] + current[2], x + w) - new_x
                new_h = max(current[1] + current[3], y + h) - new_y
                current = [new_x, new_y, new_w, new_h]
            else:
                # Khác dòng, lưu current và bắt đầu mới
                merged.append(tuple(current))
                current = [x, y, w, h]
        
        merged.append(tuple(current))
        return merged
    
    def _create_grid_regions(self, image: np.ndarray, grid_rows: int = 10, grid_cols: int = 8) -> List[Tuple[int, int, int, int]]:
        """Tạo text regions bằng cách chia ảnh thành grid (fallback method)"""
        h, w = image.shape[:2]
        cell_h = h // grid_rows
        cell_w = w // grid_cols
        
        regions = []
        # Tăng overlap để capture text tốt hơn
        overlap_ratio = 0.2  # 20% overlap
        
        for i in range(grid_rows):
            for j in range(grid_cols):
                x = int(j * cell_w * (1 - overlap_ratio))
                y = int(i * cell_h * (1 - overlap_ratio))
                
                # Đảm bảo không vượt quá biên
                w_reg = min(int(cell_w * (1 + overlap_ratio)), w - x)
                h_reg = min(int(cell_h * (1 + overlap_ratio)), h - y)
                
                # Chỉ thêm regions đủ lớn và có tỷ lệ hợp lý
                min_size = max(30, min(w, h) * 0.05)  # Ít nhất 5% của chiều nhỏ hơn
                if w_reg >= min_size and h_reg >= min_size:
                    aspect = w_reg / h_reg if h_reg > 0 else 0
                    if 0.3 <= aspect <= 10:  # Filter theo aspect ratio
                        regions.append((x, y, w_reg, h_reg))
        
        logger.info(f"Created {len(regions)} grid-based regions")
        return regions
    
    def crop_text_regions(self, image: np.ndarray, 
                         regions: List[Tuple[int, int, int, int]]) -> List[np.ndarray]:
        """
        Cắt các vùng text từ ảnh gốc
        
        Args:
            image: Ảnh gốc
            regions: List các bounding box (x, y, w, h)
            
        Returns:
            List các ảnh text đã cắt
        """
        cropped_images = []
        
        for i, (x, y, w, h) in enumerate(regions):
            # Thêm padding nhỏ quanh text region
            padding = 2
            x_start = max(0, x - padding)
            y_start = max(0, y - padding)
            x_end = min(image.shape[1], x + w + padding)
            y_end = min(image.shape[0], y + h + padding)
            
            # Cắt region
            cropped = image[y_start:y_end, x_start:x_end]
            
            if cropped.size > 0:
                cropped_images.append(cropped)
                logger.debug(f"Cropped region {i}: shape {cropped.shape}")
        
        return cropped_images
    
    def resize_for_ocr(self, image: np.ndarray) -> np.ndarray:
        """
        Resize ảnh text về kích thước chuẩn cho OCR model
        
        CRNN model thường yêu cầu:
        - Chiều cao cố định (32px)
        - Chiều rộng variable (tùy theo độ dài text)
        
        Args:
            image: Ảnh text input
            
        Returns:
            Ảnh đã resize
        """
        h, w = image.shape[:2]
        
        # Tính tỷ lệ scale để giữ aspect ratio
        scale = self.target_height / h
        new_width = max(1, int(w * scale))
        
        # Giới hạn chiều rộng tối đa nếu được set
        if self.target_width and new_width > self.target_width:
            new_width = self.target_width
            
        # Resize image
        resized = cv2.resize(image, (new_width, self.target_height), 
                           interpolation=cv2.INTER_LANCZOS4)
        
        logger.debug(f"Resized from {(w, h)} to {(new_width, self.target_height)}")
        return resized
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize pixel values về [0, 1] cho neural network
        
        Args:
            image: Ảnh input (0-255)
            
        Returns:
            Ảnh đã normalize (0.0-1.0)
        """
        # Chuyển về float32 và normalize về [0, 1]
        normalized = image.astype(np.float32) / 255.0
        
        # Đảm bảo có channel dimension cho CNN
        if len(normalized.shape) == 2:
            normalized = np.expand_dims(normalized, axis=-1)
            
        logger.debug(f"Normalized image, shape: {normalized.shape}")
        return normalized
    
    def preprocess_for_ocr(self, image_path: Union[str, Path]) -> List[np.ndarray]:
        """
        Pipeline hoàn chỉnh để preprocess ảnh hóa đơn cho OCR
        
        Workflow cải thiện:
        1. Load image
        2. Convert to grayscale  
        3. Reduce noise
        4. Apply thresholding (thử nhiều phương pháp)
        5. Find text regions (thử nhiều cách)
        6. Nếu không tìm thấy, chia ảnh thành các phần nhỏ
        7. Crop and resize each region
        8. Normalize for neural network
        
        Args:
            image_path: Đường dẫn ảnh hóa đơn
            
        Returns:
            List các ảnh text đã preprocess, sẵn sàng cho OCR model
        """
        logger.info(f"Starting preprocessing pipeline for: {image_path}")
        
        # 1. Load image
        image = self.load_image(image_path)
        
        # 2. Convert to grayscale
        gray = self.convert_to_grayscale(image)
        # 2b. Deskew nếu ảnh bị nghiêng
        gray = self.deskew_image(gray)
        
        # 3. Reduce noise + enhance contrast
        denoised = self.reduce_noise(gray)
        denoised = self.enhance_contrast(denoised)
        
        # 4. Thử nhiều phương pháp thresholding với nhiều parameters
        regions = None
        methods = ['adaptive', 'otsu', 'simple']
        
        # Thử với nhiều adaptive threshold block sizes
        adaptive_configs = [
            {'blockSize': 11, 'C': 2},
            {'blockSize': 15, 'C': 3},
            {'blockSize': 21, 'C': 5},
        ]
        
        for method in methods:
            if method == 'adaptive':
                # Thử nhiều config adaptive
                for config in adaptive_configs:
                    try:
                        thresh = cv2.adaptiveThreshold(
                            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                            cv2.THRESH_BINARY, config['blockSize'], config['C']
                        )
                        regions = self.find_text_regions(thresh)
                        if regions and len(regions) >= 2:  # Giảm yêu cầu từ 3 xuống 2 regions
                            logger.info(f"Found {len(regions)} text regions using adaptive threshold (block={config['blockSize']}, C={config['C']})")
                            break
                    except Exception:
                        continue
                if regions and len(regions) >= 2:
                    break
            else:
                binary = self.apply_thresholding(denoised, method=method)
                regions = self.find_text_regions(binary)
                
                if regions and len(regions) >= 2:  # Giảm yêu cầu từ 3 xuống 2 regions
                    logger.info(f"Found {len(regions)} text regions using {method} thresholding")
                    break
        
        # 5. Nếu vẫn không tìm thấy đủ regions, thử line segmentation theo chiếu ngang
        if not regions or len(regions) < 2:
            try:
                proj = np.sum(denoised, axis=1)  # dựa trên cường độ
                proj = (proj - proj.min()) / (proj.ptp() + 1e-6)
                thresh = proj.mean() * 0.6
                lines_idx = []
                start = None
                for i, v in enumerate(proj):
                    if v < thresh and start is None:
                        start = i
                    elif v >= thresh and start is not None:
                        if i - start > 10:  # tối thiểu 10 px chiều cao dòng
                            lines_idx.append((start, i))
                        start = None
                if start is not None and (len(proj) - start) > 10:
                    lines_idx.append((start, len(proj)))
                if lines_idx:
                    h, w = gray.shape[:2]
                    regions = [(0, max(0, s-2), w, min(h, e+2)-max(0, s-2)) for s, e in lines_idx]
            except Exception:
                pass

        # 6. Nếu vẫn không tìm thấy, thử phương pháp fallback: chia ảnh thành grid
        if not regions:
            logger.warning("Không tìm thấy vùng text, sử dụng grid-based approach")
            # Lưới dày hơn cho ảnh nhỏ
            h, w = gray.shape[:2]
            if max(h, w) < 800:
                regions = self._create_grid_regions(gray, grid_rows=10, grid_cols=8)
            else:
                regions = self._create_grid_regions(gray, grid_rows=8, grid_cols=6)
        
        # 6. Nếu vẫn không có, dùng toàn bộ ảnh
        if not regions:
            logger.warning("Sử dụng toàn bộ ảnh như một text region")
            fallback = self.resize_for_ocr(gray)
            return [self.normalize_image(fallback)]
        
        # 6. Crop text regions từ ảnh grayscale (không phải binary)
        cropped_images = self.crop_text_regions(gray, regions)
        
        # 7. Resize và normalize từng region
        processed_images = []
        for i, cropped in enumerate(cropped_images):
            # Resize về kích thước chuẩn
            resized = self.resize_for_ocr(cropped)
            
            # Normalize cho neural network
            normalized = self.normalize_image(resized)
            
            processed_images.append(normalized)

        # 7b. Luôn bổ sung một bản OCR toàn ảnh (để bắt trường hợp contour bỏ sót)
        try:
            full_norm = self.normalize_image(self.resize_for_ocr(gray))
            processed_images.append(full_norm)
        except Exception:
            pass

        if not processed_images:
            logger.warning("Không tạo được text region sau cropping, fallback toàn ảnh")
            fallback = self.normalize_image(self.resize_for_ocr(gray))
            return [fallback]
            
        logger.info(f"Preprocessing completed. Generated {len(processed_images)} text images")
        return processed_images
    
    def save_debug_images(self, image_path: Union[str, Path], 
                         output_dir: Union[str, Path] = "debug_output"):
        """
        Lưu ảnh debug để kiểm tra từng bước preprocessing
        
        Args:
            image_path: Đường dẫn ảnh input
            output_dir: Thư mục lưu debug images
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        # Load và process
        image = self.load_image(image_path)
        gray = self.convert_to_grayscale(image)
        denoised = self.reduce_noise(gray)
        binary = self.apply_thresholding(denoised)
        regions = self.find_text_regions(binary)
        
        # Lưu từng bước
        cv2.imwrite(str(output_dir / "01_original.jpg"), image)
        cv2.imwrite(str(output_dir / "02_grayscale.jpg"), gray)
        cv2.imwrite(str(output_dir / "03_denoised.jpg"), denoised)
        cv2.imwrite(str(output_dir / "04_binary.jpg"), binary)
        
        # Vẽ bounding boxes trên ảnh gốc
        image_with_boxes = image.copy()
        for i, (x, y, w, h) in enumerate(regions):
            cv2.rectangle(image_with_boxes, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(image_with_boxes, str(i), (x, y-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        cv2.imwrite(str(output_dir / "05_text_regions.jpg"), image_with_boxes)
        
        # Lưu từng text region
        cropped_images = self.crop_text_regions(gray, regions)
        for i, cropped in enumerate(cropped_images):
            cv2.imwrite(str(output_dir / f"region_{i:03d}.jpg"), cropped)
            
        logger.info(f"Debug images saved to: {output_dir}")


# Utility functions
def batch_preprocess_images(image_paths: List[Union[str, Path]], 
                          preprocessor: ImagePreprocessor = None) -> List[List[np.ndarray]]:
    """
    Xử lý batch nhiều ảnh cùng lúc
    
    Args:
        image_paths: List đường dẫn ảnh
        preprocessor: Instance của ImagePreprocessor (tạo mới nếu None)
        
    Returns:
        List of lists, mỗi list chứa các text images từ một ảnh hóa đơn
    """
    if preprocessor is None:
        preprocessor = ImagePreprocessor()
        
    results = []
    
    for image_path in image_paths:
        try:
            processed_images = preprocessor.preprocess_for_ocr(image_path)
            results.append(processed_images)
        except Exception as e:
            logger.error(f"Lỗi xử lý ảnh {image_path}: {str(e)}")
            results.append([])  # Thêm list rỗng cho ảnh lỗi
            
    return results


if __name__ == "__main__":
    # Test preprocessing module
    preprocessor = ImagePreprocessor()
    
    # Test với ảnh mẫu (thay đổi đường dẫn phù hợp)
    test_image = "test_invoice.jpg"
    
    try:
        # Process ảnh
        processed_images = preprocessor.preprocess_for_ocr(test_image)
        print(f"Đã xử lý {len(processed_images)} text regions")
        
        # Lưu debug images
        preprocessor.save_debug_images(test_image)
        print("Debug images đã được lưu")
        
    except FileNotFoundError:
        print(f"Không tìm thấy file test: {test_image}")
        print("Vui lòng thêm ảnh hóa đơn để test")