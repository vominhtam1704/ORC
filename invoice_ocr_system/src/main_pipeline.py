"""
Main Pipeline cho Invoice OCR System

Pipeline kết nối tất cả module:
1. Preprocessing: Load và xử lý ảnh hóa đơn
2. OCR: Nhận dạng text từ ảnh (CRNN model)
3. Extraction: Trích xuất thông tin có cấu trúc
4. Output: Xuất kết quả JSON/CSV

Usage:
    from main_pipeline import InvoiceOCRPipeline
    
    ocr = InvoiceOCRPipeline(model_path="models/best_model.pth")
    result = ocr.process_invoice("invoice.jpg")
    print(result)
"""

import torch
import math
import numpy as np
from pathlib import Path
from typing import Union, Dict, List, Optional
import json
import logging

from .preprocessing import ImagePreprocessor
from .model import CRNN, Alphabet, get_default_alphabet
from .extraction import InvoiceExtractor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OCREngine:
    """
    OCR Engine sử dụng CRNN model để nhận dạng text từ ảnh
    """
    
    def __init__(self, 
                 model_path: str,
                 alphabet: Alphabet,
                 device: str = None,
                 beam_width: int = 0):
        """
        Args:
            model_path: Đường dẫn model đã train
            alphabet: Alphabet instance
            device: 'cuda' hoặc 'cpu' (auto-detect nếu None)
        """
        self.alphabet = alphabet
        # beam_width = 0 -> dùng greedy như cũ; >0 -> dùng beam search CTC
        self.beam_width = max(0, int(beam_width or 0))
        
        # Setup device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        logger.info(f"OCR Engine using device: {self.device}")
        
        # Load model
        self.model = self._load_model(model_path)
        self.model.eval()
        
    def _load_model(self, model_path: str) -> CRNN:
        """Load trained CRNN model"""
        
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Get model config
        if 'config' in checkpoint:
            config = checkpoint['config']
            hidden_size = config.get('hidden_size', 256)
            num_lstm_layers = config.get('num_lstm_layers', 2)
            input_channels = config.get('input_channels', 1)
        else:
            # Default config
            hidden_size = 256
            num_lstm_layers = 2
            input_channels = 1
        
        # Create model
        from .model.crnn import create_crnn_model
        model = create_crnn_model(
            alphabet_size=self.alphabet.size,
            input_channels=input_channels,
            hidden_size=hidden_size,
            num_lstm_layers=num_lstm_layers
        )
        
        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        
        logger.info(f"Model loaded from: {model_path}")
        return model
    
    def recognize_batch(self, images: List[np.ndarray]) -> List[str]:
        """
        Nhận dạng batch images
        
        Args:
            images: List of preprocessed images (normalized, shape=(H, W) hoặc (H, W, 1))
            
        Returns:
            List of recognized text strings
        """
        if not images:
            return []
        
        # Convert to tensors
        image_tensors = []
        for img in images:
            # Ensure correct shape
            if len(img.shape) == 2:
                img = np.expand_dims(img, axis=0)  # Add channel dim
            elif len(img.shape) == 3 and img.shape[2] == 1:
                img = img.transpose(2, 0, 1)  # (H, W, 1) -> (1, H, W)
            
            # Convert to tensor
            tensor = torch.from_numpy(img).float()
            image_tensors.append(tensor)
        
        # Pad to same width
        max_width = max(t.shape[2] for t in image_tensors)
        padded_tensors = []
        
        for tensor in image_tensors:
            _, h, w = tensor.shape
            if w < max_width:
                padding = torch.zeros(1, h, max_width - w)
                tensor = torch.cat([tensor, padding], dim=2)
            padded_tensors.append(tensor)
        
        # Stack into batch
        batch = torch.stack(padded_tensors).to(self.device)  # (B, 1, H, W)
        
        # Inference
        with torch.no_grad():
            predictions = self.model(batch)  # (B, T, num_classes)
        
        # Decode predictions với greedy hoặc beam search
        texts = []
        confidence_threshold = -3.0  # Log probability threshold (giữ như cũ)
        
        for pred in predictions:
            # pred shape: (T, num_classes), log probabilities
            if self.beam_width and self.beam_width > 0:
                text = self._ctc_beam_search_decode(pred, beam_width=self.beam_width)
            else:
                # Greedy decoding với confidence filtering
                pred_indices = []
                for t in range(pred.shape[0]):
                    max_idx = pred[t].argmax().item()
                    max_log_prob = pred[t, max_idx].item()
                    if max_log_prob > confidence_threshold or max_idx == self.alphabet.blank_idx:
                        pred_indices.append(max_idx)
                text = self.alphabet.decode_ctc(pred_indices)
            texts.append(text)
        
        return texts

    def _ctc_beam_search_decode(self, log_probs: torch.Tensor, beam_width: int = 5) -> str:
        """Đơn giản CTC beam search (không dùng thư viện ngoài).
        Args:
            log_probs: (T, C) tensor là log-probabilities
            beam_width: số nhánh beam
        Returns:
            decoded string
        """
        T, C = log_probs.shape
        blank = self.alphabet.blank_idx

        # Beam là dict: sequence(tuple of ints) -> (log_prob_ending_with_blank, log_prob_ending_with_non_blank)
        beams = {(): (0.0, float('-inf'))}  # log(1)=0 cho blank-only

        for t in range(T):
            next_beams = {}
            # Lấy top-K ký tự theo log prob ở timestep t để giảm tính toán
            topk_vals, topk_idx = torch.topk(log_probs[t], k=min(beam_width * 2, C))
            topk_vals = topk_vals.tolist()
            topk_idx = topk_idx.tolist()

            for seq, (pb, pnb) in beams.items():
                # Xử lý blank
                logp_blank = log_probs[t, blank].item()
                nb_pb = _log_sum_exp(pb + logp_blank, pnb + logp_blank)
                _add_beam(next_beams, seq, nb_pb, float('-inf'))

                # Xử lý các ký tự khác trong top-k
                for k_idx, k_logp in zip(topk_idx, topk_vals):
                    if k_idx == blank:
                        continue
                    last = seq[-1] if seq else None
                    if k_idx == last:
                        # Lặp lại ký tự: chỉ có thể đến từ pb (blank trước) -> non-blank
                        nb_pnb = pnb  # nếu trước là non-blank cùng ký tự, CTC coi là kéo dài, không thêm mới
                        nb_pnb = _log_sum_exp(nb_pnb, pb + k_logp)
                        _add_beam(next_beams, seq, float('-inf'), nb_pnb)
                    else:
                        # Ký tự mới
                        new_seq = seq + (k_idx,)
                        nb_pnb = _log_sum_exp(float('-inf'), pb + k_logp)
                        nb_pnb = _log_sum_exp(nb_pnb, pnb + k_logp)
                        _add_beam(next_beams, new_seq, float('-inf'), nb_pnb)

            # Prune top beam_width theo tổng log prob
            beams = _prune_beams(next_beams, beam_width)

        # Chọn beam tốt nhất
        best_seq = max(beams.items(), key=lambda kv: _log_sum_exp(kv[1][0], kv[1][1]))[0]
        return self.alphabet.decode_ctc(list(best_seq))


def _log_sum_exp(a: float, b: float) -> float:
    if a == float('-inf'):
        return b
    if b == float('-inf'):
        return a
    m = a if a > b else b
    return m + math.log1p(math.exp(-abs(a - b)))


def _add_beam(store: dict, seq: tuple, pb: float, pnb: float):
    cur_pb, cur_pnb = store.get(seq, (float('-inf'), float('-inf')))
    if pb != float('-inf'):
        cur_pb = _log_sum_exp(cur_pb, pb)
    if pnb != float('-inf'):
        cur_pnb = _log_sum_exp(cur_pnb, pnb)
    store[seq] = (cur_pb, cur_pnb)


def _prune_beams(store: dict, beam_width: int):
    # Sắp xếp theo tổng log prob
    items = sorted(store.items(), key=lambda kv: _log_sum_exp(kv[1][0], kv[1][1]), reverse=True)
    return dict(items[:beam_width])
    
    def recognize(self, image: np.ndarray) -> str:
        """
        Nhận dạng single image
        
        Args:
            image: Preprocessed image
            
        Returns:
            Recognized text string
        """
        results = self.recognize_batch([image])
        return results[0] if results else ""


class InvoiceOCRPipeline:
    """
    Complete pipeline cho Invoice OCR
    
    Kết hợp:
    1. Image Preprocessing
    2. Text Recognition (CRNN)
    3. Information Extraction (NLP + Regex)
    """
    
    def __init__(self,
                 model_path: str = "models/best_model.pth",
                 alphabet_path: str = "config/alphabet.json",
                 device: str = None,
                 beam_width: int = 5):
        """
        Args:
            model_path: Đường dẫn trained model
            alphabet_path: Đường dẫn alphabet config
            device: Device để run model
        """
        logger.info("Initializing Invoice OCR Pipeline...")
        
        # Load alphabet
        if Path(alphabet_path).exists():
            self.alphabet = Alphabet.load_alphabet(alphabet_path)
        else:
            logger.warning(f"Alphabet file not found: {alphabet_path}, using default")
            self.alphabet = get_default_alphabet()
        
        # Initialize modules
        self.preprocessor = ImagePreprocessor(target_height=32, target_width=256)
        self.ocr_engine = OCREngine(model_path, self.alphabet, device, beam_width=beam_width)
        self.extractor = InvoiceExtractor()
        
        logger.info("Pipeline initialized successfully")
    
    def process_invoice(self, 
                       image_path: Union[str, Path],
                       output_format: str = 'json',
                       save_path: Optional[str] = None) -> Dict:
        """
        Xử lý hóa đơn hoàn chỉnh
        
        Workflow:
        1. Load và preprocess ảnh
        2. OCR nhận dạng text
        3. Extract thông tin
        4. Format output
        5. Save nếu cần
        
        Args:
            image_path: Đường dẫn ảnh hóa đơn
            output_format: 'json' hoặc 'dict'
            save_path: Đường dẫn lưu output (None = không lưu)
            
        Returns:
            Extracted invoice data (dict)
        """
        logger.info(f"Processing invoice: {image_path}")
        
        # 1. Preprocessing
        logger.info("Step 1: Preprocessing image...")
        text_images = self.preprocessor.preprocess_for_ocr(image_path)
        
        if not text_images:
            logger.warning("No text regions found in image")
            return {
                'error': 'No text regions detected',
                'store_name': None,
                'address': None,
                'phone': None,
                'date': None,
                'time': None,
                'invoice_id': None,
                'items': [],
                'total_amount': None
            }
        
        logger.info(f"Found {len(text_images)} text regions")
        
        # 2. OCR Recognition
        logger.info("Step 2: Recognizing text...")
        recognized_texts = self.ocr_engine.recognize_batch(text_images)
        
        # Filter và clean text
        filtered_texts = self._filter_ocr_results(recognized_texts)
        
        # Combine thành full text với spacing thông minh
        full_text = self._combine_ocr_texts(filtered_texts)
        logger.info(f"Recognized text:\n{full_text[:300]}...")  # Show first 300 chars
        
        # 3. Information Extraction
        logger.info("Step 3: Extracting invoice information...")
        extracted_data = self.extractor.extract_all(full_text)
        
        # Add metadata
        extracted_data['_metadata'] = {
            'image_path': str(image_path),
            'num_text_regions': len(text_images),
            'ocr_text': full_text
        }
        
        # 4. Format output
        if output_format == 'json':
            result = json.dumps(extracted_data, ensure_ascii=False, indent=2)
        else:
            result = extracted_data
        
        # 5. Save nếu cần
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(exist_ok=True, parents=True)
            
            with open(save_path, 'w', encoding='utf-8') as f:
                if output_format == 'json':
                    f.write(result)
                else:
                    json.dump(result, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Results saved to: {save_path}")
        
        logger.info("Invoice processing completed")
        return extracted_data if output_format == 'dict' else result
    
    def process_batch(self,
                     image_paths: List[Union[str, Path]],
                     output_dir: str = "output") -> List[Dict]:
        """
        Xử lý batch nhiều hóa đơn
        
        Args:
            image_paths: List đường dẫn ảnh
            output_dir: Thư mục lưu output
            
        Returns:
            List of extracted data dicts
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        results = []
        
        for i, image_path in enumerate(image_paths):
            logger.info(f"\nProcessing {i+1}/{len(image_paths)}: {image_path}")
            
            try:
                # Process
                result = self.process_invoice(
                    image_path,
                    output_format='dict',
                    save_path=None
                )
                
                # Save individual result
                output_file = output_dir / f"{Path(image_path).stem}_result.json"
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)
                
                results.append(result)
                
            except Exception as e:
                logger.error(f"Error processing {image_path}: {str(e)}")
                results.append({'error': str(e), 'image_path': str(image_path)})
        
        # Save combined results
        combined_file = output_dir / "all_results.json"
        with open(combined_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        logger.info(f"\nBatch processing completed. Results saved to: {output_dir}")
        return results
    
    def _filter_ocr_results(self, texts: List[str]) -> List[str]:
        """Filter và clean OCR results"""
        filtered = []
        
        for text in texts:
            # Strip whitespace
            text = text.strip()
            
            # Skip empty hoặc quá ngắn (chỉ có 1 ký tự và không phải alphanumeric)
            if len(text) == 0:
                continue
            
            # Skip nếu chỉ có ký tự đặc biệt (không có chữ cái hoặc số)
            if len(text) == 1 and not text[0].isalnum():
                continue
            
            # Skip nếu chỉ có ký tự đặc biệt lặp lại
            if len(text) <= 2 and all(c in ':-.* ' for c in text):
                continue
            
            filtered.append(text)
        
        return filtered
    
    def _combine_ocr_texts(self, texts: List[str]) -> str:
        """Combine OCR texts với spacing thông minh"""
        if not texts:
            return ""
        
        combined = []
        
        for i, text in enumerate(texts):
            text = text.strip()
            if not text or len(text) < 1:
                continue
            
            # Filter bỏ các text chỉ có 1-2 ký tự đặc biệt
            if len(text) <= 2 and not any(c.isalnum() for c in text):
                continue
            
            # Nếu có text trước đó, quyết định merge hay newline
            if combined:
                last_text = combined[-1]
                last_char = last_text[-1] if last_text else ''
                first_char = text[0] if text else ''
                
                # Merge nếu:
                # 1. Cả 2 đều là alphanumeric và text hiện tại ngắn (< 20 chars)
                # 2. Hoặc last text kết thúc bằng số và text hiện tại bắt đầu bằng số (giá tiền)
                # 3. Hoặc last text kết thúc bằng dấu và text hiện tại là số/chữ
                should_merge = False
                
                if last_char.isalnum() and first_char.isalnum():
                    if len(text) < 20:  # Text ngắn có thể là phần tiếp theo
                        should_merge = True
                
                if last_char.isdigit() and first_char.isdigit():
                    should_merge = True  # Số liên tiếp (như giá tiền)
                
                if last_char in ':,-' and first_char.isalnum():
                    should_merge = True  # Sau dấu câu thường là text tiếp theo
                
                if should_merge:
                    # Merge với space
                    combined[-1] = last_text + ' ' + text
                else:
                    # Thêm newline
                    combined.append(text)
            else:
                # Text đầu tiên
                combined.append(text)
        
        # Post-process: merge các dòng ngắn liên tiếp
        result_lines = []
        for line in combined:
            if result_lines and len(line) < 15 and len(result_lines[-1]) < 30:
                # Merge dòng ngắn với dòng trước
                result_lines[-1] += ' ' + line
            else:
                result_lines.append(line)
        
        return '\n'.join(result_lines)


def main():
    """
    Main function để chạy pipeline từ command line
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="Invoice OCR Pipeline")
    parser.add_argument('image', type=str, help='Path to invoice image')
    parser.add_argument('--model', type=str, default='models/best_model.pth',
                       help='Path to trained model')
    parser.add_argument('--alphabet', type=str, default='config/alphabet.json',
                       help='Path to alphabet config')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save output JSON')
    parser.add_argument('--device', type=str, default=None,
                       help='Device: cuda or cpu')
    
    args = parser.parse_args()
    
    # Create pipeline
    pipeline = InvoiceOCRPipeline(
        model_path=args.model,
        alphabet_path=args.alphabet,
        device=args.device
    )
    
    # Process invoice
    result = pipeline.process_invoice(
        args.image,
        output_format='json',
        save_path=args.output
    )
    
    # Print result
    print("\n" + "="*50)
    print("INVOICE OCR RESULT")
    print("="*50)
    print(result)
    print("="*50)


if __name__ == "__main__":
    main()