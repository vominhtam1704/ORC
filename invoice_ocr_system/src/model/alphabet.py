"""
Alphabet Definition cho OCR System

Định nghĩa bộ ký tự hỗ trợ cho tiếng Anh và tiếng Việt:
- Chữ cái Latin (a-z, A-Z)
- Số (0-9)  
- Ký tự đặc biệt và dấu câu
- Ký tự tiếng Việt (có dấu)
- Blank symbol cho CTC

Alphabet mapping:
- Character -> Index
- Index -> Character
- Các utility functions cho encode/decode
"""

import string
from typing import Dict, List, Tuple, Optional


class Alphabet:
    """
    Class quản lý alphabet cho OCR system
    
    Bao gồm:
    - Ký tự Latin cơ bản
    - Số
    - Dấu câu và ký tự đặc biệt
    - Ký tự tiếng Việt có dấu
    - Blank symbol cho CTC
    """
    
    def __init__(self, use_vietnamese: bool = True, custom_chars: str = ""):
        """
        Khởi tạo alphabet
        
        Args:
            use_vietnamese: Có sử dụng ký tự tiếng Việt không
            custom_chars: Ký tự tùy chỉnh thêm vào
        """
        self.use_vietnamese = use_vietnamese
        self.custom_chars = custom_chars
        
        # Xây dựng alphabet
        self._build_alphabet()
        
        # Tạo mapping dictionaries
        self._create_mappings()
        
    def _build_alphabet(self):
        """Xây dựng danh sách ký tự alphabet"""
        
        # 1. Blank symbol cho CTC (luôn là index 0)
        chars = ['<BLANK>']
        
        # 2. Chữ cái Latin thường
        chars.extend(list(string.ascii_lowercase))
        
        # 3. Chữ cái Latin hoa
        chars.extend(list(string.ascii_uppercase))
        
        # 4. Chữ số
        chars.extend(list(string.digits))
        
        # 5. Dấu câu và ký tự đặc biệt phổ biến trong hóa đơn
        punctuation = [
            ' ',      # space
            '.',      # dấu chấm
            ',',      # dấu phẩy  
            ':',      # dấu hai chấm
            ';',      # dấu chấm phẩy
            '!',      # dấu chấm than
            '?',      # dấu hỏi
            '-',      # dấu gạch ngang
            '_',      # gạch dưới
            '/',      # gạch chéo
            '\\',     # gạch chéo ngược
            '(',      # ngoặc đơn mở
            ')',      # ngoặc đơn đóng
            '[',      # ngoặc vuông mở
            ']',      # ngoặc vuông đóng
            '{',      # ngoặc nhọn mở
            '}',      # ngoặc nhọn đóng
            '+',      # dấu cộng
            '=',      # dấu bằng
            '*',      # dấu nhân
            '%',      # phần trăm
            '$',      # đô la
            '€',      # euro
            '£',      # bảng Anh
            '¥',      # yen
            '₫',      # đồng Việt Nam
            '@',      # at symbol
            '#',      # hash
            '&',      # và
            '"',      # ngoặc kép
            "'",      # ngoặc đơn
            '`',      # backtick
            '~',      # tilde
            '^',      # mũ
            '|',      # pipe
            '<',      # nhỏ hơn
            '>',      # lớn hơn
        ]
        chars.extend(punctuation)
        
        # 6. Ký tự tiếng Việt (nếu được bật)
        if self.use_vietnamese:
            vietnamese_chars = [
                # Nguyên âm có dấu
                'à', 'á', 'ả', 'ã', 'ạ',  # a
                'ă', 'ằ', 'ắ', 'ẳ', 'ẵ', 'ặ',  # ă
                'â', 'ầ', 'ấ', 'ẩ', 'ẫ', 'ậ',  # â
                'è', 'é', 'ẻ', 'ẽ', 'ẹ',  # e
                'ê', 'ề', 'ế', 'ể', 'ễ', 'ệ',  # ê
                'ì', 'í', 'ỉ', 'ĩ', 'ị',  # i
                'ò', 'ó', 'ỏ', 'õ', 'ọ',  # o
                'ô', 'ồ', 'ố', 'ổ', 'ỗ', 'ộ',  # ô
                'ơ', 'ờ', 'ớ', 'ở', 'ỡ', 'ợ',  # ơ
                'ù', 'ú', 'ủ', 'ũ', 'ụ',  # u
                'ư', 'ừ', 'ứ', 'ử', 'ữ', 'ự',  # ư
                'ỳ', 'ý', 'ỷ', 'ỹ', 'ỵ',  # y
                
                # Phiên bản hoa
                'À', 'Á', 'Ả', 'Ã', 'Ạ',
                'Ă', 'Ằ', 'Ắ', 'Ẳ', 'Ẵ', 'Ặ',
                'Â', 'Ầ', 'Ấ', 'Ẩ', 'Ẫ', 'Ậ',
                'È', 'É', 'Ẻ', 'Ẽ', 'Ẹ',
                'Ê', 'Ề', 'Ế', 'Ể', 'Ễ', 'Ệ',
                'Ì', 'Í', 'Ỉ', 'Ĩ', 'Ị',
                'Ò', 'Ó', 'Ỏ', 'Õ', 'Ọ',
                'Ô', 'Ồ', 'Ố', 'Ổ', 'Ỗ', 'Ộ',
                'Ơ', 'Ờ', 'Ớ', 'Ở', 'Ỡ', 'Ợ',
                'Ù', 'Ú', 'Ủ', 'Ũ', 'Ụ',
                'Ư', 'Ừ', 'Ứ', 'Ử', 'Ữ', 'Ự',
                'Ỳ', 'Ý', 'Ỷ', 'Ỹ', 'Ỵ',
                
                # Phụ âm đặc biệt
                'đ', 'Đ'
            ]
            chars.extend(vietnamese_chars)
        
        # 7. Ký tự tùy chỉnh
        if self.custom_chars:
            chars.extend(list(self.custom_chars))
        
        # Loại bỏ duplicate và giữ thứ tự
        seen = set()
        self.chars = []
        for char in chars:
            if char not in seen:
                self.chars.append(char)
                seen.add(char)
                
        print(f"Alphabet size: {len(self.chars)} characters")
        
    def _create_mappings(self):
        """Tạo mapping dictionaries"""
        
        # Character to index
        self.char_to_idx = {char: idx for idx, char in enumerate(self.chars)}
        
        # Index to character  
        self.idx_to_char = {idx: char for idx, char in enumerate(self.chars)}
        
        # Blank index (luôn là 0)
        self.blank_idx = 0
        
        # Alphabet size
        self.size = len(self.chars)
        
    def encode(self, text: str) -> List[int]:
        """
        Encode text thành list of indices
        
        Args:
            text: Input text string
            
        Returns:
            List of character indices
        """
        indices = []
        
        for char in text:
            if char in self.char_to_idx:
                indices.append(self.char_to_idx[char])
            else:
                # Unknown character - có thể skip hoặc thay bằng space
                print(f"Warning: Unknown character '{char}' (ord: {ord(char)})")
                # Thay bằng space
                if ' ' in self.char_to_idx:
                    indices.append(self.char_to_idx[' '])
                    
        return indices
    
    def decode(self, indices: List[int]) -> str:
        """
        Decode list of indices thành text
        
        Args:
            indices: List of character indices
            
        Returns:
            Decoded text string
        """
        chars = []
        
        for idx in indices:
            if idx in self.idx_to_char:
                char = self.idx_to_char[idx]
                if char != '<BLANK>':  # Skip blank symbols
                    chars.append(char)
            else:
                print(f"Warning: Unknown index {idx}")
                
        return ''.join(chars)
    
    def decode_ctc(self, indices: List[int]) -> str:
        """
        Decode CTC output (loại bỏ blank và duplicate)
        
        CTC decoding rules:
        1. Loại bỏ blank symbols
        2. Merge consecutive duplicate characters
        
        Args:
            indices: CTC output indices
            
        Returns:
            Decoded text
        """
        decoded_chars = []
        prev_idx = None
        
        for idx in indices:
            # Skip blank symbols
            if idx == self.blank_idx:
                prev_idx = None
                continue
                
            # Skip consecutive duplicates
            if idx == prev_idx:
                continue
                
            # Add character
            if idx in self.idx_to_char:
                decoded_chars.append(self.idx_to_char[idx])
                
            prev_idx = idx
            
        return ''.join(decoded_chars)
    
    def get_character_info(self) -> Dict:
        """
        Trả về thông tin chi tiết về alphabet
        
        Returns:
            Dictionary chứa thông tin alphabet
        """
        info = {
            'total_size': self.size,
            'blank_idx': self.blank_idx,
            'use_vietnamese': self.use_vietnamese,
            'character_categories': {}
        }
        
        # Phân loại ký tự
        categories = {
            'blank': [],
            'lowercase': [],
            'uppercase': [], 
            'digits': [],
            'punctuation': [],
            'vietnamese': [],
            'custom': []
        }
        
        for char in self.chars:
            if char == '<BLANK>':
                categories['blank'].append(char)
            elif char.islower() and char.isascii():
                categories['lowercase'].append(char)
            elif char.isupper() and char.isascii():
                categories['uppercase'].append(char)
            elif char.isdigit():
                categories['digits'].append(char)
            elif not char.isalnum() and char.isascii():
                categories['punctuation'].append(char)
            elif not char.isascii():
                categories['vietnamese'].append(char)
            else:
                categories['custom'].append(char)
        
        # Thống kê
        for category, chars in categories.items():
            info['character_categories'][category] = {
                'count': len(chars),
                'characters': chars[:10] + (['...'] if len(chars) > 10 else [])  # Show first 10
            }
            
        return info
    
    def save_alphabet(self, filepath: str):
        """
        Lưu alphabet ra file để sử dụng lại
        
        Args:
            filepath: Đường dẫn file lưu
        """
        import json
        
        alphabet_data = {
            'chars': self.chars,
            'use_vietnamese': self.use_vietnamese,
            'custom_chars': self.custom_chars,
            'size': self.size,
            'blank_idx': self.blank_idx
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(alphabet_data, f, ensure_ascii=False, indent=2)
            
        print(f"Alphabet saved to: {filepath}")
    
    @classmethod
    def load_alphabet(cls, filepath: str) -> 'Alphabet':
        """
        Load alphabet từ file
        
        Args:
            filepath: Đường dẫn file alphabet
            
        Returns:
            Alphabet instance
        """
        import json
        
        with open(filepath, 'r', encoding='utf-8') as f:
            alphabet_data = json.load(f)
            
        # Tạo instance mới
        alphabet = cls.__new__(cls)
        alphabet.chars = alphabet_data['chars']
        alphabet.use_vietnamese = alphabet_data['use_vietnamese']
        alphabet.custom_chars = alphabet_data['custom_chars']
        alphabet.size = alphabet_data['size']
        alphabet.blank_idx = alphabet_data['blank_idx']
        
        # Tạo lại mappings
        alphabet._create_mappings()
        
        print(f"Alphabet loaded from: {filepath}")
        return alphabet


# Default alphabet instance
def get_default_alphabet() -> Alphabet:
    """
    Trả về default alphabet cho Vietnamese OCR
    
    Returns:
        Configured Alphabet instance
    """
    return Alphabet(use_vietnamese=True)


# Utility functions
def create_label_file(texts: List[str], alphabet: Alphabet, output_path: str):
    """
    Tạo file label từ list text (cho training)
    
    Args:
        texts: List text cần encode
        alphabet: Alphabet instance
        output_path: Đường dẫn file output
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        for text in texts:
            indices = alphabet.encode(text)
            indices_str = ' '.join(map(str, indices))
            f.write(f"{text}\t{indices_str}\n")
            
    print(f"Label file created: {output_path}")


def load_label_file(label_path: str, alphabet: Alphabet) -> List[Tuple[str, List[int]]]:
    """
    Load label file
    
    Args:
        label_path: Đường dẫn label file
        alphabet: Alphabet instance
        
    Returns:
        List of (text, indices) tuples
    """
    labels = []
    
    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
                
            parts = line.split('\t')
            if len(parts) >= 2:
                text = parts[0]
                indices = list(map(int, parts[1].split()))
                labels.append((text, indices))
                
    print(f"Loaded {len(labels)} labels from {label_path}")
    return labels


if __name__ == "__main__":
    # Test alphabet
    
    # Tạo alphabet
    alphabet = get_default_alphabet()
    
    # In thông tin
    info = alphabet.get_character_info()
    print("Alphabet Info:")
    print(f"Total size: {info['total_size']}")
    print(f"Blank index: {info['blank_idx']}")
    
    for category, data in info['character_categories'].items():
        print(f"{category}: {data['count']} chars - {data['characters']}")
    
    # Test encoding/decoding
    test_texts = [
        "Hello World",
        "Xin chào thế giới",  
        "Hóa đơn: 123,456 VNĐ",
        "Café Sài Gòn - TP.HCM",
        "Email: test@example.com"
    ]
    
    print("\nEncoding/Decoding Test:")
    for text in test_texts:
        indices = alphabet.encode(text)
        decoded = alphabet.decode(indices)
        
        print(f"Original: {text}")
        print(f"Indices:  {indices[:10]}{'...' if len(indices) > 10 else ''}")
        print(f"Decoded:  {decoded}")
        print(f"Match:    {text == decoded}")
        print()
    
    # Test CTC decoding
    print("CTC Decoding Test:")
    # Simulate CTC output với blanks và duplicates
    ctc_output = [0, 1, 1, 0, 2, 2, 2, 0, 3, 0, 0]  # [<BLANK>, a, a, <BLANK>, b, b, b, <BLANK>, c, <BLANK>, <BLANK>]
    ctc_decoded = alphabet.decode_ctc(ctc_output)
    print(f"CTC output: {ctc_output}")
    print(f"CTC decoded: '{ctc_decoded}'")  # Should be 'abc'
    
    # Save alphabet
    alphabet.save_alphabet("alphabet.json")
    
    print("Alphabet test completed!")