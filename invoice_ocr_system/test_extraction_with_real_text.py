"""Script để test extraction logic với text thực sự từ annotations"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.extraction import InvoiceExtractor

def read_annotation_file(annotation_path):
    """Đọc annotation file và parse thành text
    
    Format: x1,y1,x2,y2,x3,y3,x4,y4,text
    """
    with open(annotation_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    text_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # Format: coordinates,text - split by last comma
        # Tìm vị trí của text (sau các số)
        parts = line.split(',')
        if len(parts) >= 9:  # Ít nhất 8 số (coordinates) + 1 text
            # Text là phần cuối cùng (có thể có dấu phẩy trong text)
            # Join lại từ phần thứ 8 (index 8) trở đi
            text = ','.join(parts[8:]) if len(parts) > 8 else parts[-1]
            text_lines.append(text)
        else:
            # Nếu không đúng format, thử parse như plain text hoặc JSON
            try:
                import json
                data = json.loads(line)
                if isinstance(data, dict):
                    if 'text' in data:
                        text_lines.append(data['text'])
                    elif 'label' in data:
                        text_lines.append(data['label'])
            except:
                text_lines.append(line)
    
    return '\n'.join(text_lines)

def main():
    """Test extraction với annotation text"""
    
    # Đọc annotation
    annotation_path = Path('data/raw/sroie/annotations/X51008099071.txt')
    if not annotation_path.exists():
        print(f"Annotation file not found: {annotation_path}")
        return
    
    print("="*60)
    print("TESTING EXTRACTION WITH REAL TEXT FROM ANNOTATION")
    print("="*60)
    
    # Đọc text từ annotation
    annotation_text = read_annotation_file(annotation_path)
    print(f"\nAnnotation text (first 500 chars):")
    print(annotation_text[:500])
    print("...")
    
    # Test extraction
    extractor = InvoiceExtractor()
    result = extractor.extract_all(annotation_text)
    
    print("\n" + "="*60)
    print("EXTRACTION RESULTS:")
    print("="*60)
    for key, value in result.items():
        if value:
            print(f"  [OK] {key}: {value}")
        else:
            print(f"  [X] {key}: None")
    
    # Print full result
    import json
    print("\n" + "="*60)
    print("FULL RESULT (JSON):")
    print("="*60)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

