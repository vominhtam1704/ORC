"""Script để debug extraction logic"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.extraction import InvoiceExtractor
from extract_with_annotations import parse_annotation_file

# Đọc text từ annotation
annotation_path = Path('data/raw/sroie/annotations/X51008099071.txt')
text = parse_annotation_file(annotation_path)

print("="*60)
print("DEBUG EXTRACTION")
print("="*60)
print(f"\nText:\n{text[:300]}...")
print("\n" + "="*60)

# Extract
extractor = InvoiceExtractor()
lines = [l.strip() for l in text.split('\n') if l.strip()]

# Debug total amount
print("\nDEBUG TOTAL AMOUNT:")
print("-"*60)
for i, line in enumerate(lines):
    line_lower = line.lower()
    if 'total' in line_lower:
        print(f"Line {i}: '{line}'")
        prices = extractor.extract_prices(line)
        if prices:
            print(f"  Prices in line: {prices}")
        # Check next line
        if i + 1 < len(lines):
            next_prices = extractor.extract_prices(lines[i+1])
            if next_prices:
                print(f"  Prices in next line '{lines[i+1]}': {next_prices}")
        # Check prev line
        if i > 0:
            prev_prices = extractor.extract_prices(lines[i-1])
            if prev_prices:
                print(f"  Prices in prev line '{lines[i-1]}': {prev_prices}")

# Debug all prices
print("\nDEBUG ALL PRICES:")
print("-"*60)
all_prices = extractor.extract_prices(text)
print(f"All prices found: {all_prices}")

# Debug address
print("\nDEBUG ADDRESS:")
print("-"*60)
address = extractor.extract_address(text, lines)
print(f"Address: {address}")
if address:
    address_prices = extractor.extract_prices(address)
    print(f"Prices in address: {address_prices}")

# Test extraction
result = extractor.extract_all(text)
print("\n" + "="*60)
print("FINAL RESULT:")
print("="*60)
print(f"Total Amount: {result.get('total_amount')}")
print(f"Address: {result.get('address')}")
print(f"Items: {result.get('items')}")

