"""Test total amount extraction logic"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.extraction import InvoiceExtractor
from extract_with_annotations import parse_annotation_file

text = parse_annotation_file('data/raw/sroie/annotations/X51008099071.txt')
lines = [l.strip() for l in text.split('\n') if l.strip()]

extractor = InvoiceExtractor()

print("="*60)
print("TESTING TOTAL AMOUNT EXTRACTION")
print("="*60)

print("\nText lines around TOTAL:")
for i, line in enumerate(lines):
    if 'total' in line.lower():
        print(f"\nLine {i}: '{line}'")
        for offset in [-2, -1, 0, 1, 2, 3]:
            idx = i + offset
            if 0 <= idx < len(lines):
                prices = extractor.extract_prices(lines[idx])
                if prices:
                    print(f"  Line {idx} (offset {offset}): '{lines[idx]}' -> Prices: {prices}")

print("\n" + "="*60)
print("EXTRACTING TOTAL AMOUNT:")
print("="*60)

result = extractor.extract_total_amount(text, lines)
print(f"Result: {result}")

# Manual check
print("\nManual check - Line 16 (TOTAL):")
print(f"  Line 16: '{lines[16]}'")
print(f"  Line 17: '{lines[17]}'")  
print(f"  Line 18: '{lines[18]}'")
prices_18 = extractor.extract_prices(lines[18])
print(f"  Prices in line 18: {prices_18}")

