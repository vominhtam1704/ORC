"""
Information Extraction Module cho Invoice OCR

Module này sử dụng NLP + Regular Expression để trích xuất các trường thông tin
từ văn bản OCR của hóa đơn:
- Tên cửa hàng / công ty / siêu thị
- Địa chỉ
- Số điện thoại
- Ngày giờ in hóa đơn
- Mã hóa đơn
- Danh sách mặt hàng (tên, số lượng, đơn giá, thành tiền)
- Tổng tiền

Sử dụng:
- Regular Expression cho pattern matching
- NLP techniques cho named entity recognition
- Heuristics cho Vietnamese invoice structure
"""

import re
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InvoiceExtractor:
    """
    Class chính cho trích xuất thông tin hóa đơn
    
    Workflow:
    1. Nhận OCR text
    2. Preprocess text (normalize, clean)
    3. Extract các fields theo pattern
    4. Validate và format output
    5. Return structured data (JSON)
    """
    
    def __init__(self):
        """Initialize extractor với các regex patterns"""
        self._compile_patterns()
        
    def _compile_patterns(self):
        """Compile tất cả regex patterns"""
        
        # Phone patterns - Vietnamese phone numbers
        self.phone_patterns = [
            # Mobile: 09xx, 08xx, 07xx, 05xx, 03xx
            re.compile(r'\b(0[3|5|7|8|9]\d{8})\b'),
            # Landline: (028) hoặc 028
            re.compile(r'\b(\(?\d{2,3}\)?[\s\.-]?\d{3,4}[\s\.-]?\d{3,4})\b'),
            # International format
            re.compile(r'\b(\+84[\s\.-]?\d{1,2}[\s\.-]?\d{3,4}[\s\.-]?\d{3,4})\b')
        ]
        
        # Date patterns
        self.date_patterns = [
            # DD/MM/YYYY
            re.compile(r'\b(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})\b'),
            # DD-MM-YYYY
            re.compile(r'\b(\d{1,2}\-\d{1,2}\-\d{4})\b'),
            # DD.MM.YYYY
            re.compile(r'\b(\d{1,2}\.\d{1,2}\.\d{4})\b'),
            # YYYY/MM/DD
            re.compile(r'\b(\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2})\b'),
        ]
        
        # Time patterns
        self.time_patterns = [
            # HH:MM:SS
            re.compile(r'\b(\d{1,2}:\d{2}:\d{2})\b'),
            # HH:MM
            re.compile(r'\b(\d{1,2}:\d{2})\b'),
        ]
        
        # Invoice ID patterns
        self.invoice_id_patterns = [
            # HD + digits
            re.compile(r'\b(HD\d+)\b', re.IGNORECASE),
            # INV + digits
            re.compile(r'\b(INV\d+)\b', re.IGNORECASE),
            # Bill + digits
            re.compile(r'\b(BILL\d+)\b', re.IGNORECASE),
            # Số hóa đơn
            re.compile(r'(?:Số|No|Number)[\s:]+([A-Z0-9\-]+)', re.IGNORECASE),
            # Receipt
            re.compile(r'\b(RC\d+)\b', re.IGNORECASE),
        ]
        
        # Price patterns - Vietnamese currency
        self.price_patterns = [
            # 123,456 hoặc 123.456
            re.compile(r'\b(\d{1,3}(?:[,\.]\d{3})*)\b'),
            # With currency symbols
            re.compile(r'(\d{1,3}(?:[,\.]\d{3})*)[\s]?(?:đ|₫|VND|đồng)', re.IGNORECASE),
            # Decimal prices
            re.compile(r'\b(\d+\.\d{2})\b'),
        ]
        
        # Keywords cho các field
        self.store_keywords = [
            'cửa hàng', 'siêu thị', 'shop', 'store', 'café', 'cafe', 
            'nhà hàng', 'restaurant', 'công ty', 'company', 'quán'
        ]
        
        self.address_keywords = [
            'địa chỉ', 'address', 'đường', 'street', 'quận', 'district',
            'phường', 'ward', 'thành phố', 'tp', 'city'
        ]
        
        self.total_keywords = [
            'tổng', 'total', 'sum', 'thành tiền', 'amount', 
            'tổng cộng', 'grand total', 'cần thanh toán'
        ]
    
    def extract_phone(self, text: str) -> Optional[str]:
        """
        Trích xuất số điện thoại
        
        Args:
            text: OCR text
            
        Returns:
            Phone number string hoặc None
        """
        for pattern in self.phone_patterns:
            match = pattern.search(text)
            if match:
                phone = match.group(1)
                # Clean và normalize
                phone = re.sub(r'[\s\.\-\(\)]', '', phone)
                return phone
        
        return None
    
    def extract_date(self, text: str) -> Optional[str]:
        """
        Trích xuất ngày
        
        Args:
            text: OCR text
            
        Returns:
            Date string in YYYY-MM-DD format hoặc None
        """
        for pattern in self.date_patterns:
            match = pattern.search(text)
            if match:
                date_str = match.group(1)
                
                # Parse và normalize về YYYY-MM-DD
                try:
                    # Try different formats
                    for fmt in ['%d/%m/%Y', '%d-%m-%Y', '%d.%m.%Y', 
                               '%Y/%m/%d', '%Y-%m-%d', '%d/%m/%y']:
                        try:
                            dt = datetime.strptime(date_str, fmt)
                            return dt.strftime('%Y-%m-%d')
                        except ValueError:
                            continue
                except Exception as e:
                    logger.debug(f"Error parsing date {date_str}: {e}")
                    
        return None
    
    def extract_time(self, text: str) -> Optional[str]:
        """
        Trích xuất giờ
        
        Args:
            text: OCR text
            
        Returns:
            Time string in HH:MM:SS format hoặc None
        """
        for pattern in self.time_patterns:
            match = pattern.search(text)
            if match:
                time_str = match.group(1)
                
                # Normalize về HH:MM:SS
                if time_str.count(':') == 1:
                    time_str += ':00'
                    
                return time_str
        
        return None
    
    def extract_invoice_id(self, text: str) -> Optional[str]:
        """
        Trích xuất mã hóa đơn
        
        Args:
            text: OCR text
            
        Returns:
            Invoice ID string hoặc None
        """
        for pattern in self.invoice_id_patterns:
            match = pattern.search(text)
            if match:
                return match.group(1).strip()
        
        return None
    
    def extract_store_name(self, lines: List[str]) -> Optional[str]:
        """
        Trích xuất tên cửa hàng (thường ở đầu hóa đơn)
        
        Args:
            lines: List các dòng text
            
        Returns:
            Store name string hoặc None
        """
        # Tên cửa hàng thường ở 2-5 dòng đầu tiên
        for i, line in enumerate(lines[:8]):
            line_clean = line.strip()
            if not line_clean or len(line_clean) < 3:
                continue
                
            line_lower = line_clean.lower()
            
            # Skip nếu là số hoặc date/time
            if re.match(r'^[\d\s\-\/:\.]+$', line_clean):
                continue
            
            # Skip nếu là phone number
            if any(p.search(line_clean) for p in self.phone_patterns):
                continue
            
            # Check keywords
            for keyword in self.store_keywords:
                if keyword in line_lower:
                    # Lấy dòng này hoặc dòng trước
                    if i > 0:
                        return lines[i-1].strip()
                    else:
                        return line_clean
            
            # Nếu dòng đầu tiên là chữ IN HOA và khá dài (không phải số)
            if i < 3 and len(line_clean) > 5:
                # Nếu có nhiều chữ cái hoa hoặc chữ cái
                num_letters = sum(1 for c in line_clean if c.isalpha())
                if num_letters >= len(line_clean) * 0.6:  # Ít nhất 60% là chữ cái
                    return line_clean
        
        # Fallback: lấy dòng đầu tiên có nhiều chữ cái nhất (không phải số)
        best_line = None
        best_letter_ratio = 0
        
        for line in lines[:5]:
            line_clean = line.strip()
            if not line_clean or len(line_clean) < 3:
                continue
            
            # Skip nếu chỉ có số
            if re.match(r'^[\d\s\-\/:\.]+$', line_clean):
                continue
            
            letter_ratio = sum(1 for c in line_clean if c.isalpha()) / len(line_clean)
            if letter_ratio > best_letter_ratio and letter_ratio > 0.5:
                best_letter_ratio = letter_ratio
                best_line = line_clean
        
        return best_line if best_line else None
    
    def extract_address(self, text: str, lines: List[str]) -> Optional[str]:
        """
        Trích xuất địa chỉ
        
        Args:
            text: Full OCR text
            lines: List các dòng text
            
        Returns:
            Address string hoặc None
        """
        # Method 1: Tìm dòng có keyword "địa chỉ" hoặc "address"
        for i, line in enumerate(lines):
            line_lower = line.lower()
            
            for keyword in self.address_keywords:
                if keyword in line_lower:
                    # Lấy phần sau keyword
                    addr = re.sub(f'.*{keyword}[\\s:]*', '', line_lower, flags=re.IGNORECASE)
                    if addr.strip():
                        return addr.strip()
                    
                    # Hoặc lấy dòng tiếp theo
                    if i + 1 < len(lines):
                        return lines[i + 1].strip()
        
        # Method 2: Tìm các dòng địa chỉ liên tiếp (thường ở sau store name)
        # Địa chỉ thường có: số + tên đường/địa điểm + thành phố/tỉnh
        address_lines = []
        address_keywords_lower = [kw.lower() for kw in self.address_keywords]
        address_patterns = [
            r'\b(LOT|NO|NUMBER|SỐ)\s+\d+',  # LOT 26151, NO 123
            r'\d+\s+(MILES|KM|KM)',  # 11 1/4 MILES
            r'\d{5}\s+\w+',  # 43000 KAJANG
            r'\b(STREET|ST|ROAD|RD|ĐƯỜNG)\b',
            r'\b(CITY|TP|THÀNH PHỐ|DISTRICT|QUẬN|WARD|PHƯỜNG|STATE|TỈNH)\b',
        ]
        
        # Tìm các dòng có thể là địa chỉ (sau store name, trước phone)
        phone_idx = -1
        store_idx = -1
        
        for i, line in enumerate(lines):
            line_lower = line.lower()
            # Tìm vị trí phone và store name
            if any(p.search(line) for p in self.phone_patterns):
                phone_idx = i
            if i < 10 and any(line_lower.startswith(kw.lower()) for kw in ['company', 'store', 'shop']):
                store_idx = i
        
        # Tìm địa chỉ giữa store và phone
        start_idx = max(store_idx + 1, 2)  # Sau store name, nhưng không quá sớm
        end_idx = phone_idx if phone_idx > 0 else min(15, len(lines))
        
        for i in range(start_idx, end_idx):
            line = lines[i].strip()
            if not line or len(line) < 5:
                continue
            
            line_lower = line.lower()
            
            # Skip nếu là phone, date, invoice ID
            if any(p.search(line) for p in self.phone_patterns):
                break
            if any(p.search(line) for p in self.date_patterns):
                continue
            if any(p.search(line) for p in self.invoice_id_patterns):
                continue
            
            # Check nếu dòng có pattern địa chỉ
            is_address_line = False
            
            # Skip các dòng rõ ràng không phải address
            skip_patterns = [
                r'\b(INVOICE|INV|BILL|RECEIPT|ORDER)\s*(NUMBER|NO|#|ID)',
                r'\b(TEL|PHONE|FAX|EMAIL|WEB)',
                r'\b(GST|TAX|VAT)',
                r'\b(DATE|TIME|NGÀY|GIỜ)',
                r'\b(TOTAL|SUM|TỔNG)',
                r'\b(PUMP|LITRE|KG|G|ML|PCS|UNIT)',
                r'\b(ITEM|PRODUCT|SẢN PHẨM)',
                r'\b(QUANTITY|QTY|SỐ LƯỢNG)',
                r'^\d+\.?\d*\s*(RM|USD|EUR|VND|\$|₫)',  # Giá tiền
                r'^\d+\.?\d{2}\s*$',  # Chỉ có giá tiền
            ]
            
            # Nếu match skip pattern, không phải address
            if any(re.search(pattern, line, re.IGNORECASE) for pattern in skip_patterns):
                continue
            
            # Check pattern địa chỉ
            for pattern in address_patterns:
                if re.search(pattern, line, re.IGNORECASE):
                    is_address_line = True
                    break
            
            # Hoặc nếu dòng có số và chữ (không phải chỉ số)
            if not is_address_line:
                has_digit = bool(re.search(r'\d', line))
                has_letter = bool(re.search(r'[A-Za-zÀ-ỹ]', line))
                # Nếu có cả số và chữ, và không phải price (không có RM, $, etc.)
                if has_digit and has_letter and not re.search(r'\b(RM|USD|EUR|VND|\$|₫)\b', line, re.IGNORECASE):
                    # Không phải là số đơn thuần
                    if not re.match(r'^[\d\s,\.\-\/:]+$', line):
                        # Check xem có phải là item name không (thường dài và có từ đặc biệt)
                        if len(line) > 50:  # Dòng quá dài có thể là item description
                            continue
                        is_address_line = True
            
            if is_address_line:
                # Skip dòng có "SITE :" hoặc chỉ là số đơn thuần
                if re.search(r'SITE\s*:', line, re.IGNORECASE):
                    continue
                if re.match(r'^[\d\s:]+$', line):
                    continue
                # Skip dòng quá dài (có thể là item description)
                if len(line) > 60:
                    continue
                address_lines.append(line)
        
        # Combine các dòng địa chỉ
        if address_lines:
            # Combine với comma và space, loại bỏ duplicate commas
            address = ', '.join(address_lines)
            # Clean up: remove double commas và trailing commas
            address = re.sub(r',+', ',', address)
            address = re.sub(r',\s*,', ', ', address)
            address = address.strip(', ')
            return address.strip()
        
        # Method 3: Pattern matching trong toàn bộ text
        addr_pattern = re.compile(
            r'(\d+[\s\w]*(?:đường|street|st|road|rd)[\s\w]+(?:quận|district|phường|ward|tp|thành phố)[\s\w]+)',
            re.IGNORECASE
        )
        match = addr_pattern.search(text)
        if match:
            return match.group(1).strip()
        
        return None
    
    def extract_prices(self, text: str) -> List[float]:
        """
        Trích xuất tất cả giá tiền trong text
        
        Args:
            text: OCR text
            
        Returns:
            List of prices (float)
        """
        prices = []
        
        # Pattern 1: Số có dấu chấm thập phân (50.00, 9.90, 2.200)
        # Match cả số có 1, 2, 3 chữ số thập phân
        decimal_pattern = re.compile(r'\b(\d+\.\d{1,3})\b')
        for match in decimal_pattern.finditer(text):
            try:
                price_str = match.group(1)
                price = float(price_str)
                # Chỉ lấy số có 1-2 chữ số thập phân (50.00) hoặc số như 2.200 (có thể là giá đơn vị)
                if price > 0:
                    # Ưu tiên số có 2 chữ số thập phân
                    if len(price_str.split('.')[1]) == 2:
                        prices.append(price)
                    elif len(price_str.split('.')[1]) == 3 and price < 100:
                        # Có thể là giá đơn vị như 2.200
                        prices.append(price)
            except ValueError:
                continue
        
        # Pattern 2: Số có dấu phẩy ngăn hàng nghìn (1,234.56 hoặc 123,456)
        comma_pattern = re.compile(r'\b(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\b')
        for match in comma_pattern.finditer(text):
            price_str = match.group(1)
            try:
                # Xử lý: nếu có cả dấu phẩy và chấm, chấm là thập phân
                if '.' in price_str:
                    # Format: 1,234.56
                    price_str = price_str.replace(',', '')
                else:
                    # Format: 123,456 - có thể là hàng nghìn hoặc có thập phân sau phẩy cuối
                    # Thử cả 2 cách
                    price_str_no_comma = price_str.replace(',', '')
                    try:
                        price = float(price_str_no_comma)
                        if price > 0:
                            prices.append(price)
                    except:
                        pass
                    continue
                price = float(price_str)
                if price > 0:
                    prices.append(price)
            except ValueError:
                continue
        
        # Pattern 3: Số đơn giản (không có separator, nhưng có thể là giá)
        # Chỉ lấy số có ít nhất 2 chữ số, nhưng phải cẩn thận với số có dấu chấm
        # Bỏ qua vì đã xử lý ở pattern 1 và 2
        
        # Remove duplicates, giữ thứ tự xuất hiện trong text (quan trọng!)
        seen = set()
        unique_prices = []
        for price in prices:
            # Round để so sánh (tránh duplicate do floating point)
            price_rounded = round(price, 2)
            if price_rounded not in seen:
                seen.add(price_rounded)
                unique_prices.append(price)
        
        return unique_prices
    
    def extract_total_amount(self, text: str, lines: List[str]) -> Optional[float]:
        """
        Trích xuất tổng tiền
        
        Args:
            text: Full OCR text
            lines: List các dòng text
            
        Returns:
            Total amount (float) hoặc None
        """
        # Tìm dòng có keyword "tổng" hoặc "total"
        candidate_prices = []
        
        for i, line in enumerate(lines):
            line_lower = line.lower()
            
            for keyword in self.total_keywords:
                if keyword in line_lower:
                    # Trích xuất số từ dòng này và các dòng gần đó (2 dòng trước và sau)
                    prices_found = []
                    
                    # Tìm trong dòng hiện tại
                    prices_line = self.extract_prices(line)
                    if prices_line:
                        for price in prices_line:
                            prices_found.append((price, i, 0))  # (price, line_idx, offset)
                    
                    # Tìm trong 2 dòng tiếp theo
                    for offset in [1, 2]:
                        if i + offset < len(lines):
                            next_prices = self.extract_prices(lines[i + offset])
                            if next_prices:
                                for price in next_prices:
                                    prices_found.append((price, i + offset, offset))
                    
                    # Tìm trong 2 dòng trước
                    for offset in [1, 2]:
                        if i - offset >= 0:
                            prev_prices = self.extract_prices(lines[i - offset])
                            if prev_prices:
                                for price in prev_prices:
                                    prices_found.append((price, i - offset, -offset))
                    
                    # Score các prices
                    if prices_found:
                        for price, line_idx, offset in prices_found:
                            score = 50  # Base score
                            
                            # Rất cao cho số có 2 chữ số thập phân chính xác (50.00, 9.90)
                            price_str = str(price)
                            if '.' in price_str:
                                decimal_digits = len(price_str.split('.')[1])
                                if decimal_digits == 2:
                                    score += 150  # Rất cao cho 2 chữ số thập phân
                                elif decimal_digits == 1:
                                    score += 50
                                else:
                                    score += 20
                            
                            # Ưu tiên dòng gần "total" hơn
                            # Giá thường ở dòng sau TOTAL (offset +1 hoặc +2)
                            if offset == 1:  # Dòng ngay sau "total" (quan trọng nhất!)
                                score += 150  # Rất cao
                            elif offset == 2:  # Dòng thứ 2 sau "total"
                                score += 120  # Cũng rất cao
                            elif offset == 0:  # Cùng dòng với "total"
                                score += 50
                            elif offset == -1:  # Dòng trước "total"
                                score += 30
                            else:
                                score += 10
                            
                            # Ưu tiên số trong khoảng hợp lý (10-10000)
                            if 10 <= price <= 10000:
                                score += 30
                            elif price < 10:
                                score -= 50  # Trừ nhiều điểm cho số quá nhỏ
                            
                            candidate_prices.append((price, score))
        
        # Nếu tìm thấy prices từ total lines, lấy số tốt nhất
        if candidate_prices:
            # candidate_prices là list of (price, score) tuples
            # Sort by score (descending), then by price (descending)
            candidate_prices.sort(key=lambda x: (-x[1], -x[0]))
            best_price = candidate_prices[0][0]
            return best_price
        
        # Fallback: lấy số tốt nhất trong toàn bộ text (không từ total line)
        all_prices = self.extract_prices(text)
        if all_prices:
            # Loại bỏ số từ address
            address_text = self.extract_address(text, lines) or ""
            address_prices = set(self.extract_prices(address_text)) if address_text else set()
            
            # Filter bỏ các số quá lớn và số từ address
            reasonable_prices = []
            for price in all_prices:
                if price in address_prices:
                    continue  # Skip số từ địa chỉ
                if 1 <= price <= 100000:
                    reasonable_prices.append(price)
            
            if reasonable_prices:
                # Tìm giá trị tốt nhất
                best_price = None
                best_score = 0
                
                for price in reasonable_prices:
                    score = 0
                    
                    # Rất cao cho số có 2 chữ số thập phân chính xác (50.00, 9.90)
                    if price != int(price):
                        price_str = str(price)
                        if '.' in price_str:
                            decimal_part_str = price_str.split('.')[1]
                            # Nếu có đúng 2 chữ số thập phân
                            if len(decimal_part_str) == 2:
                                score += 50
                            elif len(decimal_part_str) == 1:
                                score += 20
                    
                    # Ưu tiên số trong khoảng 10-1000
                    if 10 <= price <= 1000:
                        score += 30
                    elif 1000 < price <= 10000:
                        score += 10
                    elif price < 10:
                        score -= 30  # Trừ điểm cho số quá nhỏ
                    
                    # Ưu tiên số không phải số nguyên nhỏ (có thể là địa chỉ)
                    if price == int(price) and price < 100:
                        score -= 10
                    
                    if score > best_score:
                        best_score = score
                        best_price = price
                
                if best_price and best_score > 0:
                    return best_price
                
                # Nếu không có số tốt, lấy số lớn nhất hợp lý
                filtered = [p for p in reasonable_prices if 10 <= p <= 10000]
                if filtered:
                    return max(filtered)
                
                return max(reasonable_prices) if reasonable_prices else None
        
        return None
    
    def extract_items(self, lines: List[str]) -> List[Dict]:
        """
        Trích xuất danh sách mặt hàng
        
        Format: Tên - Số lượng - Đơn giá - Thành tiền
        
        Args:
            lines: List các dòng text
            
        Returns:
            List of item dicts
        """
        items = []
        
        # Skip keywords - mở rộng danh sách
        skip_keywords = ['mặt hàng', 'item', 'sản phẩm', 'product', 
                        'điện thoại', 'phone', 'email', 'website', 
                        'địa chỉ', 'address', 'đt:', 'tel:', 'fax:',
                        'tổng', 'total', 'sum', 'invoice', 'hóa đơn',
                        'date', 'ngày', 'time', 'giờ', 'gst', 'company',
                        'no', 'number', 'code', 'site', 'pump', 'litre',
                        'cashier', 'cash', 'relief', 'gross', 'pos', 'cno',
                        'shift', 'num', 'section', 'act', 'thank', 'please']
        
        # Pattern cho item line: text + numbers
        # Ví dụ: "Cà phê đen 2 25,000 50,000" hoặc "Cà phê đen 25000"
        
        # Pattern 1: Full format với quantity và 2 prices
        item_pattern_full = re.compile(
            r'^(.+?)\s+(\d+)\s+(\d[\d,\.]+)\s+(\d[\d,\.]+)\s*$'
        )
        
        # Pattern 2: Name + price (đơn giản)
        item_pattern_simple = re.compile(
            r'^(.+?)\s+(\d[\d,\.]{3,})\s*$'  # Ít nhất 3 chữ số (100+)
        )
        
        # Pattern 3: Name có chữ cái + số ở cuối (có thể là giá)
        item_pattern_text_price = re.compile(
            r'^([A-Za-zÀ-ỹ\s]+)\s+(\d[\d,\.]+)\s*$'
        )
        
        # Pattern 4: Item với format đặc biệt (ví dụ: "22.73 LITRE PUMP # 06", "FUELSAVE 95")
        item_pattern_special = re.compile(
            r'^([A-Za-zÀ-ỹ\s#\d]+?)\s+(\d+\.?\d*)\s*(LITRE|L|KG|G|ML|PCS|UNIT|C)\s*(PUMP|#|NO|NUMBER)?\s*(\d*)$',
            re.IGNORECASE
        )
        
        # Pattern 5: Item name + price (format: "NAME RM PRICE" hoặc "NAME PRICE")
        item_pattern_name_price = re.compile(
            r'^([A-Za-zÀ-ỹ\s]+?)\s+(?:RM|USD|EUR|VND|\$|₫)?\s*(\d+\.?\d{2})\s*(?:C|RM)?$',
            re.IGNORECASE
        )
        
        for line in lines:
            line = line.strip()
            
            # Skip empty lines và header lines
            if not line or len(line) < 3:
                continue
            
            line_lower = line.lower()
            if any(kw in line_lower for kw in skip_keywords):
                continue
            
            # Skip nếu chỉ có số (có thể là total amount)
            if re.match(r'^[\d\s,\.]+$', line):
                continue
            
            # Skip nếu là RM, C, hoặc currency symbol đơn lẻ
            if line.upper() in ['RM', 'C', 'USD', 'EUR', 'VND']:
                continue
            
            item_found = False
            
            # Try full pattern first
            match = item_pattern_full.match(line)
            if match:
                name = match.group(1).strip()
                if len(name) > 2:  # Name phải có ít nhất 2 ký tự
                    try:
                        quantity = int(match.group(2))
                        # Parse prices - có thể có dấu phẩy hoặc chấm
                        unit_str = match.group(3).replace(',', '').replace('.', '')
                        total_str = match.group(4).replace(',', '').replace('.', '')
                        
                        unit_price = float(unit_str)
                        total_price = float(total_str)
                        
                        # Validate: total should be close to quantity * unit (tolerance 20%)
                        expected_total = quantity * unit_price
                        if abs(total_price - expected_total) / max(expected_total, 1) < 0.3:
                            items.append({
                                'name': name,
                                'quantity': quantity,
                                'unit_price': unit_price,
                                'total_price': total_price
                            })
                            item_found = True
                    except (ValueError, IndexError):
                        pass
            
            if not item_found:
                # Try simple pattern: name + price
                match = item_pattern_simple.match(line)
                if match:
                    name = match.group(1).strip()
                    price_str = match.group(2).replace(',', '').replace('.', '')
                    
                    # Name phải có chữ cái
                    if len(name) > 2 and any(c.isalpha() for c in name):
                        try:
                            price = float(price_str)
                            # Filter bỏ giá quá nhỏ (< 100) - có thể là số lượng
                            if price >= 100:
                                items.append({
                                    'name': name,
                                    'quantity': 1,
                                    'unit_price': price,
                                    'total_price': price
                                })
                                item_found = True
                        except ValueError:
                            pass
            
            if not item_found:
                # Try special pattern (22.73 LITRE PUMP # 06, FUELSAVE 95)
                match = item_pattern_special.match(line)
                if match:
                    name = match.group(1).strip()
                    quantity_str = match.group(2) if match.group(2) else '1'
                    unit = match.group(3) if match.group(3) else ''
                    
                    # Tìm giá từ các dòng xung quanh
                    price = None
                    line_idx = lines.index(line) if line in lines else -1
                    if line_idx >= 0:
                        # Tìm trong 3 dòng tiếp theo
                        for idx in range(line_idx + 1, min(line_idx + 4, len(lines))):
                            next_line = lines[idx]
                            # Tìm pattern "RM 50.00" hoặc "50.00"
                            price_match = re.search(r'(?:RM|USD|EUR|VND|\$|₫)?\s*(\d+\.\d{2})', next_line, re.IGNORECASE)
                            if price_match:
                                try:
                                    price = float(price_match.group(1))
                                    if 10 <= price <= 10000:  # Giá hợp lý
                                        break
                                except:
                                    pass
                    
                    if len(name) > 2 and price:
                        quantity = float(quantity_str) if quantity_str else 1.0
                        items.append({
                            'name': f"{name} {quantity_str} {unit}".strip() if unit else name,
                            'quantity': quantity,
                            'unit_price': price / quantity if quantity > 0 else price,
                            'total_price': price
                        })
                        item_found = True
            
            if not item_found:
                # Try name + price pattern (FUELSAVE 95, RM 50.00)
                match = item_pattern_name_price.match(line)
                if match:
                    name = match.group(1).strip()
                    price_str = match.group(2)
                    
                    if len(name) > 2:
                        try:
                            price = float(price_str)
                            # Filter: giá hợp lý cho item (1 - 10000)
                            if 1 <= price <= 10000:
                                items.append({
                                    'name': name,
                                    'quantity': 1,
                                    'unit_price': price,
                                    'total_price': price
                                })
                                item_found = True
                        except ValueError:
                            pass
            
            if not item_found:
                # Try text + price pattern
                match = item_pattern_text_price.match(line)
                if match:
                    name = match.group(1).strip()
                    price_str = match.group(2).replace(',', '').replace('.', '')
                    
                    if len(name) > 2:
                        try:
                            price = float(price_str)
                            if price >= 100:  # Filter giá quá nhỏ
                                items.append({
                                    'name': name,
                                    'quantity': 1,
                                    'unit_price': price,
                                    'total_price': price
                                })
                        except ValueError:
                            pass
        
        return items
    
    def extract_all(self, ocr_text: str) -> Dict:
        """
        Trích xuất tất cả thông tin từ OCR text
        
        Args:
            ocr_text: Full OCR text output
            
        Returns:
            Dictionary chứa structured invoice data
        """
        # Split text thành lines
        lines = [line.strip() for line in ocr_text.split('\n') if line.strip()]
        
        # Extract từng field
        result = {
            'store_name': self.extract_store_name(lines),
            'address': self.extract_address(ocr_text, lines),
            'phone': self.extract_phone(ocr_text),
            'date': self.extract_date(ocr_text),
            'time': self.extract_time(ocr_text),
            'invoice_id': self.extract_invoice_id(ocr_text),
            'items': self.extract_items(lines),
            'total_amount': self.extract_total_amount(ocr_text, lines)
        }
        
        # Log extracted fields
        logger.info("Extracted invoice information:")
        for key, value in result.items():
            if value:
                logger.info(f"  {key}: {value}")
        
        return result
    
    def format_output(self, extracted_data: Dict, format_type: str = 'json') -> str:
        """
        Format output theo định dạng yêu cầu
        
        Args:
            extracted_data: Extracted data dict
            format_type: 'json' hoặc 'csv'
            
        Returns:
            Formatted string
        """
        if format_type == 'json':
            import json
            return json.dumps(extracted_data, ensure_ascii=False, indent=2)
            
        elif format_type == 'csv':
            # CSV format cho items
            csv_lines = ['Name,Quantity,Unit Price,Total Price']
            
            for item in extracted_data.get('items', []):
                csv_lines.append(
                    f"{item['name']},{item['quantity']},"
                    f"{item['unit_price']},{item['total_price']}"
                )
            
            return '\n'.join(csv_lines)
        
        else:
            raise ValueError(f"Unsupported format: {format_type}")


# Utility functions
def extract_from_text(ocr_text: str) -> Dict:
    """
    Convenience function để extract invoice info
    
    Args:
        ocr_text: OCR text output
        
    Returns:
        Extracted invoice data
    """
    extractor = InvoiceExtractor()
    return extractor.extract_all(ocr_text)


if __name__ == "__main__":
    # Test extraction
    
    # Sample OCR text (Vietnamese invoice)
    sample_text = """
    CỬA HÀNG CAFÉ SÀI GÒN
    Địa chỉ: 123 Nguyễn Huệ, Quận 1, TP.HCM
    ĐT: 0901234567
    
    HÓA ĐƠN BÁN HÀNG
    Số: HD001234
    Ngày: 24/10/2025
    Giờ: 14:30:00
    
    Cà phê đen         2    25,000    50,000
    Bánh mì thịt       1    20,000    20,000
    Nước cam           1    15,000    15,000
    
    Tổng cộng:                        85,000 VNĐ
    
    Cảm ơn quý khách!
    """
    
    # Extract
    extractor = InvoiceExtractor()
    result = extractor.extract_all(sample_text)
    
    # Print JSON
    print("\n=== Extracted Invoice Data (JSON) ===")
    print(extractor.format_output(result, 'json'))
    
    # Print CSV
    print("\n=== Items (CSV) ===")
    print(extractor.format_output(result, 'csv'))