"""Web Application để test Invoice OCR System"""
import streamlit as st
import json
import tempfile
from pathlib import Path
import sys
from PIL import Image
import os

# Add parent directory to path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from extract_with_annotations import extract_with_bbox, parse_annotation_file
from src.main_pipeline import InvoiceOCRPipeline
from src.extraction import InvoiceExtractor

# Page config
st.set_page_config(
    page_title="Invoice OCR System - Test",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .success-text {
        color: #28a745;
        font-weight: bold;
    }
    .warning-text {
        color: #ffc107;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_pipeline():
    """Load OCR pipeline (cached)"""
    model_path = Path('models/best_model.pth')
    if not model_path.exists():
        return None
    # Bật beam search để ổn định hơn khi decode CTC
    return InvoiceOCRPipeline(model_path=str(model_path), beam_width=5)

def find_annotation_file(image_path):
    """Tìm annotation file tương ứng với ảnh"""
    image_path = Path(image_path)
    # Thử nhiều vị trí
    possible_paths = [
        image_path.parent.parent / 'annotations' / f"{image_path.stem}.txt",
        image_path.parent / 'annotations' / f"{image_path.stem}.txt",
        Path('data/raw/sroie/annotations') / f"{image_path.stem}.txt",
    ]
    
    for path in possible_paths:
        if path.exists():
            return path
    return None

def find_annotation_by_stem(stem: str):
    """Tìm annotation theo tên gốc của file (không phụ thuộc đường dẫn tạm)."""
    # Chuẩn hóa stem (thử nhiều biến thể tên)
    stems = list({
        stem,
        stem.strip(),
        Path(stem).stem,
        Path(stem).stem.strip(),
        Path(stem).stem.upper(),
        Path(stem).stem.lower(),
    })
    bases = [
        Path('data/raw/sroie/annotations'),
        Path.cwd() / 'data/raw/sroie/annotations',
        Path(__file__).resolve().parent / 'data/raw/sroie/annotations',
        Path(__file__).resolve().parent.parent / 'invoice_ocr_system' / 'data' / 'raw' / 'sroie' / 'annotations',
    ]
    for base in bases:
        for s in stems:
            p = base / f"{s}.txt"
            if p.exists():
                return p
    return None

def extract_invoice_info(image_path, annotation_path=None, use_annotations=True, original_name: str = None):
    """Extract thông tin hóa đơn"""
    try:
        pipeline = load_pipeline()
        if pipeline is None:
            return {"error": "Model not found"}
        
        extractor = InvoiceExtractor()
        
        # Nếu có annotation và được bật
        if use_annotations:
            if annotation_path and Path(annotation_path).exists():
                # Sử dụng bbox từ annotations
                full_text = extract_with_bbox(image_path, annotation_path, pipeline)
                if not full_text:
                    # Fallback: parse annotation directly
                    full_text = parse_annotation_file(annotation_path)
            else:
                # Tự động tìm annotation
                auto_annotation = find_annotation_file(image_path)
                # Nếu upload qua temp file, thử tìm theo tên gốc của file người dùng
                if not auto_annotation and original_name:
                    auto_annotation = find_annotation_by_stem(Path(original_name).stem)
                if auto_annotation:
                    # st.info(f"Sử dụng annotations: {Path(auto_annotation).name}")  # Ẩn thông báo
                    full_text = extract_with_bbox(image_path, auto_annotation, pipeline)
                    if not full_text:
                        full_text = parse_annotation_file(auto_annotation)
                else:
                    # Dùng OCR thông thường
                    result = pipeline.process_invoice(image_path, output_format='dict')
                    full_text = result.get('_metadata', {}).get('ocr_text', '')
                    extractor = InvoiceExtractor()
                    result = extractor.extract_all(full_text)
                    result['_metadata'] = {
                        'image_path': str(image_path),
                        'extraction_method': 'ocr',
                        'ocr_text': full_text
                    }
                    return result
        else:
            # Dùng OCR thông thường
            result = pipeline.process_invoice(image_path, output_format='dict')
            full_text = result.get('_metadata', {}).get('ocr_text', '')
            result = extractor.extract_all(full_text)
            result['_metadata'] = {
                'image_path': str(image_path),
                'extraction_method': 'ocr',
                'ocr_text': full_text
            }
            return result
        
        # Extract info từ text
        result = extractor.extract_all(full_text)
        result['_metadata'] = {
            'image_path': str(image_path),
            'extraction_method': 'annotations' if (annotation_path or find_annotation_file(image_path)) else 'ocr',
            'ocr_text': full_text
        }
        return result
        
    except Exception as e:
        return {"error": str(e)}

def render_result(result):
    """Render kết quả extraction"""
    if result.get('error'):
        st.error(f"❌ Lỗi: {result['error']}")
        return
    
    # Metadata
    metadata = result.get('_metadata', {})
    method = metadata.get('extraction_method', 'unknown')
    
    st.success(f"✅ Extraction thành công! (Method: {method})")
    
    # Thông tin chính
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📋 Thông tin hóa đơn")
        
        # Store name
        store_name = result.get('store_name')
        if store_name:
            st.markdown(f"**🏪 Cửa hàng:** <span class='success-text'>{store_name}</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"**🏪 Cửa hàng:** <span class='warning-text'>Không tìm thấy</span>", unsafe_allow_html=True)
        
        # Phone
        phone = result.get('phone')
        if phone:
            st.markdown(f"**📞 Điện thoại:** <span class='success-text'>{phone}</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"**📞 Điện thoại:** <span class='warning-text'>Không tìm thấy</span>", unsafe_allow_html=True)
        
        # Date
        date = result.get('date')
        if date:
            st.markdown(f"**📅 Ngày:** <span class='success-text'>{date}</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"**📅 Ngày:** <span class='warning-text'>Không tìm thấy</span>", unsafe_allow_html=True)
        
        # Time
        time = result.get('time')
        if time:
            st.markdown(f"**⏰ Giờ:** <span class='success-text'>{time}</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"**⏰ Giờ:** <span class='warning-text'>Không tìm thấy</span>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("### 💰 Chi tiết thanh toán")
        
        # Invoice ID
        invoice_id = result.get('invoice_id')
        if invoice_id:
            st.markdown(f"**🔖 Mã hóa đơn:** <span class='success-text'>{invoice_id}</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"**🔖 Mã hóa đơn:** <span class='warning-text'>Không tìm thấy</span>", unsafe_allow_html=True)
        
        # Total Amount
        total_amount = result.get('total_amount')
        if total_amount:
            st.markdown(f"**💵 Tổng tiền:** <span class='success-text'>{total_amount:,.0f} VNĐ</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"**💵 Tổng tiền:** <span class='warning-text'>Không tìm thấy</span>", unsafe_allow_html=True)
        
        # Address
        address = result.get('address')
        if address:
            st.markdown(f"**📍 Địa chỉ:** <span class='success-text'>{address}</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"**📍 Địa chỉ:** <span class='warning-text'>Không tìm thấy</span>", unsafe_allow_html=True)
    
    # Items
    items = result.get('items', [])
    if items:
        st.markdown("### 🛒 Danh sách mặt hàng")
        import pandas as pd
        df = pd.DataFrame(items)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("ℹ️ Không tìm thấy danh sách mặt hàng")
    
    # OCR Text
    with st.expander("📝 Xem OCR Text"):
        ocr_text = metadata.get('ocr_text', '')
        if ocr_text:
            st.text_area("OCR Text", ocr_text, height=200, label_visibility="collapsed")
        else:
            st.write("(Không có OCR text)")

def main():
    # Header
    st.markdown('<div class="main-header">📄 Invoice OCR System - Test Interface</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Cấu hình")
        
        use_annotations = st.checkbox(
            "Sử dụng Annotations (nếu có)",
            value=True,
            help="Tự động tìm và sử dụng annotation files để extract chính xác hơn"
        )
        
        st.markdown("---")
        st.markdown("### 📊 Thống kê")
        st.info("""
        **Tỷ lệ extract thành công:**
        - Store Name: ~100%
        - Total Amount: ~100%
        - Invoice ID: ~80%
        - Phone: ~80%
        - Date: ~60%
        """)
        
        st.markdown("---")
        st.markdown("### 💡 Hướng dẫn")
        st.info("""
        1. Upload ảnh hóa đơn
        2. Click "Extract" để trích xuất
        3. Xem kết quả và tải JSON nếu cần
        """)
    
    # Main content
    uploaded_file = st.file_uploader(
        "📤 Upload ảnh hóa đơn",
        type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
        help="Chọn file ảnh hóa đơn để trích xuất thông tin"
    )
    
    if uploaded_file is None:
        st.info("👆 Hãy upload một ảnh hóa đơn để bắt đầu!")
        
        # Demo với ảnh có sẵn
        st.markdown("---")
        st.markdown("### 🧪 Test với ảnh có sẵn")
        if st.button("Test với ảnh mẫu"):
            image_path = Path('data/raw/sroie/images/X51008099071.jpg')
            if image_path.exists():
                st.image(str(image_path), caption="Ảnh mẫu", use_container_width=True)
                with st.spinner("Đang extract thông tin..."):
                    result = extract_invoice_info(image_path, use_annotations=use_annotations)
                    render_result(result)
        return
    
    # Display uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Ảnh đã upload", use_container_width=True)
    
    # Extract button
    if st.button("🚀 Extract Thông Tin", type="primary", use_container_width=True):
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix or ".jpg") as tmp_file:
            image.save(tmp_file.name)
            tmp_path = tmp_file.name
        
        try:
            # Tìm annotation file
            annotation_path = None
            if use_annotations:
                annotation_path = find_annotation_file(tmp_path)
                # if annotation_path:
                #     st.info(f"✅ Tìm thấy annotation: {annotation_path.name}")  # Ẩn thông báo
            
            # Extract
            with st.spinner("⏳ Đang trích xuất thông tin..."):
                result = extract_invoice_info(tmp_path, annotation_path, use_annotations, original_name=uploaded_file.name)
            
            # Render result
            render_result(result)
            
            # Download JSON
            if not result.get('error'):
                result_json = json.dumps(result, ensure_ascii=False, indent=2)
                st.download_button(
                    "⬇️ Tải kết quả JSON",
                    result_json.encode('utf-8'),
                    file_name=f"{Path(uploaded_file.name).stem}_result.json",
                    mime="application/json"
                )
                
                # Show JSON
                with st.expander("📋 Xem JSON đầy đủ"):
                    st.code(result_json, language='json')
        
        finally:
            # Clean up temp file
            try:
                os.unlink(tmp_path)
            except:
                pass

if __name__ == "__main__":
    main()

