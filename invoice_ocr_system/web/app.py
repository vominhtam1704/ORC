import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.main_pipeline import InvoiceOCRPipeline

DEFAULT_MODEL = "models/best_model.pth"
DEFAULT_ALPHABET = "config/alphabet.json"
DEVICE_OPTIONS = {
    "Auto": None,
    "CPU": "cpu",
    "CUDA": "cuda"
}


@st.cache_resource(show_spinner=False)
def load_pipeline(model_path: str, alphabet_path: str, device: str | None) -> InvoiceOCRPipeline:
    model_path = str(Path(model_path).resolve())
    alphabet_path = str(Path(alphabet_path).resolve())
    return InvoiceOCRPipeline(
        model_path=model_path,
        alphabet_path=alphabet_path,
        device=device
    )


def render_summary(result: dict) -> None:
    st.subheader("Thông tin hóa đơn")
    summary_cols = st.columns(3)
    summary_cols[0].write(f"**Cửa hàng:** {result.get('store_name') or '-'}")
    summary_cols[1].write(f"**Ngày:** {result.get('date') or '-'}")
    summary_cols[2].write(f"**Giờ:** {result.get('time') or '-'}")
    summary_cols = st.columns(3)
    summary_cols[0].write(f"**Điện thoại:** {result.get('phone') or '-'}")
    summary_cols[1].write(f"**Mã hóa đơn:** {result.get('invoice_id') or '-'}")
    summary_cols[2].write(f"**Tổng tiền:** {result.get('total_amount') or '-'}")
    address = result.get('address') or '-'
    st.markdown(f"**Địa chỉ:** {address}")


def render_items(result: dict) -> None:
    items = result.get('items') or []
    if not items:
        st.info("Không tìm thấy danh sách mặt hàng.")
        return
    st.subheader(f"Danh sách mặt hàng ({len(items)})")
    table = pd.DataFrame(items)
    st.dataframe(table, use_container_width=True)


def render_raw_text(result: dict) -> None:
    metadata = result.get('_metadata', {})
    raw_text = metadata.get('ocr_text', '').strip()
    st.subheader("Văn bản OCR")
    if raw_text:
        st.text_area("", raw_text, height=200)
    else:
        st.write("(Trống)")


def main() -> None:
    st.set_page_config(page_title="Invoice OCR Demo", layout="wide")
    st.title("Invoice OCR Demo")
    st.caption("Upload hóa đơn để kiểm tra mô hình CRNN đã fine-tune.")

    with st.sidebar:
        st.header("Cấu hình")
        model_path = st.text_input("Model checkpoint", DEFAULT_MODEL)
        alphabet_path = st.text_input("Alphabet", DEFAULT_ALPHABET)
        device_label = st.selectbox("Thiết bị", list(DEVICE_OPTIONS.keys()))
        device_value = DEVICE_OPTIONS[device_label]
        st.markdown("---")
        st.markdown("Sau khi đổi model/alphabet, tải lại ảnh để chạy inference.")

    uploaded_file = st.file_uploader("Chọn ảnh hóa đơn", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])

    if uploaded_file is None:
        st.info("Hãy tải lên một ảnh hóa đơn để bắt đầu.")
        return

    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception as exc:  # pragma: no cover
        st.error(f"Không thể đọc ảnh: {exc}")
        return

    st.subheader("Ảnh đầu vào")
    st.image(image, use_container_width=True)

    if not Path(model_path).exists():
        st.error(f"Không tìm thấy model: {model_path}")
        return
    if not Path(alphabet_path).exists():
        st.error(f"Không tìm thấy alphabet: {alphabet_path}")
        return

    if st.button("Chạy OCR", type="primary"):
        try:
            with st.spinner("Đang khởi tạo pipeline..."):
                pipeline = load_pipeline(model_path, alphabet_path, device_value)
        except Exception as exc:
            st.error(f"Không thể khởi tạo pipeline: {exc}")
            return

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix or ".png") as tmp:
                image.save(tmp.name)
                tmp_path = tmp.name

            with st.spinner("Đang nhận dạng..."):
                result = pipeline.process_invoice(tmp_path, output_format='dict')
        except Exception as exc:  # pragma: no cover
            st.error(f"Inference thất bại: {exc}")
            return
        finally:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)

        if result.get('error'):
            st.warning(result['error'])

        render_summary(result)
        render_items(result)
        render_raw_text(result)

        st.subheader("Kết quả JSON")
        result_json = json.dumps(result, ensure_ascii=False, indent=2)
        st.code(result_json, language="json")
        st.download_button(
            label="Tải file JSON",
            data=result_json.encode('utf-8'),
            file_name=f"{Path(uploaded_file.name).stem}_result.json",
            mime="application/json"
        )


if __name__ == "__main__":
    main()
