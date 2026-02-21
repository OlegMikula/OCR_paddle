"""
Run PaddleOCR, EasyOCR, and Tesseract on images from ./images/ and write text to ocr_output/<engine>/.
"""
import os
import sys
from pathlib import Path

os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_use_dnnl"] = "0"
os.environ["TORCH_SHM_DISABLE"] = "1"

import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_ROOT / "images"
OUTPUT_BASE = PROJECT_ROOT / "ocr_output"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}  # incl. TIFF

_paddle_ocr_cache = None
_easyocr_reader_cache = None


def collect_images():
    if not INPUT_DIR.is_dir():
        return []
    return sorted(
        p for p in INPUT_DIR.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )


def run_tesseract(image_path: Path, _output_dir: Path) -> str:
    from PIL import Image
    img = Image.open(image_path)
    return pytesseract.image_to_string(img).strip()


def run_easyocr(image_path: Path, _output_dir: Path, reader=None) -> str:
    import easyocr
    global _easyocr_reader_cache
    if reader is None:
        if _easyocr_reader_cache == "failed":
            raise RuntimeError("EasyOCR failed to initialize earlier (e.g. shm.dll).")
        if _easyocr_reader_cache is None:
            try:
                _easyocr_reader_cache = easyocr.Reader(["en"], gpu=False)
            except Exception:
                _easyocr_reader_cache = "failed"
                raise
        reader = _easyocr_reader_cache
    return "\n".join(reader.readtext(str(image_path), detail=0)).strip()


def run_paddleocr(image_path: Path, _output_dir: Path, ocr=None) -> str:
    global _paddle_ocr_cache
    if _paddle_ocr_cache == "failed":
        raise RuntimeError("PaddleOCR failed to initialize earlier. Do not re-create.")
    from paddleocr import PaddleOCR
    if ocr is None:
        if _paddle_ocr_cache is None:
            try:
                _paddle_ocr_cache = PaddleOCR(use_textline_orientation=True, lang="en")
            except Exception:
                _paddle_ocr_cache = "failed"
                raise
        ocr = _paddle_ocr_cache
    result = ocr.predict(str(image_path))
    if not result:
        return ""
    first = result[0]
    rec_texts = first.get("rec_texts", []) if isinstance(first, dict) else getattr(first, "rec_texts", [])
    return "\n".join(rec_texts).strip() if rec_texts else ""


def save_result(output_dir: Path, image_stem: Path, source_folder: str, text: str, engine: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{source_folder}_{image_stem}_ocr.txt"
    out_path.write_text(text, encoding="utf-8")
    print(f"  [{engine}] -> {out_path.relative_to(PROJECT_ROOT)}")


def main():
    images = collect_images()
    if not images:
        print(f"No images in {INPUT_DIR}. Extensions: {', '.join(sorted(IMAGE_EXTENSIONS))}")
        sys.exit(1)

    print(f"Found {len(images)} image(s). Running PaddleOCR, EasyOCR, Tesseract...")
    try:
        import paddle
        paddle.set_flags({"FLAGS_use_mkldnn": False, "FLAGS_use_dnnl": False})
    except Exception:
        pass

    global _paddle_ocr_cache, _easyocr_reader_cache
    try:
        from paddleocr import PaddleOCR
        paddle_engine = PaddleOCR(use_textline_orientation=True, lang="en")
        _paddle_ocr_cache = paddle_engine
    except Exception as e:
        paddle_engine = None
        _paddle_ocr_cache = "failed"
        print(f"PaddleOCR init warning: {e}")
    try:
        import easyocr
        easyocr_reader = easyocr.Reader(["en"], gpu=False)
        _easyocr_reader_cache = easyocr_reader
    except Exception as e:
        easyocr_reader = None
        _easyocr_reader_cache = "failed"
        print(f"EasyOCR init warning: {e}")
        if "shm.dll" in str(e) or "WinError 127" in str(e):
            print("  Tip: https://aka.ms/vs/17/release/vc_redist.x64.exe")

    out_dirs = (OUTPUT_BASE / "PaddleOCR", OUTPUT_BASE / "EasyOCR", OUTPUT_BASE / "Tesseract_OCR")
    engines = [
        ("PaddleOCR", run_paddleocr, (paddle_engine,) if paddle_engine else ()),
        ("EasyOCR", run_easyocr, (easyocr_reader,) if easyocr_reader else ()),
        ("Tesseract_OCR", run_tesseract, ()),
    ]

    for image_path in images:
        folder_name = image_path.parent.name
        stem = image_path.stem
        print(f"\nProcessing: {image_path.relative_to(PROJECT_ROOT)}")
        for (engine_name, run_fn, extra), out_dir in zip(engines, out_dirs):
            try:
                text = run_fn(image_path, out_dir, *extra) if extra else run_fn(image_path, out_dir)
                save_result(out_dir, Path(stem), folder_name, text, engine_name)
            except Exception as e:
                print(f"  [{engine_name}] Error: {e}")
                err_text = f"# OCR failed: {e}\n"
                if "ConvertPirAttribute2RuntimeAttribute" in str(e) or "onednn" in str(e).lower():
                    err_text += "\n# Fix: pip install paddlepaddle==3.2.2\n"
                save_result(out_dir, Path(stem), folder_name, err_text, engine_name)

    print("\nDone. Results in ocr_output/<engine>/.")


if __name__ == "__main__":
    main()
