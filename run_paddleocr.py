"""
PaddleOCR-only script: processes images (PNG, JPG, TIFF, etc.) and PDFs from ./images/.
PDFs are split into page images, then each page is run through PaddleOCR.
Results are written to ocr_output/PaddleOCR/.

Mode "regression": scan OCR_Regression_Sorted/*, in each subdir with supported files
write data_paddle.txt (all files + all PDF pages in one file per dir).

Mode "--addtomain": scan Additional_Images; for each file create next ID dir in
OCR_Regression_Sorted, copy file there, run OCR, write data_paddle.txt.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_use_dnnl"] = "0"
os.environ["TORCH_SHM_DISABLE"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_ROOT / "images"
OUTPUT_BASE = PROJECT_ROOT / "ocr_output"
OUTPUT_DIR = OUTPUT_BASE / "PaddleOCR"
REGRESSION_DIR = PROJECT_ROOT / "OCR_Regression_Sorted"
REGRESSION_OUTPUT_NAME = "data_paddle.txt"
ADDITIONAL_IMAGES_DIR = PROJECT_ROOT / "Additional_Images"
# Language: set PADDLEOCR_LANG env (e.g. uk, ru, en) or use --lang uk. PP-OCRv5 supports 106 languages.
OCR_LANG = os.environ.get("PADDLEOCR_LANG", "en").strip().lower()
# PaddleOCR accept by path only these; others are loaded via PIL and passed as numpy array
PADDLEOCR_PATH_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".webp",
    ".tiff", ".tif",
    ".gif", ".pbm", ".pgm", ".ppm", ".pcx", ".tga",
    ".eps", ".psd", ".psb",
    ".jp2", ".jpf", ".jpx", ".j2k", ".jps",
    ".mpo", ".ico", ".iff", ".sct",
}
PDF_EXTENSIONS = {".pdf"}

_ocr_cache = None
_ocr_lang = None


def get_ocr(lang: str = None):
    """Return PaddleOCR instance for given language; set cache to 'failed' on error."""
    global _ocr_cache, _ocr_lang
    lang = (lang or OCR_LANG).strip().lower()
    if _ocr_cache == "failed":
        raise RuntimeError("PaddleOCR failed to initialize earlier. Do not re-create.")
    if _ocr_cache is not None and _ocr_lang == lang:
        return _ocr_cache
    from paddleocr import PaddleOCR
    try:
        _ocr_cache = PaddleOCR(use_textline_orientation=True, lang=lang)
        _ocr_lang = lang
    except Exception:
        _ocr_cache = "failed"
        raise
    return _ocr_cache


def collect_inputs(dir_path: Path = None):
    """Collect image and PDF paths from dir_path (default INPUT_DIR). Returns list of (path, 'image'|'pdf')."""
    d = dir_path if dir_path is not None else INPUT_DIR
    if not d.is_dir():
        return []
    out = []
    for p in sorted(d.iterdir()):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in IMAGE_EXTENSIONS:
            out.append((p, "image"))
        elif suf in PDF_EXTENSIONS:
            out.append((p, "pdf"))
    return out


def run_ocr_on_image(ocr, image_path: Path) -> str:
    """Run PaddleOCR on an image path; return extracted text."""
    suf = image_path.suffix.lower()
    if suf in PADDLEOCR_PATH_SUFFIXES:
        result = ocr.predict(str(image_path))
    else:
        from PIL import Image
        import numpy as np
        img = Image.open(image_path)
        if img.mode != "RGB":
            img = img.convert("RGB")
        arr = np.asarray(img)
        result = ocr.predict(arr)
    if not result:
        return ""
    first = result[0]
    rec_texts = first.get("rec_texts", []) if isinstance(first, dict) else getattr(first, "rec_texts", [])
    return "\n".join(rec_texts).strip() if rec_texts else ""


def save_result(stem: str, text: str):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{stem}_ocr.txt"
    out_path.write_text(text, encoding="utf-8")
    print(f"  -> {out_path.relative_to(PROJECT_ROOT)}")


def process_image(ocr, path: Path):
    stem = path.stem
    try:
        text = run_ocr_on_image(ocr, path)
        save_result(stem, text)
    except Exception as e:
        save_result(stem, f"# OCR failed: {e}\n")


def pdf_pages_to_images(pdf_path: Path, dpi: int = 200):
    """Yield (page_index_0based, temp_image_path) for each page."""
    import fitz
    doc = fitz.open(pdf_path)
    try:
        for i in range(len(doc)):
            page = doc[i]
            pix = page.get_pixmap(dpi=dpi)
            fd, path = tempfile.mkstemp(suffix=".png", prefix="paddleocr_")
            os.close(fd)
            pix.save(path)
            yield i, Path(path)
    finally:
        doc.close()


def process_pdf(ocr, path: Path):
    stem = path.stem
    for i, img_path in pdf_pages_to_images(path):
        page_stem = f"{stem}_page_{i + 1}"
        try:
            text = run_ocr_on_image(ocr, img_path)
            save_result(page_stem, text)
        except Exception as e:
            save_result(page_stem, f"# OCR failed: {e}\n")
        finally:
            try:
                img_path.unlink(missing_ok=True)
            except Exception:
                pass


def get_file_ocr_text(ocr, path: Path, kind: str) -> str:
    """Return full OCR text for one file. For PDF, all pages concatenated into one string."""
    if kind == "image":
        try:
            return run_ocr_on_image(ocr, path)
        except Exception as e:
            return f"# OCR failed: {e}"
    # PDF: all pages in one text
    parts = []
    for i, img_path in pdf_pages_to_images(path):
        try:
            text = run_ocr_on_image(ocr, img_path)
            if text.strip():
                parts.append(text)
        except Exception as e:
            parts.append(f"# Page {i + 1} OCR failed: {e}")
        finally:
            try:
                img_path.unlink(missing_ok=True)
            except Exception:
                pass
    return "\n\n".join(parts)


def _next_regression_id() -> int:
    """Return next numeric ID (max existing + 1) for OCR_Regression_Sorted subdirs."""
    if not REGRESSION_DIR.is_dir():
        return 1
    nums = [int(d.name) for d in REGRESSION_DIR.iterdir() if d.is_dir() and d.name.isdigit()]
    return max(nums, default=0) + 1


def run_add_to_main():
    """Scan Additional_Images; for each file create new ID dir, copy file, run OCR, write data_paddle.txt."""
    if not ADDITIONAL_IMAGES_DIR.is_dir():
        ADDITIONAL_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Created {ADDITIONAL_IMAGES_DIR.relative_to(PROJECT_ROOT)}. Add images/PDFs there and run again.")
        sys.exit(0)
    inputs = collect_inputs(ADDITIONAL_IMAGES_DIR)
    if not inputs:
        exts = ", ".join(sorted(IMAGE_EXTENSIONS | PDF_EXTENSIONS))
        print(f"No images or PDFs in {ADDITIONAL_IMAGES_DIR}. Supported: {exts}")
        sys.exit(1)
    try:
        import paddle
        paddle.set_flags({"FLAGS_use_mkldnn": False, "FLAGS_use_dnnl": False})
    except Exception:
        pass
    global _ocr_cache
    print(f"Language: {OCR_LANG}")
    try:
        ocr = get_ocr()
    except Exception as e:
        print(f"PaddleOCR init error: {e}")
        if "ConvertPirAttribute2RuntimeAttribute" in str(e) or "onednn" in str(e).lower():
            print("  Tip: pip install paddlepaddle==3.2.2")
        sys.exit(1)

    REGRESSION_DIR.mkdir(parents=True, exist_ok=True)
    next_id = _next_regression_id()
    for path, kind in inputs:
        new_dir = REGRESSION_DIR / str(next_id)
        new_dir.mkdir(parents=True, exist_ok=True)
        dest_file = new_dir / path.name
        shutil.copy2(path, dest_file)
        print(f"  {path.name} -> {new_dir.relative_to(PROJECT_ROOT)}/")
        text = get_file_ocr_text(ocr, dest_file, kind)
        out_path = new_dir / REGRESSION_OUTPUT_NAME
        out_path.write_text(f"=== {path.name} ===\n{text}", encoding="utf-8")
        print(f"  -> {out_path.relative_to(PROJECT_ROOT)}")
        next_id += 1
    print(f"\nDone. Added {len(inputs)} item(s) to OCR_Regression_Sorted (IDs {next_id - len(inputs)}–{next_id - 1}).")


def run_regression():
    """Scan OCR_Regression_Sorted subdirs; in each dir with supported files write data_paddle.txt."""
    if not REGRESSION_DIR.is_dir():
        print(f"Not a directory: {REGRESSION_DIR}")
        sys.exit(1)
    try:
        import paddle
        paddle.set_flags({"FLAGS_use_mkldnn": False, "FLAGS_use_dnnl": False})
    except Exception:
        pass
    global _ocr_cache
    try:
        ocr = get_ocr()
    except Exception as e:
        print(f"PaddleOCR init error: {e}")
        if "ConvertPirAttribute2RuntimeAttribute" in str(e) or "onednn" in str(e).lower():
            print("  Tip: pip install paddlepaddle==3.2.2")
        sys.exit(1)

    print(f"Language: {OCR_LANG}")
    def _subdir_sort_key(d: Path):
        name = d.name
        return (0, int(name)) if name.isdigit() else (1, name)
    subdirs = sorted(
        (d for d in REGRESSION_DIR.iterdir() if d.is_dir()),
        key=_subdir_sort_key,
    )
    written = 0
    for subdir in subdirs:
        if (subdir / REGRESSION_OUTPUT_NAME).exists():
            continue
        inputs = collect_inputs(subdir)
        if not inputs:
            continue
        print(f"\n{subdir.relative_to(PROJECT_ROOT)}")
        sections = []
        for path, kind in inputs:
            rel = path.relative_to(PROJECT_ROOT)
            print(f"  {rel} ({kind})")
            text = get_file_ocr_text(ocr, path, kind)
            sections.append(f"=== {path.name} ===\n{text}")
        out_path = subdir / REGRESSION_OUTPUT_NAME
        out_path.write_text("\n\n".join(sections), encoding="utf-8")
        print(f"  -> {out_path.relative_to(PROJECT_ROOT)}")
        written += 1
    print(f"\nDone. Wrote {REGRESSION_OUTPUT_NAME} into {written} directory(ies).")


def main():
    inputs = collect_inputs()
    if not inputs:
        exts = ", ".join(sorted(IMAGE_EXTENSIONS | PDF_EXTENSIONS))
        print(f"No images or PDFs in {INPUT_DIR}. Supported: {exts}")
        sys.exit(1)

    try:
        import paddle
        paddle.set_flags({"FLAGS_use_mkldnn": False, "FLAGS_use_dnnl": False})
    except Exception:
        pass

    global _ocr_cache
    print(f"Language: {OCR_LANG}")
    try:
        ocr = get_ocr()
    except Exception as e:
        print(f"PaddleOCR init error: {e}")
        if "ConvertPirAttribute2RuntimeAttribute" in str(e) or "onednn" in str(e).lower():
            print("  Tip: pip install paddlepaddle==3.2.2")
        sys.exit(1)

    for path, kind in inputs:
        print(f"\nProcessing: {path.relative_to(PROJECT_ROOT)} ({kind})")
        if kind == "image":
            process_image(ocr, path)
        else:
            process_pdf(ocr, path)

    print("\nDone. Results in ocr_output/PaddleOCR/.")


if __name__ == "__main__":
    args = sys.argv[1:]
    for i in range(len(args) - 1):
        if args[i] == "--lang":
            OCR_LANG = args[i + 1].strip().lower()
            break
    a = [x.strip().lower() for x in args]
    if "regression" in a:
        run_regression()
    elif "addtomain" in a or "--addtomain" in a:
        run_add_to_main()
    else:
        main()
