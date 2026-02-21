# OCR comparison project

Compare **PaddleOCR**, **EasyOCR**, and **Tesseract OCR** on your test images.

## Setup

1. **Python**: Use Python 3.9+ (3.10 or 3.11 recommended).

2. **Tesseract**: Install Tesseract OCR on your system and ensure it is on `PATH`.
   - Windows: [Installer](https://github.com/UB-Mannheim/tesseract/wiki) — then add its `bin` folder to PATH, or set `pytesseract.pytesseract.tesseract_cmd` in the script if needed.

3. **Virtual environment** (recommended):

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Test images

The script looks for images in **`./images/`**.

Supported formats: `.png`, `.jpg`, `.jpeg`, `.tiff`, `.tif`, `.bmp`, `.webp`.

Place your test images in the `images` folder, then run the script.

## Output

Results are written under **`ocr_output/`**:

- `ocr_output/PaddleOCR/` — PaddleOCR text output
- `ocr_output/EasyOCR/` — EasyOCR text output  
- `ocr_output/Tesseract_OCR/` — Tesseract text output

Each engine gets one `.txt` file per image (e.g. `images_myimage_ocr.txt`), containing the extracted text.

## Run

```bash
python run_ocr_comparison.py
```

If no images are found, the script prints the folder it checked and exits. Add images to `./images/` and run again.

---

## run_paddleocr.py — PaddleOCR-only script

This script runs **PaddleOCR** on images and PDFs. It supports several modes and options.

### Default mode (no extra arguments)

- **Input:** files in **`./images/`**
- **Output:** one `.txt` file per image/PDF in **`ocr_output/PaddleOCR/`**  
  (PDFs produce one file per page, e.g. `stem_page_1_ocr.txt`, `stem_page_2_ocr.txt`, …)

```bash
python run_paddleocr.py
```

### Command-line options

| Option | Description |
|--------|-------------|
| **`--lang <code>`** | OCR language. Examples: `en`, `uk`, `ru`. Default: `en`. PP-OCRv5 supports 106 languages. Can be combined with any mode. |
| **`regression`** | Regression mode: scan **`OCR_Regression_Sorted/`** subdirs and write **`data_paddle.txt`** in each. See below. |
| **`--addtomain`** or **`addtomain`** | Add-to-main mode: take files from **`Additional_Images/`**, create new numbered dirs in **`OCR_Regression_Sorted/`**, copy files, run OCR, write **`data_paddle.txt`**. See below. |

**Environment variable:** `PADDLEOCR_LANG` — same as `--lang` (e.g. `set PADDLEOCR_LANG=uk` on Windows, `export PADDLEOCR_LANG=uk` on Linux/macOS).

### Regression mode (`regression`)

- Scans every subdirectory of **`OCR_Regression_Sorted/`** (e.g. `1`, `2`, … `193`).
- In each subdir that has supported files and **does not** already contain **`data_paddle.txt`**:
  - Runs PaddleOCR on all images and PDFs in that subdir.
  - Writes one **`data_paddle.txt`** with all results (multi-page PDFs: all pages in one block per file).
- Subdirs are processed in **numeric order** (1, 2, 3, …).  
- If **`data_paddle.txt`** already exists in a subdir, that subdir is **skipped** (no rescan).

```bash
python run_paddleocr.py regression
python run_paddleocr.py regression --lang uk
```

### Add-to-main mode (`--addtomain`)

- **Input:** images and PDFs in **`Additional_Images/`**.  
  If the folder does not exist, it is created and you are asked to add files and run again.
- For **each file**:
  1. Next free numeric ID is taken (e.g. after 193 → 194, 195, …).
  2. A new directory **`OCR_Regression_Sorted/<ID>/`** is created.
  3. The file is **copied** into that directory (same filename).
  4. PaddleOCR is run on the copied file.
  5. **`data_paddle.txt`** is written in that directory with the OCR result (for PDFs, all pages in one block).

```bash
python run_paddleocr.py --addtomain
python run_paddleocr.py --addtomain --lang uk
```

### Supported input formats (all modes)

- **Images:** `.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`, `.tiff`, `.tif`, `.gif`, `.pbm`, `.pgm`, `.ppm`, `.pcx`, `.tga`, `.eps`, `.psd`, `.psb`, `.jp2`, `.jpf`, `.jpx`, `.j2k`, `.jps`, `.mpo`, `.ico`, `.iff`, `.sct`
- **Documents:** `.pdf` (rendered to images per page, then OCR)
