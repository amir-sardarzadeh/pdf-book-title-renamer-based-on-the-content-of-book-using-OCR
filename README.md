# PDF Book Title Renamer

Local Python tool that renames PDF files to clean book titles using PDF metadata, text-layer parsing, and OCR fallback.

## Suggested Repo Name

`pdf-book-title-renamer`

## Suggested Description

Rename PDFs to clean book titles using metadata + OCR, with strict filters to avoid noisy or author-heavy filenames.

## What It Does

- Scans a folder of PDFs.
- Tries title extraction from:
  - PDF metadata
  - text layer
  - OCR (Tesseract) fallback
- Cleans candidate titles and skips noisy results.
- Supports dry-run mode by default.

## Requirements

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- Tesseract OCR installed on your system (for OCR fallback)

The script already contains inline dependency metadata for `uv`:

- `pymupdf`
- `pillow`
- `pytesseract`

## Usage

From this folder:

```powershell
uv run .\OCCR.py .
```

Dry-run is default (no file is renamed).

Apply changes:

```powershell
uv run .\OCCR.py . --apply
```

## Python + pip (alternative)

```powershell
python -m pip install pymupdf pillow pytesseract
python .\OCCR.py .
python .\OCCR.py . --apply
```

## Common Options

```text
--min-conf      Minimum confidence to rename (default: 0.65)
--text-pages    Number of pages to read from text layer
--ocr-pages     Number of pages to OCR
--ocr-dpi       OCR render DPI
--tesseract-path  Full path to tesseract.exe if not in PATH
```

## Notes

- If a title looks noisy, incomplete, or author-heavy, the file is skipped.
- This is intentional to avoid bad renames.
- Review dry-run output before using `--apply`.
