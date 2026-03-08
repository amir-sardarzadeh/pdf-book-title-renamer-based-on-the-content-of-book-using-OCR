# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "pymupdf",
#   "pillow",
#   "pytesseract",
# ]
# ///

from __future__ import annotations

import argparse
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List

try:
    import fitz  # PyMuPDF
except ModuleNotFoundError:
    try:
        import pymupdf as fitz  # Newer PyMuPDF namespace
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "PyMuPDF is not installed in this Python environment.\n"
            "Install it with the same interpreter used to run this script:\n"
            "  python -m pip install pymupdf"
        ) from exc
from PIL import Image
import pytesseract


# -----------------------------
# Utilities
# -----------------------------
BAD_CONTAINS = [
    "table of contents", "contents", "preface", "copyright", "all rights reserved",
    "isbn", "issn", "doi", "springer", "elsevier", "ieee", "arxiv",
    "proceedings", "journal", "conference", "accepted", "received",
    "published online", "author", "abstract", "book intends", "this book"
]
AUTHOR_ROLE_WORDS = {"author", "authors", "editor", "editors", "edited"}
TITLE_KEYWORDS = {
    "learning", "deep", "reinforcement", "federated", "machine", "intelligence",
    "signal", "signals", "processing", "communications", "communication", "wireless",
    "systems", "system", "theory", "methods", "applications", "guide", "handbook",
    "fundamentals", "foundations", "introduction", "principles", "algorithms",
    "algorithm", "practice", "analysis", "design", "control", "python", "statistics",
    "quantum", "language", "speech", "network", "networks", "models", "overview",
    "art", "intelligent", "beam", "robotics", "industrial", "decision", "optimization",
    "computational", "physics", "multiagent", "objective", "photonics", "large",
    "trustworthy", "wireless", "edge", "proofs", "book",
}
TITLE_CONNECTORS = {"of", "for", "and", "to", "in", "with", "from", "on", "via", "using"}
ALLOWED_SHORT_TOKENS = {"ai", "ml", "rl", "dl", "nlp", "cv", "rf", "3d", "5g"}
NON_NAME_WORDS = {"the", "a", "an", "this", "that", "first", "second", "third", "edition"}
BAD_EXACT_TITLES = {"untitled", "document", "book print", "book-print", "pftb dvi", "unknown"}


def _word_tokens(s: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9']+", s)


def count_probable_name_pairs(s: str) -> int:
    words = [w.strip(".,:;()[]{}") for w in s.split() if w.strip(".,:;()[]{}")]
    pairs = 0
    for i in range(len(words) - 1):
        if is_probable_name_word(words[i]) and is_probable_name_word(words[i + 1]):
            pairs += 1
    return pairs

def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u00ad", "")  # soft hyphen
    s = re.sub(r"\s+", " ", s).strip()
    return s

def normalize_title_text(s: str) -> str:
    s = clean_text(s)
    s = s.replace("—", "-").replace("–", "-")
    # Keep only filesystem-safe, title-like characters.
    s = re.sub(r"[^A-Za-z0-9&'().,:;/+\- ]", " ", s)
    s = re.sub(r"\s*[/|]\s*", " ", s)
    s = re.sub(r"-{2,}", "-", s)
    s = re.sub(r"[,:;]{2,}", ", ", s)
    s = re.sub(r"\s+", " ", s).strip(" .,:;-")
    return s


def title_cue_score(s: str) -> int:
    words = [w.lower() for w in _word_tokens(s)]
    if not words:
        return -99
    raw = [w.strip(".,:;()[]{}") for w in s.split() if w.strip(".,:;()[]{}")]

    def _name_like(token: str) -> bool:
        if not re.fullmatch(r"[A-Z][a-z]{1,24}(?:[-'][A-Z]?[a-z]{1,24})?", token):
            return False
        low = token.lower()
        if low in NON_NAME_WORDS or low in TITLE_KEYWORDS or low in TITLE_CONNECTORS:
            return False
        return True

    name_pair_penalty = 0
    for i in range(len(raw) - 1):
        if _name_like(raw[i]) and _name_like(raw[i + 1]):
            name_pair_penalty += 1

    return (
        2 * sum(1 for w in words if w in TITLE_KEYWORDS)
        + sum(1 for w in words if w in TITLE_CONNECTORS)
        - 2 * sum(1 for w in words if w in AUTHOR_ROLE_WORDS)
        - 3 * name_pair_penalty
        - sum(1 for w in words if len(w) == 1 and w not in {"a", "i"})
    )


def is_probable_name_word(token: str) -> bool:
    w = token.strip(".,:;()[]{}")
    if not re.fullmatch(r"[A-Z][a-z]{1,24}(?:[-'][A-Z]?[a-z]{1,24})?", w):
        return False
    if w.lower() in NON_NAME_WORDS:
        return False
    if w.lower() in TITLE_KEYWORDS or w.lower() in TITLE_CONNECTORS:
        return False
    return True


def remove_leading_author_names(title: str) -> str:
    words = title.split()
    if len(words) < 4:
        return title

    idx = 0
    removed_chunks = 0
    has_early_delimiter = bool(re.search(r"[-,;/|]", title[:60]))
    while idx + 1 < len(words):
        if not (is_probable_name_word(words[idx]) and is_probable_name_word(words[idx + 1])):
            break
        tail = words[idx + 2 :]
        if len(tail) < 2:
            break
        tail_text = " ".join(tail)
        keyword_hits = sum(1 for w in _word_tokens(tail_text) if w.lower() in TITLE_KEYWORDS)
        if title_cue_score(tail_text) < 2:
            break
        # A single removed name pair is risky. Require stronger evidence.
        if removed_chunks == 0 and not has_early_delimiter and keyword_hits < 2:
            break
        idx += 2
        removed_chunks += 1
        while idx < len(words) and re.fullmatch(r"[-,;/|]+", words[idx]):
            idx += 1

    if removed_chunks == 0:
        return title

    trimmed = " ".join(words[idx:]).strip()
    if removed_chunks == 1 and not has_early_delimiter:
        # Avoid over-trimming normal title openings like "The Art ...",
        # unless the tail is strongly title-keyword heavy.
        tail_keywords = sum(1 for w in _word_tokens(trimmed) if w.lower() in TITLE_KEYWORDS)
        if tail_keywords < 2:
            return title
    return trimmed


def remove_midstream_author_prefix(title: str) -> str:
    words = title.split()
    if len(words) < 6:
        return title

    best = title
    best_score = title_cue_score(title)
    best_density = best_score / max(1, len(_word_tokens(title)))
    for i in range(1, len(words) - 3):
        if not (is_probable_name_word(words[i]) and is_probable_name_word(words[i + 1])):
            continue
        tail = " ".join(words[i + 2 :]).strip()
        if len(_word_tokens(tail)) < 3:
            continue
        tail_keywords = sum(1 for w in _word_tokens(tail) if w.lower() in TITLE_KEYWORDS)
        if tail_keywords < 2:
            continue
        score = title_cue_score(tail)
        density = score / max(1, len(_word_tokens(tail)))
        if score > best_score + 1 or density > best_density + 0.2:
            best = tail
            best_score = score
            best_density = density
    return best


def remove_trailing_author_names(title: str) -> str:
    words = title.split()
    if len(words) < 5:
        return title

    idx = len(words)
    removed = 0
    while idx >= 2 and is_probable_name_word(words[idx - 2]) and is_probable_name_word(words[idx - 1]):
        idx -= 2
        removed += 2

    if removed < 2:
        return title

    while idx > 0 and is_probable_name_word(words[idx - 1]):
        idx -= 1
        removed += 1

    head = " ".join(words[:idx]).strip()
    if not head:
        return title
    if title_cue_score(head) < 1:
        return title
    return head


def strip_role_sections(title: str) -> str:
    t = title
    for pat in [r"\bedited by\b", r"\beditors?\b", r"\bauthors?\b"]:
        low = t.lower()
        m = re.search(pat, low)
        if not m:
            continue
        left = t[:m.start()].strip(" -,:;")
        right = t[m.end():].strip(" -,:;")
        if left and right:
            t = right if title_cue_score(right) >= title_cue_score(left) else left
        elif right:
            t = right
        elif left:
            t = left

    # "Title by Name" -> keep left if right side looks like names.
    low = t.lower()
    m = re.search(r"\bby\b", low)
    if m:
        left = t[:m.start()].strip(" -,:;")
        right = t[m.end():].strip(" -,:;")
        right_words = [w for w in right.split() if w]
        if left and right_words:
            name_like = sum(1 for w in right_words if is_probable_name_word(w))
            if name_like >= max(2, len(right_words) - 1):
                t = left

    return t


def postprocess_title(title: str) -> str:
    t = normalize_title_text(title)
    if not t:
        return t
    t = strip_role_sections(t)
    t = remove_leading_author_names(t)
    t = remove_midstream_author_prefix(t)
    t = remove_trailing_author_names(t)
    t = normalize_title_text(t)
    if re.search(r"\b\d{1,4}$", t) and len(_word_tokens(t)) >= 4:
        t = re.sub(r"\s+\d{1,4}$", "", t).strip()
    return t


def looks_bad_title(s: str) -> bool:
    if not s:
        return True
    t = postprocess_title(s)
    if len(t) < 6 or len(t) > 170:
        return True

    words = _word_tokens(t)
    if len(words) < 2:
        return True
    low = t.lower()
    normalized_low = " ".join(w.lower() for w in _word_tokens(low))

    if low in BAD_EXACT_TITLES or normalized_low in BAD_EXACT_TITLES:
        return True
    if re.search(r"\.(dvi|tex|ps|doc|docx)$", low):
        return True
    if any(b in low for b in BAD_CONTAINS):
        return True
    if t and t[0].islower():
        return True
    if words[0].lower() in TITLE_CONNECTORS:
        return True
    if words[-1].lower() in TITLE_CONNECTORS:
        return True
    if any(w.isdigit() for w in words) and is_probable_name_word(words[-1]):
        return True
    if re.search(r"\b[A-Z][a-z]{2,}\s+[A-Z]\.\s+[A-Z][a-z]{2,}\b", t):
        return True
    if sum(ch.isalpha() for ch in t) < 5:
        return True
    # too numeric
    if sum(ch.isdigit() for ch in t) > max(8, len(t) * 0.22):
        return True
    # too much punctuation / symbol noise
    allowed_punct = "&'().,:;-/+"
    bad_symbols = sum(1 for ch in t if not (ch.isalnum() or ch.isspace() or ch in allowed_punct))
    if bad_symbols > max(1, int(len(t) * 0.04)):
        return True
    punct_count = sum(1 for ch in t if ch in allowed_punct)
    if punct_count > len(t) * 0.18:
        return True
    # OCR junk often has many isolated one-letter tokens.
    single = sum(1 for w in words if len(w) == 1 and w.lower() not in {"a", "i"})
    if len(words) >= 6 and single / len(words) > 0.2:
        return True
    # Reject sentence-like lines from prefaces/blurbs.
    sentence_verbs = {
        "is", "are", "was", "were", "intends", "presents", "provides",
        "contains", "introduces", "implement", "develop", "using",
    }
    if len(words) > 10 and any(w.lower() in sentence_verbs for w in words):
        return True
    name_pairs = count_probable_name_pairs(t)
    if name_pairs >= 2:
        return True
    if name_pairs == 1 and len(words) <= 8 and title_cue_score(t) <= 8:
        return True
    if title_cue_score(t) < 0:
        return True
    return False


def sanitize_filename(name: str, max_len: int = 120) -> str:
    name = postprocess_title(name)
    name = re.sub(r'[\\/:*?"<>|]', " ", name)  # Windows-illegal
    name = re.sub(r"\s+", " ", name).strip(" .")

    toks = []
    for tok in name.split():
        low = tok.lower()
        if len(tok) > 1 or low in ALLOWED_SHORT_TOKENS:
            toks.append(tok)
    if toks:
        name = " ".join(toks)

    name = name.strip(" .")
    if not name:
        name = "untitled"
    if len(name) > max_len:
        name = name[:max_len].rstrip(" .")
    return name

def next_available_path(target: Path) -> Path:
    if not target.exists():
        return target
    stem, suffix = target.stem, target.suffix
    for k in range(2, 10_000):
        cand = target.with_name(f"{stem} ({k}){suffix}")
        if not cand.exists():
            return cand
    raise RuntimeError(f"Too many duplicates for: {target.name}")

def looks_like_author_line(ln: str) -> bool:
    s = clean_text(ln)
    low = s.lower()

    # obvious non-title patterns
    if "@" in s:
        return True
    if any(k in low for k in ["university", "institute", "department", "laboratory", "lab", "email"]):
        return True

    # typical author list: commas and/or "and" with many capitalized words, no digits
    commas = s.count(",")
    has_and = " and " in low
    if commas == 0 and not has_and:
        return False

    if any(ch.isdigit() for ch in s):
        return False

    words = [w for w in re.split(r"\s+", s) if w]
    if len(words) < 2 or len(words) > 20:
        return False

    cap_words = sum(1 for w in words if w[:1].isupper())
    if cap_words / max(1, len(words)) >= 0.6:
        return True

    # lots of commas is usually names
    if commas >= 2:
        return True

    return False

# -----------------------------
# Title heuristics (works for text layer or OCR text)
# -----------------------------
def infer_title_from_lines(lines: List[str]) -> Tuple[Optional[str], float]:
    """
    Given ordered lines (top-to-bottom-ish), pick a likely title.
    Returns (title, confidence 0..1).
    """
    # normalize and filter empties
    L = [clean_text(x) for x in lines if clean_text(x)]
    if not L:
        return None, 0.0

    # drop obvious header/footer style lines
    filtered = []
    for ln in L[:80]:
        low = ln.lower()
        if any(b in low for b in ["http://", "https://", "www."]):
            continue
        if "@" in ln:
            continue
        # skip lines that look like page numbers
        if re.fullmatch(r"\d{1,4}", ln):
            continue
        filtered.append(ln)

    if not filtered:
        return None, 0.0

    # Candidate blocks from top-of-page lines.
    # Keep blocks short to avoid swallowing author lists and metadata paragraphs.
    best = None
    best_score = -1.0

    for start in range(min(12, len(filtered))):
        block = []
        for i in range(start, min(start + 4, len(filtered))):
            ln = filtered[i]
            low = ln.lower()

            # Avoid blocks that are likely author-only lines.
            if looks_like_author_line(ln):
                if block:
                    break
                continue

            if any(k in low for k in ["abstract", "keywords", "introduction"]):
                break

            # Avoid purely affiliation lines
            if re.search(r"\buniversity\b|\binstitute\b|\bdepartment\b", low) and len(block) >= 1:
                break

            block.append(ln)
            candidate = postprocess_title(" ".join(block))

            if looks_bad_title(candidate):
                continue
            if looks_like_author_line(candidate):
                continue
            if re.search(r"\b(editors?|edited|authors?)\b", candidate.lower()):
                continue

            words = _word_tokens(candidate)
            word_count = len(words)
            if word_count > 18:
                continue

            # scoring: prefer earlier, concise, title-like candidates.
            letters = sum(ch.isalpha() for ch in candidate)
            length = len(candidate)
            early_bonus = max(0, 10 - start)
            keyword_bonus = sum(1 for w in words if w.lower() in TITLE_KEYWORDS)
            connector_bonus = sum(1 for w in words if w.lower() in TITLE_CONNECTORS)
            block_penalty = max(0, len(block) - 2) * 1.8
            word_penalty = max(0, word_count - 14) * 1.3
            score = (
                0.045 * letters
                - 0.035 * abs(length - 70)
                + 0.9 * early_bonus
                + 0.8 * min(4, keyword_bonus)
                + 0.35 * min(3, connector_bonus)
                - block_penalty
                - word_penalty
            )

            if score > best_score:
                best_score = score
                best = candidate

    if not best:
        return None, 0.0

    # map score to confidence (rough but useful)
    conf = 1 / (1 + pow(2.71828, -(best_score - 6.0) / 6.0))
    conf = float(max(0.0, min(1.0, conf)))
    return best, conf


# -----------------------------
# Text-layer extraction (cheap)
# -----------------------------
def extract_lines_from_text_layer(pdf_path: Path, max_pages: int = 2) -> Tuple[List[str], bool]:
    """
    Returns (lines, has_sufficient_text).
    has_sufficient_text is True if text layer looks non-empty.
    """
    lines: List[str] = []
    total_chars = 0

    with fitz.open(str(pdf_path)) as doc:
        for pno in range(min(max_pages, doc.page_count)):
            txt = doc.load_page(pno).get_text("text") or ""
            total_chars += len(txt)
            for ln in txt.splitlines():
                ln = ln.strip()
                if ln:
                    lines.append(ln)

    # If there are very few chars, it's probably scanned (or protected)
    has_text = total_chars >= 250
    return lines, has_text


def extract_title_from_metadata(pdf_path: Path) -> Optional[str]:
    try:
        with fitz.open(str(pdf_path)) as doc:
            meta = doc.metadata or {}
            t = postprocess_title(meta.get("title") or "")
            if t and not looks_bad_title(t) and len(_word_tokens(t)) >= 2:
                return t
    except Exception:
        pass
    return None


# -----------------------------
# OCR fallback (local)
# -----------------------------
def ocr_first_pages(pdf_path: Path, pages: int = 1, dpi: int = 400) -> List[str]:
    """
    OCR first N pages by rendering with PyMuPDF (no poppler needed).
    """
    lines: List[str] = []
    zoom = dpi / 72.0  # 72 dpi is PDF base
    mat = fitz.Matrix(zoom, zoom)

    with fitz.open(str(pdf_path)) as doc:
        for pno in range(min(pages, doc.page_count)):
            page = doc.load_page(pno)
            pix = page.get_pixmap(matrix=mat, alpha=False)

            mode = "RGB" if pix.n >= 3 else "L"
            img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)

            # Tesseract OCR: English by default; change lang if needed.
            text = pytesseract.image_to_string(img, lang="eng") or ""
            for ln in text.splitlines():
                ln = ln.strip()
                if ln:
                    lines.append(ln)

    return lines


@dataclass
class TitleResult:
    title: Optional[str]
    confidence: float
    method: str  # metadata | text_layer | ocr | none


class PDFTitleExtractor:
    def __init__(self, ocr_pages: int = 1, text_pages: int = 2, ocr_dpi: int = 300):
        self.ocr_pages = ocr_pages
        self.text_pages = text_pages
        self.ocr_dpi = ocr_dpi

    def extract(self, pdf_path: Path) -> TitleResult:
        # 0) Metadata (fastest)
        tmeta = extract_title_from_metadata(pdf_path)
        if tmeta:
            return TitleResult(tmeta, 0.85, "metadata")

        # 1) Text layer
        lines, has_text = extract_lines_from_text_layer(pdf_path, max_pages=self.text_pages)
        if has_text:
            title, conf = infer_title_from_lines(lines)
            if title and conf >= 0.60:
                return TitleResult(title, conf, "text_layer")
            # If text exists but title is still uncertain, we can still try OCR on page 1
            # because some PDFs have messy extracted text.

        # 2) OCR fallback
        ocr_lines = ocr_first_pages(pdf_path, pages=self.ocr_pages, dpi=self.ocr_dpi)
        title, conf = infer_title_from_lines(ocr_lines)
        if title and conf >= 0.72 and not looks_bad_title(title):
            # OCR is noisier; use a stricter threshold.
            return TitleResult(title, conf, "ocr")

        return TitleResult(None, 0.0, "none")


def rename_pdfs_in_folder(folder: Path, dry_run: bool, min_conf: float, extractor: PDFTitleExtractor) -> None:
    pdfs = sorted(folder.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in: {folder}")
        return

    for pdf in pdfs:
        res = extractor.extract(pdf)
        if not res.title or res.confidence < min_conf:
            print(f"[SKIP] {pdf.name}  (method={res.method}, conf={res.confidence:.2f})")
            continue

        new_base = sanitize_filename(res.title)
        if looks_bad_title(new_base) or new_base == "untitled":
            print(f"[SKIP] {pdf.name}  (method={res.method}, conf={res.confidence:.2f}, reason=noisy title)")
            continue

        target = next_available_path(pdf.with_name(new_base + ".pdf"))

        if dry_run:
            print(f"[DRY]  {pdf.name}  ->  {target.name}  (method={res.method}, conf={res.confidence:.2f})")
        else:
            pdf.rename(target)
            print(f"[OK]   {pdf.name}  ->  {target.name}  (method={res.method}, conf={res.confidence:.2f})")


def main():
    ap = argparse.ArgumentParser(description="Hybrid local PDF renamer: text-layer first, OCR fallback.")
    ap.add_argument("folder", type=Path, help="Folder containing PDFs")
    ap.add_argument("--apply", action="store_true", help="Actually rename (default: dry run)")
    ap.add_argument("--min-conf", type=float, default=0.65, help="Minimum confidence to rename")
    ap.add_argument("--text-pages", type=int, default=2, help="How many pages to scan for text-layer extraction")
    ap.add_argument("--ocr-pages", type=int, default=1, help="How many pages to OCR if needed")
    ap.add_argument("--ocr-dpi", type=int, default=300, help="OCR render DPI (higher=better, slower)")
    ap.add_argument("--tesseract-path", type=str, default="", help="If tesseract isn't in PATH, set full path to tesseract.exe")
    args = ap.parse_args()

    if args.tesseract_path:
        pytesseract.pytesseract.tesseract_cmd = args.tesseract_path

    folder = args.folder.expanduser().resolve()
    if not folder.is_dir():
        raise SystemExit(f"Not a directory: {folder}")

    extractor = PDFTitleExtractor(
        ocr_pages=args.ocr_pages,
        text_pages=args.text_pages,
        ocr_dpi=args.ocr_dpi
    )

    rename_pdfs_in_folder(folder, dry_run=not args.apply, min_conf=args.min_conf, extractor=extractor)


if __name__ == "__main__":
    main()
