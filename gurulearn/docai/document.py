"""
Read any document into pages of positioned words.

Digital PDFs keep their text layer (no OCR, so it is exact). Scanned PDFs,
photos and screenshots go through a small CPU OCR model (RapidOCR, ONNX)
or Tesseract when that is what is installed. Every word keeps its box on
the page, so the extractor can use the layout ("value to the right of the
label", "value under the label", table columns).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
TEXT_EXTENSIONS = {".txt", ".md", ".text", ".html", ".htm", ".eml"}
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | TEXT_EXTENSIONS | {".pdf", ".docx"}


@dataclass
class Word:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    conf: float = 1.0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def h(self) -> float:
        return max(self.y1 - self.y0, 1e-6)


@dataclass
class Line:
    words: list[Word]
    page: int = 1
    index: int = 0

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def x0(self) -> float:
        return min(w.x0 for w in self.words)

    @property
    def x1(self) -> float:
        return max(w.x1 for w in self.words)

    @property
    def y0(self) -> float:
        return min(w.y0 for w in self.words)

    @property
    def y1(self) -> float:
        return max(w.y1 for w in self.words)

    @property
    def conf(self) -> float:
        return min((w.conf for w in self.words), default=1.0)

    def segments(self, gap: float | None = None) -> list[Line]:
        """Split the line where words are far apart (separate columns)."""
        if len(self.words) < 2:
            return [self]
        heights = sorted(w.h for w in self.words)
        gap = gap if gap is not None else 1.6 * heights[len(heights) // 2]
        out, cur = [], [self.words[0]]
        for prev, w in zip(self.words, self.words[1:]):
            if w.x0 - prev.x1 > gap:
                out.append(Line(cur, self.page, self.index))
                cur = []
            cur.append(w)
        out.append(Line(cur, self.page, self.index))
        return out


@dataclass
class Page:
    number: int
    width: float
    height: float
    words: list[Word] = field(default_factory=list)
    ocr: bool = False
    _lines: list[Line] | None = field(default=None, repr=False)

    @property
    def lines(self) -> list[Line]:
        if self._lines is None:
            self._lines = group_lines(self.words, self.number)
        return self._lines

    @property
    def text(self) -> str:
        return "\n".join(layout_text(ln) for ln in self.lines)


@dataclass
class Document:
    """A read document: its pages, words and lines, with where they came from."""

    source: str
    pages: list[Page]
    kind: str = "pdf"

    @property
    def lines(self) -> list[Line]:
        out = []
        for p in self.pages:
            out.extend(p.lines)
        return out

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)

    @property
    def ocr_used(self) -> bool:
        return any(p.ocr for p in self.pages)

    @property
    def ocr_confidence(self) -> float:
        confs = [w.conf for p in self.pages if p.ocr for w in p.words]
        return float(sum(confs) / len(confs)) if confs else 1.0

    def __repr__(self) -> str:
        how = "OCR" if self.ocr_used else "text layer"
        return f"Document({Path(self.source).name!r}, pages={len(self.pages)}, via {how})"


# --------------------------------------------------------------------------- layout

def group_lines(words: list[Word], page: int = 1) -> list[Line]:
    """Group words into reading-order lines using vertical overlap."""
    if not words:
        return []
    ws = sorted(words, key=lambda w: (w.cy, w.x0))
    rows: list[list[Word]] = []
    for w in ws:
        placed = False
        for row in reversed(rows[-3:]):
            ref_y0 = sum(r.y0 for r in row) / len(row)
            ref_y1 = sum(r.y1 for r in row) / len(row)
            overlap = min(ref_y1, w.y1) - max(ref_y0, w.y0)
            if overlap > 0.5 * min(ref_y1 - ref_y0, w.h):
                row.append(w)
                placed = True
                break
        if not placed:
            rows.append([w])
    lines = []
    for i, row in enumerate(sorted(rows, key=lambda r: sum(w.cy for w in r) / len(r))):
        lines.append(Line(sorted(row, key=lambda w: w.x0), page, i))
    return lines


def layout_text(line: Line) -> str:
    """Line text with wide gaps shown as '   ' so columns stay apart."""
    return "   ".join(seg.text for seg in line.segments())


# --------------------------------------------------------------------------- OCR

class OCREngine:
    """Small CPU OCR. ``engine``: "auto", "rapidocr", "tesseract" or a callable.

    A callable gets an RGB numpy image and returns a list of
    ``(box, text, confidence)`` with ``box`` = 4 corner points or (x0, y0, x1, y1).
    """

    def __init__(self, engine: Any = "auto", lang: str = "en"):
        self.lang = lang
        self.name = engine if isinstance(engine, str) else getattr(engine, "__name__", "custom")
        self._fn = engine if callable(engine) else None
        self._rapid = None
        if self._fn is None:
            self._setup(engine)

    def _setup(self, engine: str) -> None:
        errors = []
        if engine in ("auto", "rapidocr", "rapid"):
            # rapidocr >= 3 (PP-OCRv5/v6 models, word boxes) first, then the older package
            for mod in ("rapidocr", "rapidocr_onnxruntime"):
                try:
                    import logging

                    logging.getLogger("RapidOCR").setLevel(logging.ERROR)
                    m = __import__(mod)
                    self._rapid = m.RapidOCR()
                    self._rapid_v3 = mod == "rapidocr"
                    logging.getLogger("RapidOCR").setLevel(logging.ERROR)
                    self.name = mod
                    return
                except Exception as e:  # noqa: BLE001 - broken installs raise anything
                    errors.append(f"{mod}: {e}")
        if engine in ("auto", "tesseract"):
            try:
                import pytesseract

                pytesseract.get_tesseract_version()
                self.name = "tesseract"
                self._fn = self._tesseract
                return
            except Exception as e:  # noqa: BLE001
                errors.append(f"tesseract: {e}")
        raise ImportError(
            "Reading scanned documents and images needs an OCR engine. Install the "
            "small CPU one with:  pip install rapidocr onnxruntime   "
            "(or gurulearn[extract]).  Details: " + "; ".join(errors)
        )

    def _tesseract(self, img) -> list:
        import pytesseract

        lang = {"en": "eng", "hi": "hin", "ta": "tam"}.get(self.lang, self.lang)
        d = pytesseract.image_to_data(img, lang=lang, output_type=pytesseract.Output.DICT)
        out = []
        for i, t in enumerate(d["text"]):
            if t and t.strip():
                x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
                out.append(((x, y, x + w, y + h), t, max(float(d["conf"][i]), 0) / 100))
        return out

    def __call__(self, img) -> list[Word]:
        items: list[tuple] = []  # (box, text, conf, is_word)
        line_boxes = None
        if self._rapid is not None:
            res = None
            if getattr(self, "_rapid_v3", False):
                try:
                    res = self._rapid(img, return_word_box=True)
                except TypeError:
                    res = None
            if res is None:
                res = self._rapid(img)
            if hasattr(res, "boxes"):  # rapidocr >= 3 output object
                line_boxes = list(res.boxes) if res.boxes is not None else None
                words = getattr(res, "word_results", None)
                if words and res.txts and _word_level(words) and len(words) == len(res.txts):
                    for line_txt, line, lconf in zip(res.txts, words, res.scores):
                        items.extend(_align_words(str(line_txt), line, float(lconf)))
                elif res.boxes is not None:
                    items = [(b, str(t), float(c), False) for b, t, c in zip(res.boxes, res.txts, res.scores)]
            else:
                raw = res[0] if isinstance(res, tuple) else res
                items = [(b, str(t), float(c), False) for b, t, c in (raw or [])]
        else:
            items = [(b, str(t), float(c), False) for b, t, c in (self._fn(img) or [])]
        angle = _text_angle(line_boxes if line_boxes else [it[0] for it in items])
        h, w = img.shape[:2]
        out: list[Word] = []
        for box, text, conf, is_word in items:
            box = _rotate_box(box, -angle, w / 2, h / 2) if abs(angle) > 0.2 else box
            out.extend(_split_box(box, text, conf))
        return out


def _align_words(line_text: str, word_results, line_conf: float) -> list[tuple]:
    """Use the line text for spacing (reliable) and the word boxes for positions.

    rapidocr's word boxes sometimes split one word ('Fatim' 'a'); its line text
    does not. Characters are matched in order, so each real word gets its box.
    """
    chars = []  # (x0, x1, y0, y1) per non-space character
    for text, _conf, box in word_results:
        pts = _box_points(box)
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        t = str(text).replace(" ", "")
        n = max(len(t), 1)
        for i in range(len(t)):
            chars.append((x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n, y0, y1))
    tokens = line_text.split()
    if sum(len(t) for t in tokens) != len(chars):
        return [(box, str(text), float(conf), True) for text, conf, box in word_results]
    out, k = [], 0
    for tok in tokens:
        cs = chars[k:k + len(tok)]
        k += len(tok)
        box = (cs[0][0], min(c[2] for c in cs), cs[-1][1], max(c[3] for c in cs))
        out.append((box, tok, line_conf, True))
    return out


def _word_level(word_results) -> bool:
    """rapidocr gives characters (not words) for CJK text; only use real words."""
    try:
        n_items = sum(len(line) for line in word_results)
        n_spaced = sum(1 for line in word_results for t, _, _ in line if len(str(t)) > 1)
        return n_items > 0 and n_spaced >= 0.4 * n_items
    except Exception:  # noqa: BLE001
        return False


def _box_points(box):
    try:
        return [(float(p[0]), float(p[1])) for p in box]
    except TypeError:
        x0, y0, x1, y1 = box
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _text_angle(boxes) -> float:
    """Median tilt (degrees) of wide text boxes: the page's skew."""
    import math

    angles = []
    for b in boxes:
        pts = _box_points(b)
        if len(pts) != 4:
            continue
        (x0, y0), (x1, y1) = pts[0], pts[1]
        width = math.hypot(x1 - x0, y1 - y0)
        height = math.hypot(pts[3][0] - x0, pts[3][1] - y0)
        if width > 2.5 * max(height, 1) and x1 > x0:
            angles.append(math.degrees(math.atan2(y1 - y0, x1 - x0)))
    if len(angles) < 3:
        return 0.0
    angles.sort()
    a = angles[len(angles) // 2]
    return a if abs(a) < 20 else 0.0


def _rotate_box(box, angle: float, cx: float, cy: float):
    import math

    t = math.radians(angle)
    c, s = math.cos(t), math.sin(t)
    return [(cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c)
            for x, y in _box_points(box)]


def _split_box(box, text: str, conf: float) -> list[Word]:
    """OCR engines return phrases; split them into words with estimated boxes."""
    try:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    except TypeError:
        x0, y0, x1, y1 = box
    text = text.strip()
    if not text:
        return []
    tokens = list(re.finditer(r"\S+", text))
    n = max(len(text), 1)
    cw = (x1 - x0) / n
    return [Word(m.group(), x0 + m.start() * cw, y0, x0 + m.end() * cw, y1, conf) for m in tokens]


def preprocess(img, strong: bool = False):
    """Make a photo or scan easier to read: grey, upscale, deskew, (de)noise."""
    import numpy as np

    try:
        import cv2
    except ImportError:
        return img
    arr = np.asarray(img)
    if arr.ndim == 2:
        gray = arr
    elif arr.shape[2] == 4:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)
    else:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    long_side = max(h, w)
    if long_side < 1600:
        scale = 1600 / long_side
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    elif long_side > 4000:
        scale = 4000 / long_side
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = _deskew(gray)
    if strong:
        gray = cv2.fastNlMeansDenoising(gray, None, 12, 7, 21)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 31, 15)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def _deskew(gray):
    import cv2
    import numpy as np

    try:
        small = cv2.resize(gray, None, fx=0.5, fy=0.5)
        thr = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        lines = cv2.HoughLinesP(thr, 1, np.pi / 720, threshold=100,
                                minLineLength=small.shape[1] // 6, maxLineGap=8)
        if lines is None:
            return gray
        angles = []
        for x1, y1, x2, y2 in lines[:, 0]:
            if x2 != x1:
                a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                if abs(a) < 15:
                    angles.append(a)
        if not angles:
            return gray
        angle = float(np.median(angles))
        if abs(angle) < 0.3:
            return gray
        h, w = gray.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    except Exception:  # noqa: BLE001 - deskew is best effort
        return gray


# --------------------------------------------------------------------------- readers

def read_document(source: Any, *, ocr: Any = "auto", dpi: int = 300, lang: str = "en",
                  force_ocr: bool = False, strong_preprocess: bool = False,
                  _engine: Any = None) -> Document:
    """Read a PDF, image, Word file or text file into a :class:`Document`.

    ``ocr`` picks the engine ("auto", "rapidocr", "tesseract", a callable, or
    False to never OCR). ``force_ocr=True`` OCRs PDF pages even when they
    have a text layer (useful when that layer is garbage).
    """
    if isinstance(source, Document):
        return source
    engine_cache: dict[str, OCREngine] = {}

    def engine() -> OCREngine:
        if isinstance(_engine, OCREngine):
            return _engine
        if _engine is not None:  # a lazy provider
            return _engine()
        if ocr is False or ocr is None:
            raise ValueError("This page needs OCR but ocr=False was given.")
        if "e" not in engine_cache:
            engine_cache["e"] = OCREngine(ocr, lang=lang)
        return engine_cache["e"]

    # in-memory images (PIL / numpy)
    if not isinstance(source, (str, Path)):
        import numpy as np

        arr = np.asarray(source.convert("RGB")) if hasattr(source, "convert") else np.asarray(source)
        return Document("<image>", [_ocr_page(arr, 1, engine(), strong_preprocess)], kind="image")

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path, engine, dpi, force_ocr, strong_preprocess)
    if suffix in IMAGE_EXTENSIONS:
        pages = []
        for i, arr in enumerate(_load_image_frames(path)):
            pages.append(_ocr_page(arr, i + 1, engine(), strong_preprocess))
        return Document(str(path), pages, kind="image")
    if suffix == ".docx":
        return _text_document(str(path), _docx_lines(path), kind="docx")
    if suffix in (".html", ".htm"):
        from ..io import _read_html

        return _text_document(str(path), _read_html(path.read_text("utf-8", "ignore")).splitlines(),
                              kind="html")
    return _text_document(str(path), path.read_text("utf-8", "ignore").splitlines(), kind="text")


def document_from_text(text: str, source: str = "<text>") -> Document:
    """Wrap plain text (e.g. an email body) as a Document."""
    return _text_document(source, text.splitlines(), kind="text")


def _text_document(source: str, lines: Iterable[str], kind: str) -> Document:
    words = []
    for y, line in enumerate(lines):
        # character columns as x, so wide spaces / tabs stay column gaps
        for m in re.finditer(r"\S+", line.replace("\t", "    ")):
            start = float(m.start())
            words.append(Word(m.group(), start, y * 2.0, start + len(m.group()), y * 2.0 + 1.0))
    return Document(source, [Page(1, 120.0, max(len(words), 1) * 2.0, words)], kind=kind)


def _docx_lines(path: Path) -> list[str]:
    try:
        import docx
    except ImportError as e:
        raise ImportError("Word files need python-docx: pip install python-docx") from e
    d = docx.Document(str(path))
    lines = [p.text for p in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            lines.append("    ".join(c.text.strip() for c in row.cells))
    return lines


def _load_image_frames(path: Path):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        n = getattr(im, "n_frames", 1)
        for i in range(n):
            im.seek(i)
            frame = ImageOps.exif_transpose(im.copy()) if i == 0 else im.copy()
            yield np.asarray(frame.convert("RGB"))


def _ocr_page(arr, number: int, engine: OCREngine, strong: bool = False) -> Page:
    img = preprocess(arr, strong=strong)
    words = engine(img)
    h, w = img.shape[:2]
    return Page(number, float(w), float(h), words, ocr=True)


def _read_pdf(path: Path, engine, dpi: int, force_ocr: bool, strong: bool) -> Document:
    pages: list[Page] = []
    plumber = None
    try:
        import pdfplumber

        plumber = pdfplumber.open(str(path))
    except ImportError:
        pass
    try:
        if plumber is not None:
            n = len(plumber.pages)
        else:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            n = len(reader.pages)
        for i in range(n):
            page = None
            if not force_ocr and plumber is not None:
                p = plumber.pages[i]
                ws = p.extract_words(keep_blank_chars=False, use_text_flow=False,
                                     x_tolerance=1.5, y_tolerance=3)
                words = [Word(w["text"], float(w["x0"]), float(w["top"]), float(w["x1"]),
                              float(w["bottom"])) for w in ws]
                if _has_real_text(words):
                    page = Page(i + 1, float(p.width), float(p.height), words)
            elif not force_ocr:
                text = reader.pages[i].extract_text() or ""
                if len(text.strip()) > 20:
                    page = _text_document(str(path), text.splitlines(), "pdf").pages[0]
                    page.number = i + 1
            if page is None:
                arr = _render_pdf_page(path, i, dpi)
                page = _ocr_page(arr, i + 1, engine(), strong)
            pages.append(page)
    finally:
        if plumber is not None:
            plumber.close()
    return Document(str(path), pages, kind="pdf")


def _has_real_text(words: list[Word]) -> bool:
    text = "".join(w.text for w in words)
    if len(text) < 20:
        return False
    # (cid:12)-style garbage from fonts without a unicode map
    junk = text.count("(cid:") * 6 + sum(1 for c in text if c == "\ufffd")
    return junk < 0.2 * len(text)


def _render_pdf_page(path: Path, index: int, dpi: int):
    import numpy as np

    try:
        import pypdfium2 as pdfium
    except ImportError as e:
        raise ImportError("Scanned PDFs need pypdfium2 to turn pages into images: "
                          "pip install pypdfium2  (or gurulearn[extract])") from e
    pdf = pdfium.PdfDocument(str(path))
    try:
        bitmap = pdf[index].render(scale=dpi / 72)
        return np.asarray(bitmap.to_pil().convert("RGB"))
    finally:
        pdf.close()
