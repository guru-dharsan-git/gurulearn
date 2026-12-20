"""
ImageEnhancer - clean up and enhance images for any field.

Presets tune the same building blocks (denoising, contrast, sharpening,
deskewing, binarising ...) for different kinds of images:

=============  ==========================================================
``ct``         CT scans (same pipeline as ``CTScanProcessor``)
``xray``       X-rays: gentle denoise, strong local contrast, unsharp mask
``mri``        MRI slices: non-local-means denoise, mild contrast
``ultrasound`` Speckle reduction plus contrast
``microscopy`` Colour-preserving denoise and contrast
``document``   Scans / phone photos of paper: deskew, clean, black & white
``photo``      Everyday photos: denoise, local contrast, sharpen
``low_light``  Dark photos and CCTV frames: brighten, contrast, denoise
``satellite``  Aerial / satellite tiles: local contrast and detail
=============  ==========================================================

    >>> enh = ImageEnhancer("document")
    >>> clean = enh.enhance("receipt.jpg")              # numpy array
    >>> enh.process_batch("scans/", "clean/")           # whole folder

Needs OpenCV (``pip install gurulearn[medical]`` or ``opencv-python-headless``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

try:
    import cv2
except ImportError as e:  # pragma: no cover
    raise ImportError("ImageEnhancer needs OpenCV: pip install opencv-python-headless") from e

from .CtScan import CTScanProcessor, ProcessingResult

PRESETS: dict[str, list[Any]] = {
    "ct": ["grayscale", ("median", {"size": 5}), ("clahe", {"clip_limit": 2.0}), "sharpen"],
    "xray": ["grayscale", ("nlm", {"strength": 5}), ("clahe", {"clip_limit": 3.0}),
             ("unsharp", {"amount": 0.8})],
    "mri": ["grayscale", ("nlm", {"strength": 7}), ("clahe", {"clip_limit": 1.5})],
    "ultrasound": ["grayscale", ("median", {"size": 5}), ("bilateral", {}),
                   ("clahe", {"clip_limit": 2.0})],
    "microscopy": [("nlm", {"strength": 5}), ("clahe", {"clip_limit": 2.0}),
                   ("unsharp", {"amount": 0.6})],
    "document": ["grayscale", "deskew", ("nlm", {"strength": 9}), "binarize"],
    "photo": [("nlm", {"strength": 4}), ("clahe", {"clip_limit": 1.5}),
              ("unsharp", {"amount": 0.5})],
    "low_light": [("gamma", {"gamma": 0.6}), ("clahe", {"clip_limit": 2.5}),
                  ("nlm", {"strength": 6})],
    "satellite": [("clahe", {"clip_limit": 2.0, "tiles": 16}), ("unsharp", {"amount": 0.7})],
}


def _to_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _is_color(image: np.ndarray) -> bool:
    return image.ndim == 3 and image.shape[2] >= 3


# -- individual steps ---------------------------------------------------------

def grayscale(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY) if _is_color(img) else img


def median(img: np.ndarray, size: int = 5) -> np.ndarray:
    size = size if size % 2 == 1 else size + 1
    return cv2.medianBlur(_to_uint8(img), size)


def bilateral(img: np.ndarray, d: int = 9, sigma_color: float = 75,
              sigma_space: float = 75) -> np.ndarray:
    return cv2.bilateralFilter(_to_uint8(img), d, sigma_color, sigma_space)


def nlm(img: np.ndarray, strength: float = 7) -> np.ndarray:
    """Non-local means denoising (keeps edges and texture)."""
    img = _to_uint8(img)
    if _is_color(img):
        return cv2.fastNlMeansDenoisingColored(img[..., :3], None, strength, strength, 7, 21)
    return cv2.fastNlMeansDenoising(img, None, strength, 7, 21)


def clahe(img: np.ndarray, clip_limit: float = 2.0, tiles: int = 8) -> np.ndarray:
    """Local (adaptive) contrast; on the lightness channel for colour images."""
    op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles))
    img = _to_uint8(img)
    if _is_color(img):
        lab = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2LAB)
        lab[..., 0] = op.apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return op.apply(img)


def sharpen(img: np.ndarray) -> np.ndarray:
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(img, -1, kernel)


def unsharp(img: np.ndarray, amount: float = 0.7, sigma: float = 2.0) -> np.ndarray:
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blurred, -amount, 0)


def gamma(img: np.ndarray, gamma: float = 0.7) -> np.ndarray:
    """gamma < 1 brightens, > 1 darkens."""
    table = ((np.arange(256) / 255.0) ** gamma * 255).clip(0, 255).astype(np.uint8)
    return cv2.LUT(_to_uint8(img), table)


def binarize(img: np.ndarray, block_size: int = 31, c: int = 15) -> np.ndarray:
    """Adaptive black & white (good for text on uneven lighting)."""
    gray = grayscale(_to_uint8(img))
    block_size = block_size if block_size % 2 == 1 else block_size + 1
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block_size, c)


def deskew(img: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    """Straighten slightly rotated text."""
    gray = grayscale(_to_uint8(img))
    inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(inv > 0))
    if len(coords) < 50:
        return img
    angle = cv2.minAreaRect(coords[:, ::-1].astype(np.float32))[-1]
    if angle > 45:
        angle -= 90
    if angle < -45:
        angle += 90
    if abs(angle) < 0.3 or abs(angle) > max_angle:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def normalize(img: np.ndarray) -> np.ndarray:
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


STEPS: dict[str, Callable[..., np.ndarray]] = {
    "grayscale": grayscale, "median": median, "bilateral": bilateral, "nlm": nlm,
    "clahe": clahe, "sharpen": sharpen, "unsharp": unsharp, "gamma": gamma,
    "binarize": binarize, "deskew": deskew, "normalize": normalize,
}


class ImageEnhancer:
    """Enhance images with a preset or your own list of steps.

    Args:
        preset: One of ``ImageEnhancer.presets()`` (default ``"photo"``).
        steps: Your own pipeline instead of a preset: names (``"clahe"``),
            ``(name, {options})`` pairs, or any function ``image -> image``.
            See ``ImageEnhancer.available_steps()``.
    """

    SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

    def __init__(self, preset: str = "photo", steps: Sequence[Any] | None = None):
        if steps is None:
            if preset not in PRESETS:
                raise ValueError(f"Unknown preset {preset!r}. Choose from {sorted(PRESETS)}")
            steps = PRESETS[preset]
        self.preset = preset if steps is PRESETS.get(preset) else "custom"
        self.steps = list(steps)
        for step in self.steps:  # validate early
            self._resolve(step)
        self._metrics = CTScanProcessor()

    @staticmethod
    def presets() -> list[str]:
        return sorted(PRESETS)

    @staticmethod
    def available_steps() -> list[str]:
        return sorted(STEPS)

    @staticmethod
    def _resolve(step: Any) -> Callable[[np.ndarray], np.ndarray]:
        if callable(step):
            return step
        if isinstance(step, str):
            name, kwargs = step, {}
        elif isinstance(step, (tuple, list)) and len(step) == 2 and isinstance(step[0], str):
            name, kwargs = step[0], dict(step[1])
        else:
            raise ValueError(f"Invalid step: {step!r}")
        if name not in STEPS:
            raise ValueError(f"Unknown step {name!r}. Available: {sorted(STEPS)}")
        fn = STEPS[name]
        return lambda img: fn(img, **kwargs)

    @staticmethod
    def read(path: str | Path) -> np.ndarray:
        data = np.fromfile(str(path), dtype=np.uint8)  # handles non-ASCII paths
        image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
        if image is None:
            raise ValueError(f"Could not read the image: {path}")
        if image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return image

    def enhance(self, image: np.ndarray | str | Path) -> np.ndarray:
        """Run the pipeline on an image array (BGR / grayscale) or a file path."""
        img = self.read(image) if isinstance(image, (str, Path)) else np.asarray(image)
        for step in self.steps:
            img = self._resolve(step)(img)
        return img

    __call__ = enhance

    def process(self, input_path: str | Path, output: str | Path,
                compare: bool = False, verbose: bool = True) -> ProcessingResult:
        """Enhance one file and save it (``output`` may be a file or a folder)."""
        input_path = Path(input_path)
        original = self.read(input_path)
        processed = self.enhance(original)
        output = Path(output)
        if output.suffix.lower() not in self.SUPPORTED_FORMATS:
            output.mkdir(parents=True, exist_ok=True)
            output = output / f"enhanced_{input_path.stem}.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(output.suffix or ".png", processed)
        if not ok:
            raise ValueError(f"Could not write {output}")
        buf.tofile(str(output))

        ref = grayscale(original) if processed.ndim == 2 else original
        if ref.shape != processed.shape:
            ref = cv2.resize(ref, (processed.shape[1], processed.shape[0]))
        metrics = self._metrics.evaluate_quality(_to_uint8(ref), _to_uint8(processed))
        comparison_path = None
        if compare:
            left = ref if ref.ndim == processed.ndim else grayscale(ref)
            side = np.hstack([_to_uint8(left), _to_uint8(processed)])
            comparison_path = output.with_name(f"compare_{input_path.stem}.png")
            cv2.imencode(".png", side)[1].tofile(str(comparison_path))
        if verbose:
            print(f"{input_path.name}: {metrics}")
        return ProcessingResult(original=original, processed=processed, metrics=metrics,
                                output_path=output, comparison_path=comparison_path)

    def process_batch(self, input_folder: str | Path, output_folder: str | Path,
                      compare: bool = False, verbose: bool = True) -> list[ProcessingResult]:
        """Enhance every image in a folder."""
        input_folder = Path(input_folder)
        if not input_folder.is_dir():
            raise FileNotFoundError(f"Input folder not found: {input_folder}")
        results = []
        for f in sorted(input_folder.iterdir()):
            if f.is_file() and f.suffix.lower() in self.SUPPORTED_FORMATS:
                try:
                    results.append(self.process(f, output_folder, compare, verbose))
                except Exception as e:
                    if verbose:
                        print(f"Error processing {f.name}: {e}")
        if verbose:
            print(f"\nProcessed {len(results)} images")
        return results

    def __repr__(self) -> str:
        return f"<ImageEnhancer preset={self.preset!r} steps={len(self.steps)}>"
