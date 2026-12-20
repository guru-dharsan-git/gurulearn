"""
VGG-BiLSTM OCR model, dataset, loss, and trainer.

Provides a complete training pipeline for CTC-based OCR on YOLO-format
datasets.  Auto-discovers classes from ``data.yaml`` so it works with
any character set, not just A–Z.

Refactored from ss-supplier.ipynb.
"""

from __future__ import annotations

import inspect
import io
import json
import os
import platform
import random
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from .data import load_class_names, IMAGE_SUFFIXES

# ---------------------------------------------------------------------------
#  Platform detection
# ---------------------------------------------------------------------------

_IS_WINDOWS = platform.system() == "Windows"


# ---------------------------------------------------------------------------
#  .guruocr format helpers
# ---------------------------------------------------------------------------

_GURUOCR_VERSION = 1


def save_guruocr(
    path: str | Path,
    state_dict: dict,
    class_names: List[str],
    img_h: int,
    img_w: int,
    hidden: int,
    num_layers: int,
) -> Path:
    """
    Save a trained model as a ``.guruocr`` file.

    The file is a zip archive containing:
    - ``weights.pth`` — serialised state dict
    - ``metadata.json`` — class names, image dims, model config
    """
    import torch  # lazy

    path = Path(path)
    if path.suffix != ".guruocr":
        path = path.with_suffix(".guruocr")

    meta = {
        "version": _GURUOCR_VERSION,
        "class_names": class_names,
        "num_classes": len(class_names),
        "img_h": img_h,
        "img_w": img_w,
        "hidden": hidden,
        "num_layers": num_layers,
    }
    buffer = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in state_dict.items()}, buffer)

    # Write to a temp file then rename, so an interrupted save never leaves
    # a corrupt best_model.guruocr behind.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("weights.pth", buffer.getvalue())
        zf.writestr("metadata.json", json.dumps(meta, indent=2))
    os.replace(tmp_path, path)

    return path


def load_guruocr(path: str | Path) -> Tuple[dict, dict]:
    """
    Load a ``.guruocr`` file.

    Returns:
        (state_dict, metadata_dict)
    """
    import torch  # lazy

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    # Read members in memory instead of extracting: no temp files and no
    # path-traversal risk from crafted archives.
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        if not {"weights.pth", "metadata.json"} <= names:
            raise ValueError(f"{path} is not a valid .guruocr file (missing weights or metadata)")
        meta = json.loads(zf.read("metadata.json").decode("utf-8"))
        state_dict = torch.load(
            io.BytesIO(zf.read("weights.pth")),
            map_location="cpu",
            weights_only=True,
        )

    return state_dict, meta


# ---------------------------------------------------------------------------
#  VGG_OCR Model
# ---------------------------------------------------------------------------

def _build_vgg_ocr(num_classes: int, hidden: int = 256, num_layers: int = 3):
    """Build a VGG-BiLSTM OCR model.  Returns an ``nn.Module``."""
    import torch.nn as nn
    import torch.nn.functional as F

    class _VGG_OCR_Module(nn.Module):
        """VGG-style CNN + BiLSTM for CTC-based OCR."""

        def __init__(self, nc: int, hid: int, nlayers: int):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True),
                nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True),
                nn.MaxPool2d(2, 2),

                nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True),
                nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True),
                nn.MaxPool2d(2, 2),

                nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
                nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
                nn.MaxPool2d((2, 1), (2, 1)),

                nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
                nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
                nn.MaxPool2d((2, 1), (2, 1)),

                nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
                nn.Conv2d(512, 512, kernel_size=(3, 1)),
                nn.BatchNorm2d(512),
                nn.ReLU(True),
            )
            self.rnn = nn.LSTM(
                input_size=512,
                hidden_size=hid,
                num_layers=nlayers,
                batch_first=True,
                bidirectional=True,
                dropout=0.3 if nlayers > 1 else 0.0,
            )
            self.fc = nn.Linear(hid * 2, nc)
            self._init_weights()

        def _init_weights(self):
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.constant_(m.bias, 0)

        def forward(self, x):
            conv = self.cnn(x)
            if conv.size(2) != 1:
                # Heights other than 48-63 px leave more than one row; pool
                # it away instead of failing (or silently mis-shaping) later.
                conv = F.adaptive_avg_pool2d(conv, (1, conv.size(3)))
            conv = conv.squeeze(2).permute(0, 2, 1)
            rnn_out, _ = self.rnn(conv)
            out = self.fc(rnn_out)
            return F.log_softmax(out, dim=2)

    return _VGG_OCR_Module(num_classes, hidden, num_layers)


# Make VGG_OCR importable at module level
class VGG_OCR:
    """
    Factory for VGG-BiLSTM OCR models.

    Use ``VGG_OCR(num_classes, hidden, num_layers)`` to create a model.
    The actual ``nn.Module`` is returned.
    """

    def __new__(cls, num_classes: int, hidden: int = 256, num_layers: int = 3):
        return _build_vgg_ocr(num_classes, hidden, num_layers)


# ---------------------------------------------------------------------------
#  YOLO label parsing
# ---------------------------------------------------------------------------

def _parse_yolo_to_ids(label_path: str, num_tokens: int) -> List[int]:
    if not os.path.exists(label_path):
        return []
    boxes = []
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                cls = int(float(parts[0]))  # some exporters write "3.0"
                x = float(parts[1])
            except ValueError:
                continue  # skip malformed lines instead of crashing
            if 0 <= cls < num_tokens:
                boxes.append((cls, x))
    boxes.sort(key=lambda b: b[1])
    return [cls for cls, _ in boxes]


def _load_split_samples(
    data_dir: Path,
    split: str,
    num_tokens: int,
) -> List[Dict[str, Any]]:
    """Load samples for a single split."""
    img_dir = data_dir / split / "images"
    lbl_dir = data_dir / split / "labels"
    if not img_dir.exists():
        return []

    samples = []
    for img_path in sorted(img_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        ids = _parse_yolo_to_ids(str(lbl_path), num_tokens)
        if ids:
            samples.append({"img": str(img_path), "ids": ids})
    return samples


# ---------------------------------------------------------------------------
#  Module-level Dataset & collate  (picklable for multiprocessing)
# ---------------------------------------------------------------------------

class OCRDataset:
    """
    PyTorch-compatible OCR dataset with optional oversampling for focus tokens.

    Defined at module level so it is picklable by Windows multiprocessing.
    Inherits from ``torch.utils.data.Dataset`` at runtime.
    """

    def __init__(
        self,
        samples: List[Dict[str, Any]],
        transform,
        strong_transform=None,
        confused_ids: Optional[Set[int]] = None,
        oversample_factor: int = 1,
        blank_id: int = 0,
    ):
        self.samples = samples
        self.transform = transform
        self.strong_transform = strong_transform or transform
        self.confused_ids = confused_ids or set()
        self.blank_id = blank_id

        # Build oversampled index list
        self.indices: List[int] = []
        self.is_focus: List[bool] = []

        for i, s in enumerate(samples):
            has_focus = any(t in self.confused_ids for t in s["ids"])
            if has_focus and oversample_factor > 1:
                self.indices.extend([i] * oversample_factor)
                self.is_focus.extend([True] * oversample_factor)
            else:
                self.indices.append(i)
                self.is_focus.append(has_focus)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        import torch

        s = self.samples[self.indices[idx]]
        img = cv2.imread(s["img"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            # Fallback: return a blank image if file is unreadable
            img = np.zeros((64, 256), dtype=np.uint8)
        img = np.stack([img] * 3, axis=-1)

        tfm = self.strong_transform if self.is_focus[idx] else self.transform
        img = tfm(image=img)["image"][0:1]  # keep single channel

        return img, torch.tensor(s["ids"], dtype=torch.long), len(s["ids"])


def ocr_collate_fn(batch):
    """Collate function for OCR DataLoader.  Module-level for pickling."""
    import torch

    imgs, labels, lengths = zip(*batch)
    imgs = torch.stack(imgs)
    max_len = max(lengths)
    # We use a large blank value; actual blank is num_tokens which varies,
    # but padding value doesn't matter as long as target_lengths are correct.
    padded = torch.full((len(labels), max_len), 0, dtype=torch.long)
    for i, (lbl, ln) in enumerate(zip(labels, lengths)):
        padded[i, :ln] = lbl
    return imgs, padded, torch.tensor(lengths, dtype=torch.long)


# ---------------------------------------------------------------------------
#  Weighted CTC Loss
# ---------------------------------------------------------------------------

class WeightedCTCLoss:
    """
    CTC Loss with optional per-sample weight boosting for focus tokens.

    This is a callable, not an ``nn.Module``, to avoid importing torch at
    module level.
    """

    def __init__(
        self,
        blank: int,
        confused_token_ids: Optional[Set[int]] = None,
        weight_boost: float = 1.5,
    ):
        import torch.nn as nn
        self.ctc = nn.CTCLoss(blank=blank, zero_infinity=True, reduction="none")
        self.confused_ids = confused_token_ids or set()
        self.boost = weight_boost

    def __call__(self, log_probs, targets, input_lengths, target_lengths):
        import torch
        losses = self.ctc(log_probs, targets, input_lengths, target_lengths)
        weights = torch.ones_like(losses)
        if self.confused_ids:
            for i in range(targets.size(0)):
                tl = target_lengths[i].item()
                tgt = targets[i, :tl]
                if any(int(d.item()) in self.confused_ids for d in tgt):
                    weights[i] = self.boost
        return (losses * weights).mean()


# ---------------------------------------------------------------------------
#  Decoding & Metrics
# ---------------------------------------------------------------------------

def greedy_decode(output, blank: int) -> List[List[int]]:
    """Greedy CTC decode → list of token-id sequences."""
    preds = []
    for seq in output:
        indices = seq.argmax(dim=1).cpu().numpy().tolist()
        result = []
        prev = -1
        for idx in indices:
            if idx != prev and idx != blank:
                result.append(int(idx))
            prev = idx
        preds.append(result)
    return preds


def _edit_distance(a: List[int], b: List[int]) -> int:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = (
                dp[i - 1][j - 1]
                if a[i - 1] == b[j - 1]
                else 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
            )
    return dp[m][n]


def _compute_metrics(preds, labels, lengths) -> Tuple[float, float]:
    correct = 0
    total_cer = 0.0
    for pred, label, ln in zip(preds, labels, lengths):
        target = [int(l.item()) for l in label[:ln]]
        if pred == target:
            correct += 1
        total_cer += _edit_distance(pred, target) / max(len(target), 1)
    acc = correct / max(len(preds), 1)
    avg_cer = total_cer / max(len(preds), 1)
    return acc, avg_cer


# ---------------------------------------------------------------------------
#  Augmentation builders
# ---------------------------------------------------------------------------

def _affine(A, shift: float, scale: float, rotate: float, p: float):
    """Small affine jitter that works on albumentations 1.x and 2.x.

    ``ShiftScaleRotate`` is deprecated in 2.x, and ``Affine`` renamed its
    ``mode`` argument to ``border_mode``.
    """
    params = inspect.signature(A.Affine.__init__).parameters
    border_key = "border_mode" if "border_mode" in params else "mode"
    return A.Affine(
        translate_percent=(-shift, shift),
        scale=(1 - scale, 1 + scale),
        rotate=(-rotate, rotate),
        p=p,
        **{border_key: cv2.BORDER_REPLICATE},
    )


def _build_augmentations(img_h: int, img_w: int):
    """Build train/strong/val augmentation pipelines."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    train_aug = A.Compose([
        A.Resize(img_h, img_w),
        _affine(A, shift=0.03, scale=0.05, rotate=3, p=0.5),
        A.GaussianBlur(blur_limit=(3, 3), p=0.2),
        A.RandomBrightnessContrast(
            brightness_limit=0.15, contrast_limit=0.15, p=0.3,
        ),
        A.Normalize(mean=[0.5], std=[0.5]),
        ToTensorV2(),
    ])

    strong_aug = A.Compose([
        A.Resize(img_h, img_w),
        _affine(A, shift=0.05, scale=0.08, rotate=5, p=0.6),
        A.GaussianBlur(blur_limit=(3, 3), p=0.3),
        A.RandomBrightnessContrast(
            brightness_limit=0.2, contrast_limit=0.2, p=0.4,
        ),
        A.Normalize(mean=[0.5], std=[0.5]),
        ToTensorV2(),
    ])

    val_aug = A.Compose([
        A.Resize(img_h, img_w),
        A.Normalize(mean=[0.5], std=[0.5]),
        ToTensorV2(),
    ])

    return train_aug, strong_aug, val_aug


# ---------------------------------------------------------------------------
#  OCRTrainer
# ---------------------------------------------------------------------------

@dataclass
class TrainHistory:
    """Stores per-epoch metrics."""
    train_loss: List[float] = field(default_factory=list)
    train_acc: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    val_acc: List[float] = field(default_factory=list)


@dataclass
class EvalResult:
    """Final evaluation results."""
    accuracy: float = 0.0
    cer: float = 0.0
    loss: float = 0.0


class OCRTrainer:
    """
    High-level trainer for VGG-BiLSTM CTC OCR models.

    Reads ``data.yaml`` to auto-discover classes so it works with **any**
    YOLO-format character dataset.

    Example::

        trainer = OCRTrainer("path/to/dataset", "output/")
        trainer.train(epochs=100)
        result = trainer.evaluate()
        trainer.plot_results()
    """

    def __init__(
        self,
        data_dir: str | Path,
        output_dir: str | Path = "ocr_output",
        img_h: int = 48,
        img_w: int = 128,
        hidden: int = 256,
        num_layers: int = 3,
        focus_tokens: Optional[List[str]] = None,
        seed: int = 42,
    ):
        if img_h < 48:
            raise ValueError(
                f"img_h must be at least 48 (the CNN downsamples height by 16 and "
                f"then needs 3 rows); got {img_h}"
            )
        if img_w < 32:
            raise ValueError(f"img_w must be at least 32; got {img_w}")

        self.data_dir = Path(data_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.img_h = img_h
        self.img_w = img_w
        self.hidden = hidden
        self.num_layers = num_layers
        self.seed = seed

        # Discover classes
        self.class_names = load_class_names(self.data_dir / "data.yaml")
        self.num_tokens = len(self.class_names)
        self.id2char = {i: n for i, n in enumerate(self.class_names)}
        self.char2id = {n: i for i, n in self.id2char.items()}
        self.blank = self.num_tokens
        self.num_classes = self.num_tokens + 1  # +1 for CTC blank

        # Focus tokens
        self.focus_token_ids: Set[int] = set()
        if focus_tokens:
            self.focus_token_ids = {
                self.char2id[t] for t in focus_tokens if t in self.char2id
            }

        # Will be set during train()
        self.model = None
        self.history = TrainHistory()
        self.device = None

    def _ids_to_text(self, ids: List[int]) -> str:
        parts = []
        for tid in ids:
            tok = self.id2char.get(int(tid), "?")
            parts.append(tok if len(tok) == 1 else f"<{tok}>")
        return "".join(parts)

    def _safe_num_workers(self, requested: int) -> int:
        """Return a safe num_workers value for the current platform."""
        if _IS_WINDOWS:
            # On Windows, multiprocessing DataLoader workers require the
            # dataset and collate_fn to be picklable AND the caller to use
            # ``if __name__ == '__main__'``.  Default to 0 (main-process
            # loading) to avoid spawn-related crashes.
            return 0
        return requested

    def train(
        self,
        epochs: int = 150,
        batch_size: int = 64,
        lr: float = 1e-4,
        patience: int = 5,
        num_workers: int = 0,
        oversample_factor: int = 4,
        weight_boost: float = 1.3,
        verbose: bool = True,
        device: Optional[str] = None,
    ) -> TrainHistory:
        """
        Train the OCR model.

        Args:
            epochs: Maximum training epochs.
            batch_size: Batch size.
            lr: Learning rate.
            patience: Early-stopping patience.
            num_workers: DataLoader workers (auto-set to 0 on Windows).
            oversample_factor: Oversample factor for focus-token samples.
            weight_boost: CTC loss boost for focus-token samples.
            verbose: Print progress.
            device: ``"cuda"``, ``"rocm"``/``"amd"``, ``"cpu"`` ... Picks the
                NVIDIA or AMD GPU when available if *None*.

        Returns:
            :class:`TrainHistory` with per-epoch metrics.
        """
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader
        from torch.optim import AdamW
        from torch.optim.lr_scheduler import ReduceLROnPlateau

        # Safe workers
        num_workers = self._safe_num_workers(num_workers)

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        from ..device import get_device, device_label, is_gpu
        self.device = get_device(device)
        if device is None and self.device.type == "mps":
            # CTC loss is not reliably implemented on Apple MPS: stay on CPU unless asked.
            self.device = torch.device("cpu")
        use_cuda = is_gpu(self.device)  # NVIDIA CUDA or AMD ROCm
        if use_cuda:
            torch.cuda.manual_seed_all(self.seed)

        # Mixed precision only on CUDA. On CPU, autocast would run the LSTM
        # and CTC in bfloat16, which is slow and hurts accuracy.
        # torch.amp.GradScaler only exists on torch>=2.3.
        try:
            from torch.amp import GradScaler
            scaler = GradScaler("cuda", enabled=use_cuda)
        except (ImportError, TypeError):
            from torch.cuda.amp import GradScaler
            scaler = GradScaler(enabled=use_cuda)

        if verbose:
            print(f"Device: {device_label(self.device)}")
            print(f"Classes ({self.num_tokens}): {self.class_names}")

        # Load data
        train_samples = _load_split_samples(self.data_dir, "train", self.num_tokens)
        valid_samples = _load_split_samples(self.data_dir, "valid", self.num_tokens)

        if not train_samples:
            raise RuntimeError("No training samples found!")
        if verbose:
            print(f"Train: {len(train_samples)}, Valid: {len(valid_samples)}")
        if not valid_samples:
            print("Warning: no 'valid' split found; selecting the best model on training metrics.")
        max_label = max(len(s["ids"]) for s in train_samples)
        if self.img_w // 4 < 2 * max_label:
            print(f"Warning: img_w={self.img_w} gives {self.img_w // 4} time steps but labels "
                  f"have up to {max_label} tokens; CTC may fail on long or repeated labels.")

        # Build augmentations
        try:
            train_aug, strong_aug, val_aug = _build_augmentations(
                self.img_h, self.img_w
            )
        except ImportError:
            raise ImportError(
                "albumentations is required for OCR training. "
                "Install with: pip install albumentations"
            )

        # Datasets (module-level class — picklable)
        train_ds = OCRDataset(
            train_samples, train_aug, strong_aug,
            confused_ids=self.focus_token_ids,
            oversample_factor=oversample_factor,
            blank_id=self.blank,
        )
        val_ds = OCRDataset(
            valid_samples, val_aug,
            blank_id=self.blank,
        )

        train_loader = DataLoader(
            train_ds, batch_size, shuffle=True,
            collate_fn=ocr_collate_fn,
            pin_memory=use_cuda, num_workers=num_workers,
        )
        val_loader = DataLoader(
            val_ds, batch_size, shuffle=False,
            collate_fn=ocr_collate_fn,
            pin_memory=use_cuda, num_workers=num_workers,
        )

        # Model
        self.model = _build_vgg_ocr(self.num_classes, self.hidden, self.num_layers)
        self.model.to(self.device)

        if verbose:
            params = sum(p.numel() for p in self.model.parameters())
            print(f"Model parameters: {params:,}")

        criterion = WeightedCTCLoss(
            blank=self.blank,
            confused_token_ids=self.focus_token_ids,
            weight_boost=weight_boost,
        )
        optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

        best_acc = 0.0
        best_key: Optional[Tuple[float, float]] = None
        best_state: Optional[dict] = None
        no_improve = 0
        self.history = TrainHistory()

        for epoch in range(epochs):
            # -- Train --
            self.model.train()
            total_loss = 0.0
            all_preds, all_labels, all_lens = [], [], []

            for imgs, labels, lens in train_loader:
                imgs = imgs.to(self.device)
                labels = labels.to(self.device)
                optimizer.zero_grad()

                with torch.autocast(device_type=self.device.type, enabled=use_cuda):
                    out = self.model(imgs)
                # CTC loss in float32 for numerical stability
                out = out.float()
                out_t = out.permute(1, 0, 2)
                input_lens = torch.full(
                    (out_t.size(1),), out_t.size(0), dtype=torch.long
                )
                loss = criterion(out_t, labels, input_lens, lens)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.item()

                with torch.no_grad():
                    all_preds.extend(greedy_decode(out, self.blank))
                    all_labels.extend(labels.cpu())
                    all_lens.extend(lens.cpu())

            train_loss = total_loss / max(len(train_loader), 1)
            train_acc, train_cer = _compute_metrics(
                all_preds, all_labels, all_lens
            )

            # -- Validate --
            self.model.eval()
            total_loss = 0.0
            all_preds, all_labels, all_lens = [], [], []

            with torch.no_grad():
                for imgs, labels, lens in val_loader:
                    imgs = imgs.to(self.device)
                    labels = labels.to(self.device)
                    out = self.model(imgs)
                    out_t = out.permute(1, 0, 2)
                    input_lens = torch.full(
                        (out_t.size(1),), out_t.size(0), dtype=torch.long
                    )
                    loss = criterion(out_t, labels, input_lens, lens)
                    total_loss += loss.item()
                    all_preds.extend(greedy_decode(out, self.blank))
                    all_labels.extend(labels.cpu())
                    all_lens.extend(lens.cpu())

            if valid_samples:
                val_loss = total_loss / max(len(val_loader), 1)
                val_acc, val_cer = _compute_metrics(
                    all_preds, all_labels, all_lens
                )
            else:
                val_loss, val_acc, val_cer = train_loss, train_acc, train_cer
            scheduler.step(val_acc)

            self.history.train_loss.append(train_loss)
            self.history.train_acc.append(train_acc)
            self.history.val_loss.append(val_loss)
            self.history.val_acc.append(val_acc)

            if verbose:
                print(
                    f"Epoch {epoch + 1}/{epochs}  "
                    f"Train: loss={train_loss:.4f} acc={train_acc * 100:.1f}%  "
                    f"Val: loss={val_loss:.4f} acc={val_acc * 100:.1f}%"
                )

            # Rank by sequence accuracy, then by character error rate. Exact
            # sequence accuracy is often 0 for the first epochs; with a plain
            # "acc > best" check nothing was ever saved and early stopping
            # could end training with no model on disk.
            key = (val_acc, -val_cer)
            if best_key is None or key > best_key:
                best_key = key
                best_acc = val_acc
                best_state = {
                    k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                }
                no_improve = 0
                save_guruocr(
                    self.output_dir / "best_model.guruocr",
                    self.model.state_dict(),
                    self.class_names,
                    self.img_h,
                    self.img_w,
                    self.hidden,
                    self.num_layers,
                )
                if verbose:
                    print(f"  ↳ Best model saved ({best_acc * 100:.2f}%)")
            else:
                no_improve += 1
                if no_improve >= patience:
                    if verbose:
                        print("Early stopping.")
                    break

        # Leave the trainer holding the best weights (not the last epoch's),
        # so evaluate() and plots match the saved model.
        if best_state is not None:
            self.model.load_state_dict(best_state)

        if verbose:
            print(f"\nTraining complete! Best accuracy: {best_acc * 100:.2f}%")

        return self.history

    def evaluate(self, split: str = "test", verbose: bool = True) -> EvalResult:
        """
        Evaluate the model on a dataset split.

        Args:
            split: ``"test"``, ``"valid"``, or ``"train"``.
            verbose: Print results.

        Returns:
            :class:`EvalResult`.
        """
        import torch
        from torch.utils.data import DataLoader

        if self.model is None:
            best = self.output_dir / "best_model.guruocr"
            if best.exists():
                state_dict, meta = load_guruocr(best)
                self.model = _build_vgg_ocr(
                    meta["num_classes"] + 1,
                    meta["hidden"],
                    meta["num_layers"],
                )
                self.model.load_state_dict(state_dict)
                from ..device import get_device
                self.device = get_device(None)
                self.model.to(self.device)
            else:
                raise RuntimeError(
                    "No model loaded. Train first or provide a model."
                )

        try:
            _, _, val_aug = _build_augmentations(self.img_h, self.img_w)
        except ImportError:
            raise ImportError("albumentations required for evaluation.")

        samples = _load_split_samples(self.data_dir, split, self.num_tokens)
        if not samples:
            raise ValueError(f"No samples found in {split} split.")

        eval_ds = OCRDataset(samples, val_aug, blank_id=self.blank)
        loader = DataLoader(
            eval_ds, 64, shuffle=False,
            collate_fn=ocr_collate_fn, pin_memory=self.device.type == "cuda"  # CUDA and ROCm,
        )

        criterion = WeightedCTCLoss(blank=self.blank)
        self.model.eval()
        total_loss = 0.0
        all_preds, all_labels, all_lens = [], [], []

        with torch.no_grad():
            for imgs, labels, lens in loader:
                imgs = imgs.to(self.device)
                labels = labels.to(self.device)
                out = self.model(imgs).float()
                out_t = out.permute(1, 0, 2)
                il = torch.full(
                    (out_t.size(1),), out_t.size(0), dtype=torch.long
                )
                total_loss += criterion(out_t, labels, il, lens).item()
                all_preds.extend(greedy_decode(out, self.blank))
                all_labels.extend(labels.cpu())
                all_lens.extend(lens.cpu())

        acc, cer = _compute_metrics(all_preds, all_labels, all_lens)
        loss = total_loss / max(len(loader), 1)

        if verbose:
            print(f"\n{split.upper()} Results:")
            print(f"  Accuracy: {acc * 100:.2f}%")
            print(f"  TER:      {cer * 100:.2f}%")
            print(f"  Loss:     {loss:.4f}")

        return EvalResult(accuracy=acc, cer=cer, loss=loss)

    def plot_results(self, save: bool = True) -> None:
        """Plot training curves and save to output_dir."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib required for plotting.")
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        ax1.plot(self.history.train_loss, label="Train")
        ax1.plot(self.history.val_loss, label="Valid")
        ax1.set_title("Loss")
        ax1.set_xlabel("Epoch")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot([a * 100 for a in self.history.train_acc], label="Train")
        ax2.plot([a * 100 for a in self.history.val_acc], label="Valid")
        ax2.set_title("Accuracy (%)")
        ax2.set_xlabel("Epoch")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        if save:
            path = self.output_dir / "training_curves.png"
            plt.savefig(path, dpi=150)
            print(f"Saved: {path}")
        plt.close()
