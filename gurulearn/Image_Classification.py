"""
Image Classification - Deep learning image classification with multiple architectures.

Provides training and inference for image classification using various backbone models.
"""

from __future__ import annotations

import inspect
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import models, transforms
from torchvision.models import (
    ResNet50_Weights, VGG16_Weights, MobileNet_V2_Weights,
    Inception_V3_Weights, DenseNet121_Weights, EfficientNet_B0_Weights,
    ConvNeXt_Tiny_Weights, ViT_B_16_Weights
)


from .base import GuruModel, hybridmethod
from .device import get_device, device_label, is_gpu

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Input resolution each architecture expects
_INPUT_SIZES: dict[str, tuple[int, int]] = {"inceptionv3": (299, 299)}


def _make_grad_scaler():
    """CUDA GradScaler across torch versions (torch.amp.GradScaler is torch>=2.3)."""
    try:
        return torch.amp.GradScaler("cuda")
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler()


def _eval_transform(input_size: tuple[int, int]) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


ModelName = Literal[
    "simple_cnn", "vgg16", "resnet50", "mobilenet", "inceptionv3", 
    "densenet", "efficientnet", "convnext", "vit"
]


@dataclass
class TrainingHistory:
    """Training history and metrics."""
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    best_val_acc: float = 0.0


@dataclass
class PredictionResult:
    """Result from image prediction."""
    class_name: str
    probability: float
    class_index: int
    top_k: list[tuple[str, float]] = field(default_factory=list)


class ImageDataset(Dataset):
    """Dataset for image classification."""
    
    SUPPORTED_FORMATS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}

    def __init__(
        self,
        dataframe: pd.DataFrame | None = None,
        img_dir: str | Path | None = None,
        transform: transforms.Compose | None = None,
        img_column: str | None = None,
        label_column: str | None = None,
        classes: list[str] | None = None,
        base_dir: str | Path | None = None,
        image_size: tuple[int, int] = (224, 224),
    ):
        self.img_paths: list[str] = []
        self.labels: list[int] = []
        self.transform = transform
        self.classes: list[str] = list(classes) if classes is not None else []
        self.image_size = tuple(image_size)

        if dataframe is not None and img_column and label_column:
            self._load_from_dataframe(dataframe, img_column, label_column, base_dir)
        elif img_dir is not None:
            self._load_from_directory(Path(img_dir))

    def _load_from_dataframe(
        self,
        df: pd.DataFrame,
        img_column: str,
        label_column: str,
        base_dir: str | Path | None = None,
    ) -> None:
        """Load data from a DataFrame."""
        for col in (img_column, label_column):
            if col not in df.columns:
                raise ValueError(f"Column '{col}' not found. Available: {list(df.columns)}")
        df = df.dropna(subset=[img_column, label_column])
        if not self.classes:
            self.classes = sorted(str(c) for c in df[label_column].unique())
        label_to_idx = {label: idx for idx, label in enumerate(self.classes)}

        for path, label in zip(df[img_column], df[label_column]):
            path = Path(str(path))
            # Relative paths are resolved against the CSV's folder when needed
            if base_dir is not None and not path.is_absolute() and not path.exists():
                path = Path(base_dir) / path
            self.img_paths.append(str(path))
            self.labels.append(label_to_idx[str(label)])

    def _load_from_directory(self, img_dir: Path) -> None:
        """Load data from a directory structure."""
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {img_dir}")
        found = sorted([
            d.name for d in img_dir.iterdir() 
            if d.is_dir() and not d.name.startswith(".")
        ])
        if not self.classes:
            self.classes = found
        
        label_to_idx = {label: idx for idx, label in enumerate(self.classes)}
        
        for label in found:
            if label not in label_to_idx:
                print(f"Warning: skipping folder '{label}' (not a training class)")
                continue
            label_dir = img_dir / label
            for img_file in sorted(label_dir.iterdir()):
                if img_file.is_file() and img_file.suffix.lower() in self.SUPPORTED_FORMATS:
                    self.img_paths.append(str(img_file))
                    self.labels.append(label_to_idx[label])

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path = self.img_paths[idx]
        
        try:
            image = Image.open(img_path).convert("RGB")
            label = self.labels[idx]
            
            if self.transform:
                image = self.transform(image)
            
            return image, torch.tensor(label, dtype=torch.long)
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a placeholder of the size the model expects
            placeholder = torch.zeros((3, *self.image_size))
            return placeholder, torch.tensor(self.labels[idx], dtype=torch.long)


def _replace_head(model: nn.Module, num_classes: int) -> nn.Module:
    """Swap the last Linear layer of a pretrained network for a new one."""
    for attr in ("fc", "classifier", "head", "heads"):
        layer = getattr(model, attr, None)
        if layer is None:
            continue
        if isinstance(layer, nn.Linear):
            setattr(model, attr, nn.Linear(layer.in_features, num_classes))
            return model
        if isinstance(layer, nn.Sequential):
            for i in range(len(layer) - 1, -1, -1):
                if isinstance(layer[i], nn.Linear):
                    layer[i] = nn.Linear(layer[i].in_features, num_classes)
                    return model
    if hasattr(model, "reset_classifier"):  # timm models
        model.reset_classifier(num_classes)
        return model
    raise ValueError(
        "Could not find the classification layer to replace; pass your own "
        "nn.Module with the right number of outputs via model=."
    )


def _head_parameters(model: nn.Module) -> list[nn.Parameter]:
    for attr in ("fc", "classifier", "head", "heads"):
        layer = getattr(model, attr, None)
        if isinstance(layer, nn.Module):
            return list(layer.parameters())
    if hasattr(model, "get_classifier"):
        return list(model.get_classifier().parameters())
    return []


class ImageClassifier(GuruModel):
    """
    Image classifier with multiple backbone architectures.

    Besides the built-in names (``resnet50``, ``mobilenet``, ``vit`` ...),
    ``model_name`` accepts any torchvision model (``"resnet18"``,
    ``"efficientnet_v2_s"``, ``"torchvision:regnet_y_400mf"``) and any timm /
    Hugging Face Hub model (``"timm:convnext_nano"``,
    ``"timm:hf-hub:timm/vit_small_patch16_224.augreg_in21k"``, needs
    ``pip install timm``). You can also pass your own ``nn.Module`` with
    ``model=``.
    
    Example:
        >>> classifier = ImageClassifier()
        >>> model, history = classifier.train(
        ...     train_dir="data/train",
        ...     epochs=10,
        ...     model_name="resnet50"
        ... )
        >>> predictions = classifier.predict("test_image.jpg", top_k=3)
    """

    gurulearn_type = "image"

    def __init__(self, device: str | None = None):
        self.history: TrainingHistory | None = None
        # "auto"/None picks NVIDIA CUDA, AMD ROCm, Apple MPS, Intel XPU or CPU
        self.device = get_device(device)
        self.classes: list[str] = []
        self.model: nn.Module | None = None
        self.input_size = (224, 224)
        self.transform: transforms.Compose | None = None
        self.model_name: str | None = None

    @staticmethod
    def _split_indices(labels: list[int], val_fraction: float = 0.2,
                       seed: int = 42) -> tuple[list[int], list[int]]:
        """Stratified train/validation split of sample indices."""
        idx = list(range(len(labels)))
        if len(idx) < 2:
            return idx, []
        counts = np.bincount(labels)
        n_val = max(1, int(round(val_fraction * len(idx))))
        stratify = labels if counts[counts > 0].min() >= 2 and n_val >= len(counts[counts > 0]) else None
        train_idx, val_idx = train_test_split(idx, test_size=n_val, random_state=seed,
                                              stratify=stratify)
        return list(train_idx), list(val_idx)

    def _get_optimal_workers(self) -> int:
        """Get optimal number of dataloader workers for the platform."""
        if os.name == "nt":  # Windows
            return 0  # Windows has issues with multiprocessing in DataLoader
        return min(4, os.cpu_count() or 1)

    def _build_simple_cnn(self, num_classes: int) -> nn.Module:
        """Build a simple CNN with adaptive pooling."""
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((7, 7)),  # Adaptive pooling for any input size
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def _build_vgg16(self, num_classes: int, finetune: bool, pretrained: bool = True) -> nn.Module:
        model = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
        if not finetune:
            for param in model.features.parameters():
                param.requires_grad = False
        model.classifier[-1] = nn.Linear(4096, num_classes)
        return model

    def _build_resnet50(self, num_classes: int, finetune: bool, pretrained: bool = True) -> nn.Module:
        model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        if not finetune:
            for param in model.parameters():
                param.requires_grad = False
        model.fc = nn.Sequential(
            nn.Linear(model.fc.in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
        # Unfreeze fc layers
        for param in model.fc.parameters():
            param.requires_grad = True
        return model

    def _build_mobilenet(self, num_classes: int, finetune: bool, pretrained: bool = True) -> nn.Module:
        model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        if not finetune:
            for param in model.features.parameters():
                param.requires_grad = False
        model.classifier[-1] = nn.Linear(model.last_channel, num_classes)
        return model

    def _build_inceptionv3(self, num_classes: int, finetune: bool, pretrained: bool = True) -> nn.Module:
        # Pretrained Inception weights require aux_logits=True at build time;
        # passing aux_logits=False raises in torchvision. Drop the aux head after.
        if pretrained:
            model = models.inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
        else:
            model = models.inception_v3(weights=None, aux_logits=True, init_weights=False)
        model.aux_logits = False
        model.AuxLogits = None
        if not finetune:
            for param in model.parameters():
                param.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        for param in model.fc.parameters():
            param.requires_grad = True
        return model

    def _build_densenet(self, num_classes: int, finetune: bool, pretrained: bool = True) -> nn.Module:
        model = models.densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        if not finetune:
            for param in model.features.parameters():
                param.requires_grad = False
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model

    def _build_efficientnet(self, num_classes: int, finetune: bool, pretrained: bool = True) -> nn.Module:
        model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        if not finetune:
            for param in model.features.parameters():
                param.requires_grad = False
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model

    def _build_convnext(self, num_classes: int, finetune: bool, pretrained: bool = True) -> nn.Module:
        model = models.convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        if not finetune:
            for param in model.features.parameters():
                param.requires_grad = False
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model

    def _build_vit(self, num_classes: int, finetune: bool, pretrained: bool = True) -> nn.Module:
        model = models.vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        if not finetune:
            for param in model.parameters():
                param.requires_grad = False
        model.heads[-1] = nn.Linear(model.heads[-1].in_features, num_classes)
        for param in model.heads.parameters():
            param.requires_grad = True
        return model

    def _select_model(
        self, 
        num_classes: int, 
        dataset_size: int, 
        model_name: ModelName | None = None,
        finetune: bool = False,
        pretrained: bool = True,
    ) -> nn.Module:
        """Select and build the appropriate model."""
        if model_name is None:
            model_name = self._auto_model_name(dataset_size)

        builders = {
            "simple_cnn": lambda: self._build_simple_cnn(num_classes),
            "vgg16": lambda: self._build_vgg16(num_classes, finetune, pretrained),
            "resnet50": lambda: self._build_resnet50(num_classes, finetune, pretrained),
            "mobilenet": lambda: self._build_mobilenet(num_classes, finetune, pretrained),
            "inceptionv3": lambda: self._build_inceptionv3(num_classes, finetune, pretrained),
            "densenet": lambda: self._build_densenet(num_classes, finetune, pretrained),
            "efficientnet": lambda: self._build_efficientnet(num_classes, finetune, pretrained),
            "convnext": lambda: self._build_convnext(num_classes, finetune, pretrained),
            "vit": lambda: self._build_vit(num_classes, finetune, pretrained),
        }
        
        self.model_name = model_name
        self.input_size = _INPUT_SIZES.get(model_name, self.input_size if model_name == "custom" else (224, 224))
        if model_name in builders:
            return builders[model_name]().to(self.device)
        return self._build_external(model_name, num_classes, finetune, pretrained).to(self.device)

    def _build_external(self, name: str, num_classes: int, finetune: bool,
                        pretrained: bool) -> nn.Module:
        """Build a torchvision (any name) or timm / Hugging Face model."""
        if name.startswith("timm:"):
            try:
                import timm
            except ImportError as e:
                raise ImportError("timm models need: pip install timm") from e
            model = timm.create_model(name[len("timm:"):], pretrained=pretrained,
                                      num_classes=num_classes)
            cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", {}) or {}
            size = cfg.get("input_size")
            if size and len(size) == 3:
                self.input_size = (int(size[1]), int(size[2]))
        else:
            tv_name = name[len("torchvision:"):] if name.startswith("torchvision:") else name
            if not hasattr(models, "get_model"):
                raise ValueError(f"Unknown model: {name}")
            try:
                model = models.get_model(tv_name, weights="DEFAULT" if pretrained else None)
            except (ValueError, KeyError) as e:
                builtin = ["simple_cnn", "vgg16", "resnet50", "mobilenet", "inceptionv3",
                           "densenet", "efficientnet", "convnext", "vit"]
                raise ValueError(
                    f"Unknown model: {name}. Use one of {builtin}, any torchvision "
                    f"model name, or 'timm:<name>'."
                ) from e
            if hasattr(model, "aux_logits"):
                model.aux_logits = False
                if hasattr(model, "AuxLogits"):
                    model.AuxLogits = None
            model = _replace_head(model, num_classes)
        if not finetune:
            for p in model.parameters():
                p.requires_grad = False
            head = _head_parameters(model)
            for p in head:
                p.requires_grad = True
            if not head:  # could not find the head: train everything
                for p in model.parameters():
                    p.requires_grad = True
        return model

    @staticmethod
    def _auto_model_name(dataset_size: int) -> str:
        """Pick an architecture from the dataset size."""
        if dataset_size < 1000:
            return "simple_cnn"
        if dataset_size < 5000:
            return "mobilenet"
        return "resnet50"

    def _train_epoch(
        self,
        model: nn.Module,
        loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        scaler: Any | None = None
    ) -> tuple[float, float]:
        """Train for one epoch."""
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            optimizer.zero_grad()

            # Mixed precision training
            if scaler is not None and is_gpu(self.device):
                with torch.autocast(device_type="cuda"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        return running_loss / max(len(loader), 1), correct / max(total, 1)

    def _evaluate(
        self,
        model: nn.Module,
        loader: DataLoader,
        criterion: nn.Module
    ) -> tuple[float, float]:
        """Evaluate model on a dataset."""
        if len(loader) == 0:
            return float("nan"), float("nan")
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, labels in loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        return running_loss / max(len(loader), 1), correct / max(total, 1)

    def train(
        self,
        train_dir: str | Path | None = None,
        test_dir: str | Path | None = None,
        csv_file: str | Path | None = None,
        img_column: str | None = None,
        label_column: str | None = None,
        epochs: int = 10,
        model_name: ModelName | None = None,
        finetune: bool = False,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        save_path: str | Path = "trained_model.pth",
        use_amp: bool = True,
        save_plots: bool = True,
        model: nn.Module | None = None,
        data: pd.DataFrame | None = None,
        class_weight: str | dict | None = None,
        augment: bool | transforms.Compose = True,
        image_size: tuple[int, int] | int | None = None,
        val_split: float = 0.2,
        patience: int | None = None,
        pretrained: bool = True,
    ) -> tuple[nn.Module, TrainingHistory]:
        """
        Train an image classification model.
        
        Args:
            train_dir: Directory with training images in class folders
            test_dir: Directory with test images (optional)
            csv_file: CSV file with image paths and labels
            img_column: Column name for image paths in CSV
            label_column: Column name for labels in CSV
            epochs: Number of training epochs
            model_name: Model architecture to use
            finetune: Whether to finetune all layers
            batch_size: Training batch size
            learning_rate: Learning rate
            save_path: Path to save the trained model
            use_amp: Use automatic mixed precision (CUDA only)
            save_plots: Whether to save training plots
            model: Your own ``nn.Module`` (output size = number of classes)
            data: A DataFrame with image paths and labels (instead of csv_file)
            class_weight: ``"balanced"`` to up-weight rare classes, or a
                dict ``{class_name: weight}``
            augment: True for the default augmentation, False for none, or
                your own torchvision transform
            image_size: Input size, e.g. 224 or (256, 256)
            val_split: Fraction held out for validation when no test_dir
            patience: Stop early after this many epochs without improvement
            pretrained: Start from ImageNet weights
            
        Returns:
            Tuple of (trained model, training history)
        """
        # 1. Index the data (transforms are attached once the input size is known)
        if csv_file is not None or data is not None:
            if not img_column or not label_column:
                raise ValueError("img_column and label_column are required with csv_file / data")
            if data is not None:
                df = data
                base_dir = Path(csv_file).resolve().parent if csv_file else None
            else:
                from .io import read

                df = read(csv_file)
                base_dir = Path(csv_file).resolve().parent
            full = ImageDataset(dataframe=df, img_column=img_column,
                                label_column=label_column, base_dir=base_dir)
            self.classes = full.classes
            train_idx, val_idx = self._split_indices(full.labels, val_split)
            train_base = full
            val_base = ImageDataset(dataframe=df, img_column=img_column,
                                    label_column=label_column, base_dir=base_dir,
                                    classes=self.classes)
        else:
            if not train_dir:
                raise ValueError("Either train_dir or csv_file must be provided")
            train_base = ImageDataset(img_dir=train_dir)
            self.classes = train_base.classes
            if test_dir and Path(test_dir).exists():
                # Use the training class list so label ids line up
                val_base = ImageDataset(img_dir=test_dir, classes=self.classes)
                train_idx = list(range(len(train_base)))
                val_idx = list(range(len(val_base)))
            else:
                val_base = ImageDataset(img_dir=train_dir, classes=self.classes)
                train_idx, val_idx = self._split_indices(train_base.labels, val_split)

        if len(train_idx) == 0:
            raise ValueError("No training images found!")
        if len(self.classes) < 2:
            raise ValueError(f"Need at least 2 classes, found {len(self.classes)}: {self.classes}")

        # 2. Pick the architecture; this fixes the input size (e.g. 299 for Inception)
        if model is not None:
            model_name = "custom"
        elif model_name is None:
            model_name = self._auto_model_name(len(train_idx))
        if isinstance(image_size, int):
            image_size = (image_size, image_size)
        self.input_size = tuple(image_size) if image_size else _INPUT_SIZES.get(model_name, (224, 224))
        if model is None and not image_size and str(model_name).startswith("timm:"):
            # timm models know their own input size; build first to read it
            self.model = self._select_model(len(self.classes), len(train_idx), model_name,
                                            finetune, pretrained)

        # 3. Transforms: augmentation for training only
        if isinstance(augment, transforms.Compose):
            self.transform = augment
        elif augment:
            self.transform = transforms.Compose([
                transforms.Resize(self.input_size),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
            ])
        else:
            self.transform = _eval_transform(self.input_size)
        val_transform = _eval_transform(self.input_size)
        train_base.transform, train_base.image_size = self.transform, self.input_size
        val_base.transform, val_base.image_size = val_transform, self.input_size

        train_dataset = Subset(train_base, train_idx)
        val_dataset = Subset(val_base, val_idx)

        num_workers = self._get_optimal_workers()
        pin = is_gpu(self.device)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=pin)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                                num_workers=num_workers, pin_memory=pin)

        print(f"Device: {device_label(self.device)}")
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
        print(f"Classes ({len(self.classes)}): {self.classes}")

        # Build model
        if model is not None:
            self.model = model.to(self.device)
            self.model_name = "custom"
        elif not (str(model_name).startswith("timm:") and not image_size and self.model is not None
                  and self.model_name == model_name):
            self.model = self._select_model(len(self.classes), len(train_dataset), model_name,
                                            finetune, pretrained)
            if image_size:
                self.input_size = tuple(image_size)
        
        # Training setup
        weight = None
        if class_weight is not None:
            counts = np.bincount([train_base.labels[i] for i in train_idx],
                                 minlength=len(self.classes)).astype(float)
            if class_weight == "balanced":
                w = counts.sum() / (len(self.classes) * np.maximum(counts, 1))
            elif isinstance(class_weight, dict):
                w = np.array([float(class_weight.get(c, 1.0)) for c in self.classes])
            else:
                raise ValueError("class_weight must be 'balanced' or a dict")
            weight = torch.tensor(w, dtype=torch.float32, device=self.device)
        criterion = nn.CrossEntropyLoss(weight=weight)
        optimizer = optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=learning_rate,
            weight_decay=0.01
        )
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
        
        # Mixed precision scaler
        scaler = _make_grad_scaler() if use_amp and is_gpu(self.device) else None

        # Training loop
        history = TrainingHistory()
        best_model_state = None
        epochs_without_improvement = 0

        for epoch in range(epochs):
            train_loss, train_acc = self._train_epoch(self.model, train_loader, criterion, optimizer, scaler)
            val_loss, val_acc = self._evaluate(self.model, val_loader, criterion)
            has_val = not np.isnan(val_acc)
            
            scheduler.step(val_loss if has_val else train_loss)
            
            history.train_loss.append(train_loss)
            history.train_acc.append(train_acc)
            history.val_loss.append(val_loss)
            history.val_acc.append(val_acc)
            
            score = val_acc if has_val else train_acc
            if best_model_state is None or score > history.best_val_acc:
                epochs_without_improvement = 0
                history.best_val_acc = score
                # Deep copy: state_dict() returns live references to the
                # weights, so a shallow .copy() keeps changing as training runs.
                best_model_state = {
                    k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                }
            
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            if best_model_state is not None and score < history.best_val_acc:
                epochs_without_improvement += 1
            if patience is not None and epochs_without_improvement >= patience:
                print(f"Early stopping: no improvement for {patience} epochs.")
                break

        # Load best weights
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            print(f"\nBest validation accuracy: {history.best_val_acc:.4f}")

        self.history = history
        self._val_loader = val_loader

        # Save model
        if save_path:
            self.save_model(save_path)

        # Save plots
        if save_plots:
            self._save_plots(history, val_loader, Path(save_path or ".").parent or Path("."))

        return self.model, history

    # ------------------------------------------------------------------
    # Unified API
    # ------------------------------------------------------------------
    @property
    def is_fitted(self) -> bool:
        return self.model is not None

    def fit(self, data: Any, target: str | None = None, image_column: str | None = None,
            **kwargs: Any) -> "ImageClassifier":
        """Train and return self.

        ``data`` is a folder with one sub-folder per class, or a CSV / Excel
        file or DataFrame with an image path column (``image_column``) and a
        label column (``target``). Other options are those of :meth:`train`;
        ``save_path`` defaults to None here (call :meth:`save`).
        """
        kwargs.setdefault("save_path", None)
        kwargs.setdefault("save_plots", False)
        if isinstance(data, pd.DataFrame):
            self.train(data=data, img_column=image_column or _guess_image_column(data),
                       label_column=target, **kwargs)
        elif data is not None and Path(str(data)).is_dir():
            self.train(train_dir=data, **kwargs)
        else:
            from .io import read

            df = read(data)
            self.train(csv_file=data, img_column=image_column or _guess_image_column(df),
                       label_column=target, **kwargs)
        return self

    def evaluate(self, data: Any = None, target: str | None = None,
                 image_column: str | None = None, batch_size: int = 32) -> dict[str, Any]:
        """Accuracy, F1 and a per-class report on a labelled folder / CSV / DataFrame.

        With no data, evaluates on the validation split from training.
        """
        from sklearn.metrics import accuracy_score, classification_report, f1_score

        if self.model is None:
            raise ValueError("No model loaded.")
        if data is None:
            loader = getattr(self, "_val_loader", None)
            if loader is None:
                raise ValueError("Pass data= to evaluate.")
        else:
            if isinstance(data, pd.DataFrame) or not Path(str(data)).is_dir():
                if isinstance(data, pd.DataFrame):
                    df, base = data, None
                else:
                    from .io import read

                    df, base = read(data), Path(data).resolve().parent
                ds = ImageDataset(dataframe=df, img_column=image_column or _guess_image_column(df),
                                  label_column=target, classes=self.classes, base_dir=base)
            else:
                ds = ImageDataset(img_dir=data, classes=self.classes)
            ds.transform, ds.image_size = _eval_transform(self.input_size), self.input_size
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        self.model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for inputs, labels in loader:
                out = self.model(inputs.to(self.device))
                ps.extend(out.argmax(1).cpu().numpy().tolist())
                ys.extend(labels.numpy().tolist())
        if not ys:
            raise ValueError("No labelled images found to evaluate.")
        return {
            "accuracy": float(accuracy_score(ys, ps)),
            "f1": float(f1_score(ys, ps, average="weighted", zero_division=0)),
            "n_samples": len(ys),
            "report": classification_report(ys, ps, labels=list(range(len(self.classes))),
                                            target_names=self.classes, zero_division=0),
        }

    def save(self, path: str | Path) -> Path:
        """Save weights (``.pth``) plus a ``.json`` with classes and architecture."""
        if self.model is None:
            raise ValueError("Nothing to save.")
        self.save_model(path)
        return Path(path)

    def input_schema(self) -> list[dict[str, Any]]:
        return [{"name": "image", "type": "image"}]

    def summary(self) -> dict[str, Any]:
        return {
            "type": self.gurulearn_type,
            "model": self.model_name,
            "classes": list(self.classes),
            "input_size": list(self.input_size),
            "best_val_acc": self.history.best_val_acc if self.history else None,
        }

    def _save_plots(self, history: TrainingHistory, val_loader: DataLoader, output_dir: Path) -> None:
        """Save training plots and confusion matrix."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Training curves
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        axes[0].plot(history.train_acc, label="Train")
        axes[0].plot(history.val_acc, label="Validation")
        axes[0].set_title("Accuracy")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()
        
        axes[1].plot(history.train_loss, label="Train")
        axes[1].plot(history.val_loss, label="Validation")
        axes[1].set_title("Loss")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig(output_dir / "training_history.png", dpi=150)
        plt.close()

        # Confusion matrix
        self.model.eval()
        all_labels = []
        all_preds = []
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(self.device)
                outputs = self.model(inputs)
                _, preds = torch.max(outputs, 1)
                all_labels.extend(labels.numpy())
                all_preds.extend(preds.cpu().numpy())
        
        if not all_labels:
            return
        cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(self.classes))))
        plt.figure(figsize=(10, 8))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=self.classes)
        disp.plot(cmap="Blues")
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
        plt.close()

    def save_model(self, save_path: str | Path) -> None:
        """Save the model and metadata."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save(self.model.state_dict(), save_path)
        
        # Save metadata
        info = {
            "classes": self.classes,
            "input_size": list(self.input_size),
            "model_name": self.model_name,
        }
        info_path = save_path.with_suffix(".json")
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        
        print(f"Model saved to {save_path}")

    @hybridmethod
    def load(cls, model_path: str | Path, model: nn.Module | None = None,  # type: ignore[misc]
             device: str | None = None) -> "ImageClassifier":
        """``ImageClassifier.load(path)`` returns a ready-to-use classifier.

        (On an instance, ``clf.load(path)`` keeps its old behaviour and
        returns the ``nn.Module``.)
        """
        obj = cls(device=device)
        obj._load_weights(model_path, model=model)
        return obj

    @load.instancemethod
    def load(  # noqa: F811
        self,
        model_path: str | Path,
        model_name: ModelName | None = None,
        num_classes: int | None = None,
        model: nn.Module | None = None,
    ) -> nn.Module:
        return self._load_weights(model_path, model_name, num_classes, model)

    def _load_weights(
        self, 
        model_path: str | Path, 
        model_name: ModelName | None = None,
        num_classes: int | None = None,
        model: nn.Module | None = None,
    ) -> nn.Module:
        """
        Load a trained model.
        
        Args:
            model_path: Path to the saved model
            model_name: Model architecture (inferred from metadata if available)
            num_classes: Number of classes (required if metadata not available)
            
        Returns:
            Loaded model
        """
        model_path = Path(model_path)
        info_path = model_path.with_suffix(".json")
        
        if info_path.exists():
            with open(info_path, encoding="utf-8") as f:
                info = json.load(f)
            self.classes = info["classes"]
            num_classes = len(self.classes)
            model_name = model_name or info.get("model_name")
            if info.get("input_size"):
                self.input_size = tuple(info["input_size"])
        elif num_classes is None:
            raise ValueError("num_classes required when metadata file is not available")

        state_dict = torch.load(model_path, map_location=self.device, weights_only=True)

        if model is not None or model_name == "custom":
            if model is None:
                raise ValueError("This file holds a custom network: pass it with model=")
            model.load_state_dict(state_dict)
            self.model = model.to(self.device).eval()
            self.model_name = "custom"
            self.transform = _eval_transform(self.input_size)
            print(f"Model loaded from {model_path}")
            return self.model

        saved_size = self.input_size
        if model_name is not None:
            candidates = [model_name]
        else:
            # Files saved by older versions did not record the architecture:
            # find the one whose weights match.
            candidates = ["simple_cnn", "mobilenet", "resnet50", "vgg16", "inceptionv3",
                          "densenet", "efficientnet", "convnext", "vit"]

        last_error: Exception | None = None
        for candidate in candidates:
            try:
                # No need to download ImageNet weights: they are overwritten
                model = self._select_model(num_classes, 0, candidate, pretrained=False)
                model.load_state_dict(state_dict)
            except (RuntimeError, ValueError) as e:
                last_error = e
                continue
            self.model = model
            if info_path.exists():
                self.input_size = saved_size
            break
        else:
            raise RuntimeError(
                f"Could not load weights from {model_path} into {candidates}: {last_error}"
            )
        self.model.eval()
        self.transform = _eval_transform(self.input_size)
        
        print(f"Model loaded from {model_path}")
        return self.model

    def predict(
        self, 
        image_path: Any = None,
        image: Image.Image | np.ndarray | None = None,
        top_k: int = 1
    ) -> PredictionResult | list[PredictionResult]:
        """
        Predict class for an image.
        
        Args:
            image_path: Path to the image file
            image: PIL Image (alternative to image_path)
            top_k: Number of top predictions to return
            
        Returns:
            PredictionResult with predictions
        """
        if self.model is None:
            raise ValueError("No model loaded. Call load() first.")
        
        if image_path is None and image is None:
            raise ValueError("Either image_path or image must be provided")
        if isinstance(image_path, (list, tuple)):
            return [self.predict(p, top_k=top_k) for p in image_path]
        if isinstance(image_path, (Image.Image, np.ndarray)):
            image, image_path = image_path, None
        if isinstance(image, np.ndarray):
            arr = image
            if arr.dtype != np.uint8:
                arr = np.clip(arr * (255 if arr.max() <= 1.0 else 1), 0, 255).astype(np.uint8)
            image = Image.fromarray(arr)
        
        if image_path is not None:
            image = Image.open(image_path)
        image = image.convert("RGB")  # grayscale / RGBA / palette images
        
        # Always predict with the deterministic eval transform: self.transform
        # holds the random training augmentation right after train().
        eval_tf = _eval_transform(self.input_size)
        input_tensor = eval_tf(image).unsqueeze(0).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(output, dim=1)[0]
        
        top_probs, top_indices = torch.topk(
            probabilities, max(1, min(top_k, probabilities.numel()))
        )
        
        top_predictions = []
        for prob, idx in zip(top_probs.cpu().numpy(), top_indices.cpu().numpy()):
            class_name = self.classes[idx] if idx < len(self.classes) else f"Class {idx}"
            top_predictions.append((class_name, float(prob)))
        
        best_class, best_prob = top_predictions[0]
        best_idx = int(top_indices[0].cpu().numpy())
        
        return PredictionResult(
            class_name=best_class,
            probability=best_prob,
            class_index=best_idx,
            top_k=top_predictions
        )

    def export_onnx(self, save_path: str | Path, opset_version: int = 14) -> None:
        """
        Export model to ONNX format.
        
        Args:
            save_path: Path to save the ONNX model
            opset_version: ONNX opset version
        """
        if self.model is None:
            raise ValueError("No model to export")
        
        self.model.eval()
        dummy_input = torch.randn(1, 3, *self.input_size).to(self.device)
        
        kwargs: dict[str, Any] = dict(
            opset_version=opset_version,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        )
        # torch>=2.9 defaults to the dynamo exporter, which needs onnxscript
        # and ignores dynamic_axes; keep the classic exporter.
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            kwargs["dynamo"] = False
        torch.onnx.export(self.model, dummy_input, str(save_path), **kwargs)
        print(f"ONNX model exported to {save_path}")


def _guess_image_column(df: pd.DataFrame) -> str:
    """Find the column that holds image file paths."""
    from .io import IMAGE_EXTENSIONS

    for col in df.columns:
        values = df[col].dropna().astype(str).head(50)
        if len(values) and values.str.lower().str.endswith(tuple(IMAGE_EXTENSIONS)).mean() > 0.5:
            return col
    raise ValueError("Could not find the image path column; pass image_column=")
