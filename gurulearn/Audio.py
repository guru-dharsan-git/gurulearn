"""
Audio - Audio classification with deep learning.

Provides training and inference for audio classification using CNN-LSTM models.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

import librosa
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Handle Keras import for different TensorFlow versions
try:
    # Standalone Keras (Keras 3 ships with TensorFlow 2.16+)
    import keras
    from keras import layers, Model, optimizers, callbacks
except ImportError:
    # Older TensorFlow with bundled Keras 2
    from tensorflow import keras
    from tensorflow.keras import layers, Model, optimizers, callbacks

from .base import GuruModel, hybridmethod

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
_METADATA_FILE = "audio_metadata.json"


def _pad_or_truncate(features: list[np.ndarray], length: int) -> np.ndarray:
    """Stack (time, n_features) arrays into (n, length, n_features), zero padded at the end."""
    n_feat = features[0].shape[1]
    out = np.zeros((len(features), length, n_feat), dtype=np.float32)
    for i, feat in enumerate(features):
        t = min(length, feat.shape[0])
        out[i, :t] = feat[:t]
    return out


@dataclass
class PredictionResult:
    """Result from audio prediction."""
    label: str
    class_index: int
    confidence: float
    all_probabilities: np.ndarray


@dataclass
class TrainingHistory:
    """Training history and metrics."""
    train_accuracy: list[float]
    val_accuracy: list[float]
    train_loss: list[float]
    val_loss: list[float]
    test_accuracy: float
    test_loss: float


class AudioRecognition(GuruModel):
    """
    Audio classification using CNN-LSTM architecture.
    
    Args:
        sample_rate: Audio sample rate for processing (default: 16000)
        n_mfcc: Number of MFCC coefficients to extract (default: 20)
        
    Example:
        >>> model = AudioRecognition()
        >>> model.audiotrain("data/audio", epochs=50, model_dir="models")
        >>> result = model.predict("test.wav", model_dir="models")
        >>> print(f"Predicted: {result.label} ({result.confidence:.2%})")
    """

    gurulearn_type = "audio"

    def __init__(self, sample_rate: int = 16000, n_mfcc: int = 20):
        self.model: Model | None = None
        self.history: TrainingHistory | None = None
        self.le = LabelEncoder()
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self._label_mapping: dict[str, str] = {}
        self._feature_mean: np.ndarray | None = None
        self._feature_std: np.ndarray | None = None
        self._max_length: int | None = None

    def extract_features(self, audio_signal: np.ndarray, sr: int | None = None) -> np.ndarray:
        """
        Extract audio features (MFCCs, chroma, spectral contrast).
        
        Args:
            audio_signal: Audio waveform
            sr: Sample rate (uses self.sample_rate if None)
            
        Returns:
            Combined feature array of shape (time_steps, n_features)
        """
        sr = sr or self.sample_rate
        
        mfccs = librosa.feature.mfcc(y=audio_signal, sr=sr, n_mfcc=self.n_mfcc)
        chroma = librosa.feature.chroma_stft(y=audio_signal, sr=sr)
        spectral_contrast = librosa.feature.spectral_contrast(y=audio_signal, sr=sr)
        
        combined_features = np.concatenate([mfccs, chroma, spectral_contrast], axis=0)
        return combined_features.T.astype(np.float32)

    def _normalize(self, X: np.ndarray, lengths: np.ndarray | None = None) -> np.ndarray:
        """Standardise each feature with statistics computed on the training set.

        MFCCs are in the hundreds while chroma lies in [0, 1]; without
        scaling the network effectively ignores the small features.
        """
        if self._feature_mean is None or self._feature_std is None:
            return X
        X = (X - self._feature_mean) / self._feature_std
        if lengths is not None:  # keep the padding at exactly zero
            for i, n in enumerate(lengths):
                X[i, n:] = 0.0
        return X.astype(np.float32)

    def augment_audio(self, signal: np.ndarray, sr: int) -> list[np.ndarray]:
        """
        Apply audio augmentation techniques.
        
        Args:
            signal: Original audio signal
            sr: Sample rate
            
        Returns:
            List of augmented audio signals
        """
        augmented = []
        
        # Time stretching
        rate = np.random.uniform(0.8, 1.2)
        stretched = librosa.effects.time_stretch(signal, rate=rate)
        augmented.append(stretched)
        
        # Pitch shifting
        n_steps = np.random.randint(-2, 3)
        pitched = librosa.effects.pitch_shift(signal, sr=sr, n_steps=n_steps)
        augmented.append(pitched)
        
        # Adding noise
        noise = np.random.normal(0, 0.005, len(signal))
        noisy = signal + noise
        augmented.append(noisy.astype(np.float32))
        
        return augmented

    def _list_files(self, data_dir: str | Path) -> tuple[list[Path], list[str]]:
        """List audio files and their class labels (one sub-folder per class)."""
        data_dir = Path(data_dir)
        if not data_dir.is_dir():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
        files: list[Path] = []
        labels: list[str] = []
        for label_dir in sorted(data_dir.iterdir()):
            if not label_dir.is_dir() or label_dir.name.startswith("."):
                continue
            for audio_file in sorted(label_dir.iterdir()):
                if audio_file.is_file() and audio_file.suffix.lower() in AUDIO_EXTENSIONS:
                    files.append(audio_file)
                    labels.append(label_dir.name)
        return files, labels

    def _features_for_files(
        self,
        files: list[Path],
        labels: list[str],
        augment: bool,
    ) -> tuple[list[np.ndarray], list[str]]:
        """Extract features for files, optionally adding augmented copies."""
        X: list[np.ndarray] = []
        y: list[str] = []
        for audio_file, label in zip(files, labels):
            try:
                signal, sr = librosa.load(str(audio_file), sr=self.sample_rate)
                if signal.size == 0:
                    raise ValueError("empty audio")
                X.append(self.extract_features(signal, sr))
                y.append(label)
                if augment:
                    for aug_signal in self.augment_audio(signal, sr):
                        X.append(self.extract_features(aug_signal, sr))
                        y.append(label)
            except Exception as e:
                print(f"Warning: Could not process {audio_file}: {e}")
        return X, y

    def load_data_with_augmentation(
        self, 
        data_dir: str | Path,
        augment: bool = True
    ) -> tuple[list[np.ndarray], np.ndarray]:
        """
        Load audio data from directory with optional augmentation.
        
        Args:
            data_dir: Directory with subdirectories for each class
            augment: Whether to apply augmentation
            
        Returns:
            Tuple of (features list, labels array)
        """
        files, labels = self._list_files(data_dir)
        X, y = self._features_for_files(files, labels, augment)
        return X, np.array(y)

    def _build_model(self, input_shape: tuple[int, int], num_classes: int) -> Model:
        """Build the CNN-LSTM model architecture."""
        inputs = layers.Input(shape=input_shape)
        
        # CNN layers
        x = layers.Conv1D(64, kernel_size=3, activation="relu", padding="same")(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(pool_size=2)(x)
        
        x = layers.Conv1D(128, kernel_size=3, activation="relu", padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(pool_size=2)(x)
        
        # Bidirectional LSTM layers
        x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.3))(x)
        x = layers.Bidirectional(layers.LSTM(64, dropout=0.3))(x)
        
        # Dense layers
        x = layers.Dense(256, activation="relu", kernel_regularizer=keras.regularizers.l2(0.002))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.6)(x)
        
        x = layers.Dense(128, activation="relu", kernel_regularizer=keras.regularizers.l2(0.002))(x)
        x = layers.Dropout(0.5)(x)
        
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        
        return Model(inputs=inputs, outputs=outputs)

    def audiotrain(
        self,
        data_path: str | Path,
        epochs: int = 50,
        batch_size: int = 32,
        test_size: float = 0.2,
        learning_rate: float = 0.001,
        model_dir: str | Path = "model_folder",
        augment: bool = True,
        save_plots: bool = True
    ) -> TrainingHistory:
        """
        Train the audio classification model.
        
        Args:
            data_path: Directory containing audio data organized by class
            epochs: Number of training epochs
            batch_size: Training batch size
            test_size: Fraction of data for testing
            learning_rate: Initial learning rate
            model_dir: Directory to save the trained model
            augment: Whether to apply data augmentation
            save_plots: Whether to save training plots
            
        Returns:
            TrainingHistory with training metrics
        """
        np.random.seed(42)
        
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        # Load and prepare data
        print("Loading and processing audio data...")
        files, file_labels = self._list_files(data_path)
        if not files:
            raise ValueError(f"No audio files found in {data_path}")

        self.le.fit(file_labels)
        num_classes = len(self.le.classes_)
        if num_classes < 2:
            raise ValueError(f"Need at least 2 classes, found {list(self.le.classes_)}")

        # Split *files* before augmenting. Augmented copies of a clip are
        # near-duplicates, so splitting afterwards leaks test clips into
        # training and inflates the test accuracy.
        idx = np.arange(len(files))
        counts = np.bincount(self.le.transform(file_labels))
        n_test = int(np.ceil(test_size * len(files)))
        stratify = file_labels if counts.min() >= 2 and n_test >= num_classes else None
        train_idx, test_idx = train_test_split(
            idx, test_size=test_size, random_state=42, stratify=stratify
        )
        X_train_list, y_train_raw = self._features_for_files(
            [files[i] for i in train_idx], [file_labels[i] for i in train_idx], augment
        )
        X_test_list, y_test_raw = self._features_for_files(
            [files[i] for i in test_idx], [file_labels[i] for i in test_idx], False
        )
        if not X_train_list or not X_test_list:
            raise ValueError("Not enough readable audio files to build train and test sets.")

        print(f"Loaded {len(X_train_list)} training samples (with augmentation) and "
              f"{len(X_test_list)} test samples across {num_classes} classes")
        print(f"Classes: {list(self.le.classes_)}")

        y_train = self.le.transform(y_train_raw)
        y_test = self.le.transform(y_test_raw)

        # Pad sequences to the longest training clip
        max_length = max(len(feat) for feat in X_train_list)
        self._max_length = max_length
        train_lengths = np.array([min(len(f), max_length) for f in X_train_list])
        test_lengths = np.array([min(len(f), max_length) for f in X_test_list])
        X_train = _pad_or_truncate(X_train_list, max_length)
        X_test = _pad_or_truncate(X_test_list, max_length)

        # Feature standardisation, fit on real (unpadded) training frames only
        frames = np.concatenate([f[:max_length] for f in X_train_list], axis=0)
        self._feature_mean = frames.mean(axis=0).astype(np.float32)
        self._feature_std = (frames.std(axis=0) + 1e-6).astype(np.float32)
        X_train = self._normalize(X_train, train_lengths)
        X_test = self._normalize(X_test, test_lengths)

        # Build model
        input_shape = (max_length, X_train.shape[2])
        self.model = self._build_model(input_shape, num_classes)

        # Learning rate schedule
        lr_schedule = optimizers.schedules.ExponentialDecay(
            initial_learning_rate=learning_rate,
            decay_steps=100,
            decay_rate=0.9
        )
        optimizer = optimizers.Adam(learning_rate=lr_schedule)

        self.model.compile(
            optimizer=optimizer,
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

        # Callbacks
        training_callbacks = [
            callbacks.EarlyStopping(
                monitor="val_accuracy", 
                patience=10, 
                restore_best_weights=True
            ),
            callbacks.ReduceLROnPlateau(
                monitor="val_loss", 
                factor=0.5, 
                patience=5, 
                min_lr=1e-5
            )
        ]

        # Train (shuffle first: validation_split takes the *last* 20% of rows)
        from .device import _tensorflow_info
        tf_info = _tensorflow_info()
        if tf_info.get("gpus"):
            print(f"Device: TensorFlow GPU ({tf_info['backend']}: {', '.join(tf_info['gpus'])})")
        else:
            print("Device: CPU (for an AMD GPU install tensorflow-rocm, for NVIDIA tensorflow[and-cuda])")
        print("\nStarting training...")
        order = np.random.permutation(len(X_train))
        X_train, y_train = X_train[order], y_train[order]
        use_val = len(X_train) >= 5
        if not use_val:
            for cb in training_callbacks:
                if hasattr(cb, "monitor"):
                    cb.monitor = cb.monitor.replace("val_", "")
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2 if use_val else 0.0,
            callbacks=training_callbacks,
            verbose=1
        )

        # Evaluate
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        test_loss, test_accuracy = float(test_loss), float(test_accuracy)
        print(f"\nTest Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")

        # Classification report
        y_pred = self.model.predict(X_test, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        print("\nClassification Report:")
        print(classification_report(
            y_test, y_pred_classes,
            labels=np.arange(num_classes),
            target_names=[str(c) for c in self.le.classes_],
            zero_division=0,
        ))

        # Save plots
        if save_plots:
            self._save_training_plots(history, y_test, y_pred_classes, model_dir)

        # Save model
        self._save_model(model_dir)

        hist = history.history
        return TrainingHistory(
            train_accuracy=[float(v) for v in hist.get("accuracy", [])],
            val_accuracy=[float(v) for v in hist.get("val_accuracy", [])],
            train_loss=[float(v) for v in hist.get("loss", [])],
            val_loss=[float(v) for v in hist.get("val_loss", [])],
            test_accuracy=test_accuracy,
            test_loss=test_loss
        )

    def _save_training_plots(
        self, 
        history, 
        y_test: np.ndarray, 
        y_pred: np.ndarray,
        output_dir: Path
    ) -> None:
        """Save training history and confusion matrix plots."""
        import matplotlib.pyplot as plt
        import seaborn as sns

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred, labels=np.arange(len(self.le.classes_)))
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=self.le.classes_, yticklabels=self.le.classes_)
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
        plt.close()

        # Training history
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(history.history.get("accuracy", []), label="Training Accuracy")
        plt.plot(history.history.get("val_accuracy", []), label="Validation Accuracy")
        plt.title("Model Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(history.history.get("loss", []), label="Training Loss")
        plt.plot(history.history.get("val_loss", []), label="Validation Loss")
        plt.title("Model Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(output_dir / "training_history.png", dpi=150)
        plt.close()

    def _save_model(self, model_dir: Path) -> None:
        """Save model and label mapping."""
        # Save model in native Keras format
        model_path = model_dir / "audio_recognition_model.keras"
        self.model.save(model_path)

        # Save label mapping
        label_mapping = {str(i): str(label) for i, label in enumerate(self.le.classes_)}
        mapping_path = model_dir / "label_mapping.json"
        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump(label_mapping, f, indent=2)
        self._label_mapping = label_mapping

        # Everything predict() needs to reproduce the training features
        metadata = {
            "sample_rate": self.sample_rate,
            "n_mfcc": self.n_mfcc,
            "max_length": self._max_length,
            "feature_mean": None if self._feature_mean is None else self._feature_mean.tolist(),
            "feature_std": None if self._feature_std is None else self._feature_std.tolist(),
        }
        with open(model_dir / _METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        print(f"Model saved to {model_path}")

    def _load_model(self, model_dir: str | Path) -> None:
        """Load model and label mapping."""
        model_dir = Path(model_dir)
        
        # Try new format first, fall back to legacy .h5
        model_path = model_dir / "audio_recognition_model.keras"
        if not model_path.exists():
            model_path = model_dir / "audio_recognition_model.h5"
        
        if not model_path.exists():
            raise FileNotFoundError(f"No trained audio model found in {model_dir}")
        self.model = keras.models.load_model(model_path)
        
        mapping_path = model_dir / "label_mapping.json"
        with open(mapping_path, "r", encoding="utf-8") as f:
            self._label_mapping = json.load(f)

        # Models saved by older versions have no metadata (no normalisation)
        meta_path = model_dir / _METADATA_FILE
        self._feature_mean = self._feature_std = None
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.sample_rate = meta.get("sample_rate", self.sample_rate)
            self.n_mfcc = meta.get("n_mfcc", self.n_mfcc)
            self._max_length = meta.get("max_length")
            if meta.get("feature_mean") is not None:
                self._feature_mean = np.asarray(meta["feature_mean"], dtype=np.float32)
                self._feature_std = np.asarray(meta["feature_std"], dtype=np.float32)

    # ------------------------------------------------------------------
    # Unified API
    # ------------------------------------------------------------------
    @property
    def is_fitted(self) -> bool:
        return self.model is not None

    def fit(self, data: str | Path, target: str | None = None, **kwargs: Any) -> "AudioRecognition":
        """Train on a folder with one sub-folder per class. Returns self.

        Options are those of :meth:`audiotrain` (``epochs``, ``model_dir`` ...).
        """
        self.history = self.audiotrain(data, **kwargs)
        return self

    def evaluate(self, data: str | Path, target: str | None = None) -> dict[str, Any]:
        """Accuracy and per-class report on a labelled folder of audio files."""
        from sklearn.metrics import accuracy_score, f1_score

        if self.model is None:
            raise ValueError("No model loaded.")
        files, labels = self._list_files(data)
        preds, truth = [], []
        for f, label in zip(files, labels):
            preds.append(self.predict(f).label)
            truth.append(str(label))
        return {
            "accuracy": float(accuracy_score(truth, preds)),
            "f1": float(f1_score(truth, preds, average="weighted", zero_division=0)),
            "n_samples": len(truth),
            "report": classification_report(truth, preds, zero_division=0),
        }

    def save(self, path: str | Path) -> Path:
        """Save the model into the folder ``path``."""
        if self.model is None:
            raise ValueError("Nothing to save.")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._save_model(path)
        return path

    @hybridmethod
    def load(cls, path: str | Path) -> "AudioRecognition":  # type: ignore[misc]
        """``AudioRecognition.load(folder)`` returns a trained model."""
        obj = cls()
        obj._load_model(path)
        return obj

    @load.instancemethod
    def load(self, path: str | Path) -> "AudioRecognition":  # noqa: F811
        self._load_model(path)
        return self

    def input_schema(self) -> list[dict[str, Any]]:
        return [{"name": "audio", "type": "audio"}]

    def summary(self) -> dict[str, Any]:
        return {"type": self.gurulearn_type,
                "classes": [self._label_mapping[k] for k in sorted(self._label_mapping, key=int)]
                if self._label_mapping else [],
                "sample_rate": self.sample_rate, "n_mfcc": self.n_mfcc}

    def predict(self, input_wav: str | Path | list, model_dir: str | Path = "model_folder") -> PredictionResult:
        """
        Predict the class of an audio file.
        
        Args:
            input_wav: Path to the audio file
            model_dir: Directory containing the trained model
            
        Returns:
            PredictionResult with label, class index, confidence, and probabilities
        """
        if isinstance(input_wav, (list, tuple)):
            return self.predict_batch(list(input_wav), model_dir)
        if self.model is None or not self._label_mapping:
            self._load_model(model_dir)

        # Load and extract features
        signal, sr = librosa.load(str(input_wav), sr=self.sample_rate)
        features = self.extract_features(signal, sr)
        
        # Pad / truncate to the model's expected input length (keep the start
        # of the clip, as in training)
        max_length = self.model.input_shape[1] or self._max_length or len(features)
        features_padded = _pad_or_truncate([features], max_length)
        features_padded = self._normalize(features_padded, np.array([min(len(features), max_length)]))

        # Predict
        predictions = self.model.predict(features_padded, verbose=0)
        predicted_class = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][predicted_class])
        predicted_label = self._label_mapping[str(predicted_class)]

        return PredictionResult(
            label=predicted_label,
            class_index=predicted_class,
            confidence=confidence,
            all_probabilities=predictions[0]
        )

    def predict_batch(
        self, 
        audio_paths: list[str | Path], 
        model_dir: str | Path = "model_folder"
    ) -> list[PredictionResult]:
        """
        Predict classes for multiple audio files.
        
        Args:
            audio_paths: List of paths to audio files
            model_dir: Directory containing the trained model
            
        Returns:
            List of PredictionResult for each file
        """
        if self.model is None or not self._label_mapping:
            self._load_model(model_dir)

        results = []
        for path in audio_paths:
            try:
                result = self.predict(path, model_dir)
                results.append(result)
            except Exception as e:
                print(f"Warning: Could not process {path}: {e}")
        
        return results
