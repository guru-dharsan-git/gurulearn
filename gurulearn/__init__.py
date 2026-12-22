# Gurulearn - Comprehensive AI/ML Library
# Modern lazy loading implementation for fast imports

"""
GuruLearn: A comprehensive Python library integrating machine learning,
computer vision, audio processing, and conversational AI capabilities.

Quick start (works the same for any field: health, finance, retail, ...):

    >>> import gurulearn as gl
    >>> model = gl.auto("patients.csv", target="readmitted")  # picks the right tool
    >>> model.predict({"age": 64, "bp": 140})
    >>> model.report("report.html"); model.save("model.joblib")
    >>> model = gl.load("model.joblib")

Models (all share fit / predict / evaluate / save / load):
    - MLModelAnalysis: AutoML for tables (classification & regression)
    - TextClassifier: Classify text (sentiment, tickets, notes, ...)
    - Forecaster: Time-series forecasting (sales, demand, prices, ...)
    - AnomalyDetector: Find unusual rows (fraud, faults, outliers)
    - ImageClassifier: Image classification (torchvision / timm backbones)
    - AudioRecognition: Audio classification with deep learning
    - QAAgent: Question answering over your documents and tables (RAG)
    - ImageEnhancer: Denoise / enhance images (CT, X-ray, documents, photos)
    - CTScanProcessor: CT scan denoising (original API)
    - FlowBot: Conversational flow management for chatbots
    - ocr: Character-level OCR with CTC decoding (training & inference)

Data Doctor:
    - check(data, target=...): find leakage, ID columns, typos, drift ... and .fix() them

Document intelligence:
    - extract(files, fields=[...] or template=...): invoices, GST bills, receipts, bank
      statements, resumes, IDs, forms; digital or scanned; local OCR + local LLM; to Excel/JSON
    - DocumentAgent: the same with settings, plus .ask(doc, question)

From the command line: gurulearn check | train | predict | extract | mcp

Hardware: gpu_info(), get_device() - NVIDIA CUDA, AMD ROCm, Apple MPS, Intel XPU or CPU

Helpers: read, load_documents, load, auto, datasets, make_report, export_app, serve
"""

from __future__ import annotations

__version__ = "7.0.0"  # keep in sync with pyproject.toml
__author__ = "Guru Dharsan T"
__email__ = "gurudharsan123@gmail.com"

# Type hints for IDE support (actual imports are lazy)
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # lets editors and type checkers see the lazily loaded names
    from . import datasets as datasets, docai as docai, ocr as ocr
    from .ChatFlow import FlowBot as FlowBot
    from .CtScan import CTScanProcessor as CTScanProcessor
    from .Audio import AudioRecognition as AudioRecognition
    from .Image_Classification import ImageClassifier as ImageClassifier
    from .Machine_Learning import MLModelAnalysis as MLModelAnalysis
    from .Machine_Learning import DataLeakageWarning as DataLeakageWarning
    from .AgentQA import QAAgent as QAAgent
    from .text import TextClassifier as TextClassifier
    from .forecast import Forecaster as Forecaster
    from .anomaly import AnomalyDetector as AnomalyDetector
    from .enhance import ImageEnhancer as ImageEnhancer
    from .io import read as read
    from .io import load_documents as load_documents
    from .loader import load as load
    from .loader import auto as auto
    from .report import make_report as make_report
    from .deploy import export_app as export_app
    from .deploy import serve as serve
    from .device import gpu_info as gpu_info
    from .device import get_device as get_device
    from .doctor import check as check
    from .doctor import DataDoctor as DataDoctor
    from .doctor import DataCheckError as DataCheckError
    from .docai import extract as extract
    from .docai import DocumentAgent as DocumentAgent
    from .docai import read_document as read_document

# Module-level cache for lazy loaded classes
_loaded_modules: dict[str, type] = {}

# Mapping of public names to their module paths
_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "FlowBot": (".ChatFlow", "FlowBot"),
    "CTScanProcessor": (".CtScan", "CTScanProcessor"),
    "AudioRecognition": (".Audio", "AudioRecognition"),
    "ImageClassifier": (".Image_Classification", "ImageClassifier"),
    "MLModelAnalysis": (".Machine_Learning", "MLModelAnalysis"),
    "QAAgent": (".AgentQA", "QAAgent"),
    "TextClassifier": (".text", "TextClassifier"),
    "Forecaster": (".forecast", "Forecaster"),
    "AnomalyDetector": (".anomaly", "AnomalyDetector"),
    "ImageEnhancer": (".enhance", "ImageEnhancer"),
    # helpers
    "read": (".io", "read"),
    "load_documents": (".io", "load_documents"),
    "load": (".loader", "load"),
    "auto": (".loader", "auto"),
    "make_report": (".report", "make_report"),
    "export_app": (".deploy", "export_app"),
    "serve": (".deploy", "serve"),
    "gpu_info": (".device", "gpu_info"),
    "get_device": (".device", "get_device"),
    "check": (".doctor", "check"),
    "DataDoctor": (".doctor", "DataDoctor"),
    "DataCheckError": (".doctor", "DataCheckError"),
    "DataLeakageWarning": (".Machine_Learning", "DataLeakageWarning"),
    "extract": (".docai", "extract"),
    "DocumentAgent": (".docai", "DocumentAgent"),
    "read_document": (".docai", "read_document"),
}

# Submodule lazy imports
_LAZY_SUBMODULES: dict[str, str] = {
    "ocr": "gurulearn.ocr",
    "datasets": "gurulearn.datasets",
    "docai": "gurulearn.docai",
}

__all__ = [
    "FlowBot",
    "CTScanProcessor", 
    "AudioRecognition",
    "ImageClassifier",
    "MLModelAnalysis",
    "QAAgent",
    "TextClassifier",
    "Forecaster",
    "AnomalyDetector",
    "ImageEnhancer",
    "read",
    "load_documents",
    "load",
    "auto",
    "make_report",
    "export_app",
    "serve",
    "gpu_info",
    "get_device",
    "check",
    "DataDoctor",
    "DataCheckError",
    "DataLeakageWarning",
    "extract",
    "DocumentAgent",
    "read_document",
    "docai",
    "datasets",
    "ocr",
    "check_dependencies",
    "__version__",
]


def __getattr__(name: str):
    """
    Lazy loading implementation using module-level __getattr__.
    
    This ensures heavy dependencies (torch, tensorflow, langchain, etc.)
    are only imported when the specific class is actually accessed.
    """
    if name in _loaded_modules:
        return _loaded_modules[name]
    
    if name in _LAZY_IMPORTS:
        module_path, class_name = _LAZY_IMPORTS[name]
        
        # Import the module and get the class
        import importlib
        module = importlib.import_module(module_path, package=__name__)
        cls = getattr(module, class_name)
        
        # Cache for future access
        _loaded_modules[name] = cls
        return cls
    
    # Submodule lazy loading (e.g. gurulearn.ocr)
    if name in _LAZY_SUBMODULES:
        import importlib
        mod = importlib.import_module(_LAZY_SUBMODULES[name])
        _loaded_modules[name] = mod
        return mod
    
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """Return list of public names for tab completion."""
    return sorted(set(__all__) | set(_LAZY_IMPORTS) | set(_LAZY_SUBMODULES))


def check_dependencies(verbose: bool = True) -> dict[str, bool]:
    """
    Check if all optional dependencies are available.
    
    Args:
        verbose: If True, print status of each dependency
        
    Returns:
        Dictionary mapping dependency names to availability status
    """
    # display name -> (import name, pip package name)
    dependencies = {
        # Core ML
        "numpy": ("numpy", "numpy"),
        "pandas": ("pandas", "pandas"),
        "scikit-learn": ("sklearn", "scikit-learn"),
        
        # Deep Learning
        "torch": ("torch", "torch"),
        "torchvision": ("torchvision", "torchvision"),
        "tensorflow": ("tensorflow", "tensorflow"),
        
        # Computer Vision  
        "opencv": ("cv2", "opencv-python-headless"),
        "pillow": ("PIL", "pillow"),
        "albumentations": ("albumentations", "albumentations"),
        
        # Audio
        "librosa": ("librosa", "librosa"),
        
        # LLM/RAG
        "langchain": ("langchain", "langchain"),
        "langchain-community": ("langchain_community", "langchain-community"),
        "langchain-ollama": ("langchain_ollama", "langchain-ollama"),
        "faiss": ("faiss", "faiss-cpu"),
        
        # Visualization
        "matplotlib": ("matplotlib", "matplotlib"),
        "seaborn": ("seaborn", "seaborn"),
        "plotly": ("plotly", "plotly"),
    }
    
    status = {}
    for name, (import_name, pip_name) in dependencies.items():
        try:
            __import__(import_name)
            status[name] = True
            if verbose:
                print(f"✓ {name}")
        except Exception:  # broken installs can raise more than ImportError
            status[name] = False
            if verbose:
                print(f"✗ {name} (pip install {pip_name})")
    
    return status