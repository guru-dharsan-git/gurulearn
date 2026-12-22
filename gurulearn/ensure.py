"""
Dependency checking utilities for gurulearn.

Provides functions to check if required and optional dependencies are installed.
"""

from __future__ import annotations

from typing import NamedTuple


class DependencyStatus(NamedTuple):
    """Status of a dependency check."""
    name: str
    installed: bool
    version: str | None
    required: bool
    install_cmd: str


# Core dependencies required for basic functionality
# Keep minimum versions in sync with pyproject.toml.
CORE_DEPENDENCIES = {
    "numpy": {"import": "numpy", "min_version": "1.24.0", "pip": "numpy"},
    "pandas": {"import": "pandas", "min_version": "2.0.0", "pip": "pandas"},
    "scikit-learn": {"import": "sklearn", "min_version": "1.3.0", "pip": "scikit-learn"},
}

# Optional dependencies grouped by feature
OPTIONAL_DEPENDENCIES = {
    "ml": {
        "xgboost": {"import": "xgboost", "min_version": "2.0.0", "pip": "xgboost"},
        "lightgbm": {"import": "lightgbm", "min_version": "4.0.0", "pip": "lightgbm"},
    },
    "vision": {
        "torch": {"import": "torch", "min_version": "2.0.0", "pip": "torch"},
        "torchvision": {"import": "torchvision", "min_version": "0.15.0", "pip": "torchvision"},
        "pillow": {"import": "PIL", "min_version": "10.0.0", "pip": "pillow"},
    },
    "medical": {
        "opencv": {"import": "cv2", "min_version": "4.8.0", "pip": "opencv-python-headless"},
    },
    "audio": {
        "tensorflow": {"import": "tensorflow", "min_version": "2.16.0", "pip": "tensorflow"},
        "librosa": {"import": "librosa", "min_version": "0.10.0", "pip": "librosa"},
    },
    "agent": {
        "langchain": {"import": "langchain", "min_version": "0.3.0", "pip": "langchain"},
        "langchain-community": {"import": "langchain_community", "min_version": "0.3.0",
                                "pip": "langchain-community"},
        "langchain-ollama": {"import": "langchain_ollama", "min_version": "0.3.0",
                             "pip": "langchain-ollama"},
        "faiss-cpu": {"import": "faiss", "min_version": "1.9.0", "pip": "faiss-cpu"},
    },
    "extract": {
        "rapidocr": {"import": "rapidocr", "min_version": "3.0.0", "pip": "rapidocr"},
        "onnxruntime": {"import": "onnxruntime", "min_version": "1.16.0", "pip": "onnxruntime"},
        "pdfplumber": {"import": "pdfplumber", "min_version": "0.10.0", "pip": "pdfplumber"},
        "pypdfium2": {"import": "pypdfium2", "min_version": "4.0.0", "pip": "pypdfium2"},
        "openpyxl": {"import": "openpyxl", "min_version": "3.1.0", "pip": "openpyxl"},
    },
    "docs": {
        "pypdf": {"import": "pypdf", "min_version": "4.0.0", "pip": "pypdf"},
        "python-docx": {"import": "docx", "min_version": "1.0.0", "pip": "python-docx"},
    },
    "data": {
        "openpyxl": {"import": "openpyxl", "min_version": "3.1.0", "pip": "openpyxl"},
        "pyarrow": {"import": "pyarrow", "min_version": "14.0.0", "pip": "pyarrow"},
        "sqlalchemy": {"import": "sqlalchemy", "min_version": "2.0.0", "pip": "sqlalchemy"},
    },
    "app": {
        "gradio": {"import": "gradio", "min_version": "4.0.0", "pip": "gradio"},
        "fastapi": {"import": "fastapi", "min_version": "0.100.0", "pip": "fastapi"},
        "uvicorn": {"import": "uvicorn", "min_version": "0.23.0", "pip": "uvicorn"},
    },
    "mcp": {
        "mcp": {"import": "mcp", "min_version": "1.10.0", "pip": "mcp"},
    },
    "explain": {
        "shap": {"import": "shap", "min_version": "0.44.0", "pip": "shap"},
    },
    "ocr": {
        "torch": {"import": "torch", "min_version": "2.0.0", "pip": "torch"},
        "opencv": {"import": "cv2", "min_version": "4.8.0", "pip": "opencv-python-headless"},
        "albumentations": {"import": "albumentations", "min_version": "1.3.0",
                           "pip": "albumentations"},
    },
}


def _get_version(module) -> str | None:
    """Get version string from a module."""
    for attr in ("__version__", "VERSION", "version"):
        version = getattr(module, attr, None)
        if version is not None:
            if callable(version):
                version = version()
            return str(version)
    return None


def _version_tuple(version: str) -> tuple[int, ...]:
    parts = []
    for piece in version.split("+")[0].split("."):
        digits = ""
        for ch in piece:  # leading digits only: "0rc1" -> 0
            if not ch.isdigit():
                break
            digits += ch
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def check_dependency(
    name: str,
    import_name: str,
    required: bool = False,
    min_version: str | None = None,
    pip_name: str | None = None,
) -> DependencyStatus:
    """
    Check if a single dependency is installed.
    
    Args:
        name: Display name of the dependency
        import_name: Python import name
        required: Whether this is a required dependency
        
    Returns:
        DependencyStatus with installation information
    """
    pip_name = pip_name or name
    spec = f"{pip_name}>={min_version}" if min_version else pip_name
    install_cmd = f'pip install "{spec}"' if min_version else f"pip install {pip_name}"
    try:
        module = __import__(import_name)
    except Exception:  # a broken install can raise more than ImportError
        return DependencyStatus(name, False, None, required, install_cmd)

    version = _get_version(module)
    # Installed but too old counts as missing, with an upgrade hint
    if min_version and version and _version_tuple(version) < _version_tuple(min_version):
        return DependencyStatus(name, False, version, required, install_cmd + " --upgrade")
    return DependencyStatus(name, True, version, required, install_cmd)


def ensure_dependencies(feature: str | None = None, verbose: bool = False) -> dict[str, bool]:
    """
    Check and report on dependency availability.
    
    Args:
        feature: Optional feature group to check ('ml', 'vision', 'audio', 'agent')
                If None, checks all dependencies
        verbose: If True, print detailed status
        
    Returns:
        Dictionary mapping dependency names to availability status
        
    Raises:
        ImportError: If required dependencies are missing (with helpful message)
    """
    status = {}
    missing_required = []
    
    # Always check core dependencies
    for name, info in CORE_DEPENDENCIES.items():
        result = check_dependency(name, info["import"], True, info.get("min_version"),
                                  info.get("pip"))
        status[name] = result.installed
        if not result.installed:
            missing_required.append(result)
        elif verbose:
            print(f"✓ {name} ({result.version or 'unknown version'})")
    
    # Check optional dependencies
    if feature is None:
        # Check all optional dependencies
        groups = OPTIONAL_DEPENDENCIES.values()
    elif feature in OPTIONAL_DEPENDENCIES:
        groups = [OPTIONAL_DEPENDENCIES[feature]]
    else:
        groups = []
    
    for group in groups:
        for name, info in group.items():
            result = check_dependency(name, info["import"], False, info.get("min_version"),
                                      info.get("pip"))
            status[name] = result.installed
            if verbose:
                if result.installed:
                    print(f"✓ {name} ({result.version or 'unknown version'})")
                elif result.version:
                    print(f"✗ {name} {result.version} is too old - {result.install_cmd}")
                else:
                    print(f"✗ {name} - install with: {result.install_cmd}")
    
    # Raise error if required dependencies are missing
    if missing_required:
        missing_list = "\n".join(f"  - {d.name}: {d.install_cmd}" for d in missing_required)
        raise ImportError(f"Missing or outdated required dependencies:\n{missing_list}")
    
    return status