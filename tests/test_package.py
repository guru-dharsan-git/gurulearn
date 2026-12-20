import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_import_is_lazy():
    code = (
        "import sys, gurulearn;"
        "heavy=[m for m in ('torch','tensorflow','keras','langchain','librosa','cv2') if m in sys.modules];"
        "print(','.join(heavy))"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == ""


def test_version_matches_pyproject():
    import gurulearn

    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1)
    assert gurulearn.__version__ == version


def test_unknown_attribute_raises():
    import gurulearn
    import pytest

    with pytest.raises(AttributeError):
        gurulearn.DoesNotExist  # noqa: B018


def test_dependency_helpers():
    import gurulearn
    from gurulearn.ensure import _version_tuple, ensure_dependencies

    status = gurulearn.check_dependencies(verbose=False)
    assert status["numpy"] and status["pandas"]
    assert ensure_dependencies("ml")["numpy"]
    assert _version_tuple("2.1.2+cu121") == (2, 1, 2)
    assert _version_tuple("1.10.0rc1") == (1, 10, 0)
