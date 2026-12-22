# Contributing to gurulearn

Bug reports, documentation fixes and new features are all welcome.

## Set up

```bash
git clone https://github.com/guru-dharsan-git/gurulearn
cd gurulearn
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[data,docs,extract,medical,mcp]" pytest ruff
pytest
```

Tests for optional parts (PyTorch, TensorFlow, LangChain) are skipped when those packages are missing, so you don't need them for most changes.

## Good first contributions

- A runnable example for your field in `examples/`, using a dataset from `gurulearn.datasets`.
- A data problem that `gl.check` misses. Open an issue with a small table that shows it.
- A document layout that `gl.extract` reads wrongly. Please remove personal details first.

## Rules of the code

- **`pip install gurulearn` stays small.** Heavy packages go in an extra and are imported inside the function that needs them. `tests/test_package.py` checks this.
- **Same five methods.** Models have `fit`, `predict`, `evaluate`, `save` and `load`.
- **Errors say what to do next**, in words someone new to machine learning understands.
- **Claims are measured.** Numbers in the README come from a script in `benchmarks/`.
- Every fix or feature comes with a test.

## Versions

gurulearn follows [semantic versioning](https://semver.org). Public names are not removed or renamed within a major version, and a name is deprecated with a warning for at least one minor release before it goes. Models saved with 6.x load in 7.x.
