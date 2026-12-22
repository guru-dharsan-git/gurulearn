# Data checks in CI

Tests protect your code, but a bad export can still ruin a model without failing any of them. `gurulearn check` runs the [Data Doctor](data-checkup.md) on your data files and fails when it finds a serious problem.

## Command line

```bash
gurulearn check train.csv --target churn                    # fails on critical problems
gurulearn check train.csv --target churn --fail-on warning  # stricter
gurulearn check train.csv --target churn --min-score 70     # also needs a health score of 70
gurulearn check train.csv --target churn --test new.csv     # drift and overlap with new data
gurulearn check train.csv --target churn --ignore id_column,duplicate_rows
gurulearn check train.csv --target churn --json             # for other programs
gurulearn check train.csv --target churn --report check.html --fix clean.csv
```

| Exit code | Meaning |
|---|---|
| 0 | passed |
| 1 | the data has problems |
| 2 | the data could not be read, or the options are wrong |

The names for `--ignore` are listed in [What it checks](data-checkup.md#what-it-checks). Ignored checks don't lower the score used by `--min-score`.

## GitHub Action

```yaml
name: Data
on: [push, pull_request]
jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: guru-dharsan-git/gurulearn@v7.0.0
        with:
          files: data/*.csv
          target: churn
          min-score: 70
```

Inputs: `files` (required), `target`, `test`, `fail-on`, `min-score` and `ignore`, with the same meaning as above. Problems appear as annotations, and the full checkup is on the run's summary page.

## pre-commit

```yaml
repos:
  - repo: https://github.com/guru-dharsan-git/gurulearn
    rev: v7.0.0
    hooks:
      - id: gurulearn-check
        files: ^data/
        args: [--target, churn]
```

## In Python

```python
import gurulearn as gl

def test_training_data():
    gl.check("data/train.csv", target="churn").raise_if_bad(min_score=70)
```

`raise_if_bad` raises `gl.DataCheckError` with the reasons, and returns the checkup when the data is fine. `failures()` gives the reasons as a list instead.
