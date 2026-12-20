# Data

`gl.read` turns almost anything into a DataFrame, and every `fit` accepts the same inputs.

```python
gl.read("data.csv")                   # delimiter is detected (, ; | tab)
gl.read("data.xlsx", sheet_name=0)    # needs openpyxl  (pip install gurulearn[data])
gl.read("data.parquet")               # needs pyarrow
gl.read("data.json"); gl.read("data.jsonl")
gl.read("https://example.com/data.csv")
gl.read("sqlite:///clinic.db", query="SELECT * FROM visits")
gl.read("postgresql://user:pw@host/db", table="orders")    # needs SQLAlchemy
gl.read(connection, query="SELECT ...")                    # any DB-API connection
```

Documents for `QAAgent` and text tasks:

```python
records = gl.load_documents("folder/", chunk_size=1000, overlap=150)
# [{"text": "...", "source": "folder/a.pdf", "page": 3, "chunk": 0}, ...]
```

## Sample datasets

```python
from gurulearn import datasets
datasets.list_datasets()            # name, field, task, target, description
df = datasets.load("retail_sales")  # df.attrs has target / task / date / id_column
```
