# Chat with documents — `QAAgent`

```python
agent = gl.QAAgent.from_files("docs/", llm="llama3.2", embeddings="mxbai-embed-large")  # local, private
agent.ask("...", return_sources=True)
agent.add_files("more.pdf")
gl.serve(agent)          # chat web UI
```

`llm` and `embeddings` take `"provider:model"`: `ollama`, `openai`, `anthropic`, `google`, `groq`, `mistral`, `cohere`, `hf` (local Hugging Face) — or any LangChain object. Install the matching `langchain-<provider>` package for hosted providers.

Tables work too: `QAAgent(data=df, page_content_fields=["title", "body"], metadata_fields=["date"])`.

## Reference

Ask questions about your documents and tables (retrieval-augmented generation). Runs fully locally with Ollama by default; switch to any hosted model with one argument.

### Chat with PDFs, Word files and folders

```python
from gurulearn import QAAgent

agent = QAAgent.from_files("policies/")          # PDF, .docx, .txt, .md, .html, .csv, .xlsx
agent.ask("How many sick days do employees get?")

# Any LLM / embeddings provider:  "provider:model"
agent = QAAgent.from_files(
    "contracts/",
    llm="openai:gpt-4o-mini",                    # or "anthropic:...", "google:gemini-2.0-flash",
                                                 # "groq:...", "ollama:qwen2.5", a LangChain model
    embeddings="hf:sentence-transformers/all-MiniLM-L6-v2",  # free, runs locally
)
agent.add_files("new_contract.pdf")
```

### Data Loading

```python
from gurulearn import QAAgent
import pandas as pd

# From DataFrame
agent = QAAgent(
    data=pd.read_csv("docs.csv"),
    page_content_fields=["title", "content"],
    metadata_fields=["category", "date"],
    llm_model="llama3.2",
    embedding_model="mxbai-embed-large",
    db_location="./vector_db"
)

# From list of dicts
agent = QAAgent(
    data=[{"title": "Policy", "content": "..."}],
    page_content_fields="content"
)

# Load existing index (no data needed)
agent = QAAgent(db_location="./existing_db")
```

### Querying

```python
# Simple query
answer = agent.query("What is the refund policy?")

# With source documents
result = agent.query("What is the refund policy?", return_sources=True)
print(result["answer"])
print(result["sources"])

# Direct similarity search (no LLM)
docs = agent.similarity_search("refund", k=5)

# Interactive mode
agent.interactive_mode()

# Add more documents
agent.add_documents(new_df, "content", ["category"])
```
