# Chat with documents — `QAAgent`

```python
agent = gl.QAAgent.from_files("docs/", llm="llama3.2", embeddings="mxbai-embed-large")  # local, private
agent.ask("...", return_sources=True)
agent.add_files("more.pdf")
gl.serve(agent)          # chat web UI
```

`llm` and `embeddings` take `"provider:model"`: `ollama`, `openai`, `anthropic`, `google`, `groq`, `mistral`, `cohere`, `hf` (local Hugging Face) — or any LangChain object. Install the matching `langchain-<provider>` package for hosted providers.

Tables work too: `QAAgent(data=df, page_content_fields=["title", "body"], metadata_fields=["date"])`.
