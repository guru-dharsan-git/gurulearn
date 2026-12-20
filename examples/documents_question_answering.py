"""Any field: ask questions about your own PDFs, Word files and notes.

Runs locally with Ollama (https://ollama.com):  ollama pull llama3.2 && ollama pull mxbai-embed-large
Or use a hosted model: llm="openai:gpt-4o-mini" (pip install langchain-openai).
"""
import sys

from gurulearn import QAAgent

folder = sys.argv[1] if len(sys.argv) > 1 else "my_documents/"

agent = QAAgent.from_files(folder, llm="llama3.2", embeddings="mxbai-embed-large")
answer = agent.ask("Summarise the main points.", return_sources=True)
print(answer["answer"])
for src in answer["sources"]:
    print("-", src["metadata"].get("source"), "page", src["metadata"].get("page", "-"))

# agent.interactive_mode()      # chat in the terminal
# agent.serve()  -> see gurulearn.serve(agent) for a chat web UI
