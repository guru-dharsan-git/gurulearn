"""
Document intelligence: pull any field out of invoices, receipts, GST bills,
bank statements, resumes, IDs and forms (digital or scanned), locally.

    >>> import gurulearn as gl
    >>> inv = gl.extract("invoices/", fields=["vendor", "date", "total", "GSTIN"])
    >>> inv.to_excel("invoices.xlsx")
    >>> agent = gl.DocumentAgent(model="qwen3:4b-instruct-2507-q4_K_M")
    >>> agent.ask("contract.pdf", "What is the notice period?")
"""

from .agent import DocumentAgent, extract
from .document import Document, OCREngine, read_document
from .fields import TEMPLATES, Field, detect_template
from .llm import DEFAULT_MODEL, OllamaLLM, OpenAICompatibleLLM, get_llm
from .result import ExtractionResult, ExtractionResults, FieldResult
from .samples import make_samples

__all__ = [
    "DocumentAgent", "extract", "read_document", "Document", "OCREngine", "Field", "TEMPLATES",
    "detect_template", "ExtractionResult", "ExtractionResults", "FieldResult", "OllamaLLM",
    "OpenAICompatibleLLM", "get_llm", "DEFAULT_MODEL", "make_samples",
]
