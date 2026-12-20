"""
AgentQA - RAG-based Question Answering with Vector Stores.

Provides a QA agent that uses embeddings and retrieval-augmented generation
to answer questions based on provided data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

import pandas as pd

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate


def _is_missing(value: Any) -> bool:
    """True for None / NaN / NA; False for anything else (containers included)."""
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict, set)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):  # array-likes
        return False


def _split_provider(spec: str, default: str = "ollama") -> tuple[str, str]:
    if ":" in spec:
        provider, name = spec.split(":", 1)
        provider = provider.lower().strip()
        if provider in _LLM_PROVIDERS or provider in _EMBEDDING_PROVIDERS:
            return provider, name
    return default, spec


_LLM_PROVIDERS = {"ollama", "openai", "anthropic", "google", "gemini", "groq", "mistral",
                  "mistralai", "hf", "huggingface", "azure", "bedrock", "cohere", "together"}
_EMBEDDING_PROVIDERS = {"ollama", "openai", "hf", "huggingface", "sentence-transformers",
                        "google", "gemini", "cohere", "mistral", "mistralai", "fake"}


def _need(package: str, provider: str) -> ImportError:
    return ImportError(f"The '{provider}' provider needs: pip install {package}")


def make_llm(llm: Any, temperature: float | None = None) -> Any:
    """Build a LangChain model from ``"provider:model"`` (default provider: Ollama).

    Examples: ``"llama3.2"``, ``"ollama:qwen2.5"``, ``"openai:gpt-4o-mini"``,
    ``"anthropic:claude-sonnet-4-5"``, ``"google:gemini-2.0-flash"``,
    ``"groq:llama-3.1-8b-instant"``, ``"hf:HuggingFaceH4/zephyr-7b-beta"``.
    Any LangChain LLM / chat model object is returned unchanged.
    """
    if not isinstance(llm, str):
        return llm
    provider, name = _split_provider(llm)
    kwargs: dict[str, Any] = {} if temperature is None else {"temperature": temperature}
    if provider == "ollama":
        try:
            from langchain_ollama import OllamaLLM
        except ImportError as e:
            raise _need("langchain-ollama", provider) from e
        return OllamaLLM(model=name, **kwargs)
    if provider in ("hf", "huggingface"):
        try:
            from langchain_huggingface import HuggingFacePipeline
        except ImportError as e:
            raise _need("langchain-huggingface transformers", provider) from e
        return HuggingFacePipeline.from_model_id(model_id=name, task="text-generation",
                                                 pipeline_kwargs={"max_new_tokens": 512})
    provider = {"gemini": "google_genai", "google": "google_genai",
                "mistral": "mistralai"}.get(provider, provider)
    try:
        from langchain.chat_models import init_chat_model
    except ImportError as e:  # pragma: no cover
        raise _need("langchain", provider) from e
    try:
        return init_chat_model(name, model_provider=provider, **kwargs)
    except ImportError as e:
        package = {"openai": "langchain-openai", "anthropic": "langchain-anthropic",
                   "google_genai": "langchain-google-genai", "groq": "langchain-groq",
                   "mistralai": "langchain-mistralai", "cohere": "langchain-cohere",
                   "together": "langchain-together", "bedrock": "langchain-aws",
                   "azure": "langchain-openai"}.get(provider, f"langchain-{provider}")
        raise _need(package, provider) from e


def make_embeddings(embeddings: Any) -> Any:
    """Build LangChain embeddings from ``"provider:model"`` (default provider: Ollama).

    Examples: ``"mxbai-embed-large"``, ``"ollama:nomic-embed-text"``,
    ``"openai:text-embedding-3-small"``,
    ``"hf:sentence-transformers/all-MiniLM-L6-v2"`` (runs locally, no server).
    """
    if not isinstance(embeddings, str):
        return embeddings
    provider, name = _split_provider(embeddings)
    if provider == "ollama":
        try:
            from langchain_ollama import OllamaEmbeddings
        except ImportError as e:
            raise _need("langchain-ollama", provider) from e
        return OllamaEmbeddings(model=name)
    if provider in ("hf", "huggingface", "sentence-transformers"):
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            try:
                from langchain_community.embeddings import HuggingFaceEmbeddings
            except ImportError as e:
                raise _need("langchain-huggingface sentence-transformers", provider) from e
        return HuggingFaceEmbeddings(model_name=name)
    if provider == "openai":
        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError as e:
            raise _need("langchain-openai", provider) from e
        return OpenAIEmbeddings(model=name)
    if provider in ("google", "gemini"):
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
        except ImportError as e:
            raise _need("langchain-google-genai", provider) from e
        return GoogleGenerativeAIEmbeddings(model=name)
    if provider == "cohere":
        try:
            from langchain_cohere import CohereEmbeddings
        except ImportError as e:
            raise _need("langchain-cohere", provider) from e
        return CohereEmbeddings(model=name)
    if provider in ("mistral", "mistralai"):
        try:
            from langchain_mistralai import MistralAIEmbeddings
        except ImportError as e:
            raise _need("langchain-mistralai", provider) from e
        return MistralAIEmbeddings(model=name)
    if provider == "fake":  # offline testing
        from langchain_core.embeddings import DeterministicFakeEmbedding

        return DeterministicFakeEmbedding(size=int(name or 64))
    raise ValueError(f"Unknown embeddings provider: {provider}")


class QueryResult(TypedDict):
    """Result from a query operation."""
    answer: str
    sources: list[dict[str, Any]]
    query: str


class QAAgent:
    """
    RAG-based Question Answering Agent using FAISS.

    Runs fully locally with Ollama by default; any other LLM or embedding
    provider can be plugged in.
    
    Args:
        data: DataFrame, list of dictionaries, or a path to documents (a
            PDF/Word/text/HTML file or a folder of them)
        page_content_fields: Field(s) to use as document content (not
            needed for documents)
        metadata_fields: Fields to include as metadata (optional)
        llm_model: The LLM: ``"llama3.2"`` (Ollama), ``"openai:gpt-4o-mini"``,
            ``"anthropic:claude-sonnet-4-5"``, ... or any LangChain model object
        k: Number of documents to retrieve (default: 5)
        embedding_model: The embeddings: ``"mxbai-embed-large"`` (Ollama),
            ``"hf:sentence-transformers/all-MiniLM-L6-v2"``,
            ``"openai:text-embedding-3-small"``, ... or a LangChain
            embeddings object
        db_location: Directory for vector database storage
        collection_name: Name of the collection
        prompt_template: Custom prompt template (optional)
        system_prompt: System prompt for the agent
        llm: Alias for ``llm_model``
        embeddings: Alias for ``embedding_model``
        rebuild: Rebuild the index even if one exists at ``db_location``
        chunk_size: Characters per chunk when indexing documents
        
    Example:
        >>> import pandas as pd
        >>> df = pd.read_csv("reviews.csv")
        >>> agent = QAAgent(
        ...     data=df,
        ...     page_content_fields=["title", "review"],
        ...     metadata_fields=["rating", "date"],
        ...     system_prompt="You are a helpful assistant."
        ... )
        >>> result = agent.query("What are the best rated items?")
        >>> print(result["answer"])

        >>> agent = QAAgent.from_files("policies/", llm="openai:gpt-4o-mini")
        >>> agent.ask("How many sick days do employees get?")
    """

    DEFAULT_TEMPLATE = """
{system_prompt}

Here are some relevant documents:
{reviews}

Based on the above information, please answer the following question:
{question}

Provide a clear and concise answer.
"""

    def __init__(
        self,
        data: pd.DataFrame | list[dict[str, Any]] | None = None,
        page_content_fields: str | list[str] = "",
        metadata_fields: list[str] | None = None,
        llm_model: str = "llama3.2",
        k: int = 5,
        embedding_model: str = "mxbai-embed-large",
        db_location: str | Path = "./faiss_langchain_db",
        collection_name: str = "documents",
        prompt_template: str | None = None,
        system_prompt: str = "You are an expert in answering questions about the provided information.",
        llm: Any = None,
        embeddings: Any = None,
        rebuild: bool = False,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        temperature: float | None = None,
    ):
        llm_model = llm if llm is not None else llm_model
        embedding_model = embeddings if embeddings is not None else embedding_model
        self.llm_model = llm_model if isinstance(llm_model, str) else type(llm_model).__name__
        self.k = k
        self.db_location = Path(db_location)
        self.collection_name = collection_name
        self.system_prompt = system_prompt
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize embeddings
        self.embeddings = make_embeddings(embedding_model)

        # A path means documents on disk (PDF, Word, text, HTML, CSV ...)
        if isinstance(data, (str, Path)):
            from .io import load_documents

            data = load_documents(data, chunk_size=chunk_size, overlap=chunk_overlap)
            if not data:
                raise ValueError("No readable documents found.")
            page_content_fields = page_content_fields or "text"
            metadata_fields = metadata_fields or ["source", "page", "row"]
        
        # Load or create vector store
        index_path = self.db_location / collection_name
        if rebuild and index_path.exists():
            import shutil

            shutil.rmtree(index_path)
        if index_path.exists():
            self.vector_store = FAISS.load_local(
                folder_path=str(index_path),
                embeddings=self.embeddings,
                allow_dangerous_deserialization=True
            )
        elif data is not None:
            documents = self._prepare_documents(data, page_content_fields, metadata_fields)
            if not documents:
                raise ValueError(
                    "No documents to index: check page_content_fields "
                    f"({page_content_fields!r}) against your data's columns."
                )
            self.vector_store = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings
            )
            self.db_location.mkdir(parents=True, exist_ok=True)
            self.vector_store.save_local(str(index_path))
        else:
            raise ValueError("Either data must be provided or existing index must exist at db_location")
        
        # Set up retriever
        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": k}
        )
        
        # Set up LLM
        self.model = make_llm(llm_model, temperature)
        
        # Set up prompt. OllamaLLM is a plain text-completion model, so use a
        # string PromptTemplate (a ChatPromptTemplate would be rendered as
        # "Human: ..." text).
        template = prompt_template or self.DEFAULT_TEMPLATE
        self.prompt = PromptTemplate.from_template(template)
        missing = {"question"} - set(self.prompt.input_variables)
        if missing:
            raise ValueError("prompt_template must contain a {question} placeholder")
        
        # Create chain
        self.chain = self.prompt | self.model

    def _prepare_documents(
        self,
        data: pd.DataFrame | list[dict[str, Any]],
        page_content_fields: str | list[str],
        metadata_fields: list[str] | None
    ) -> list[Document]:
        """Create Document objects from input data."""
        documents = []
        
        # Convert DataFrame to list of dicts
        if isinstance(data, pd.DataFrame):
            data_list = data.to_dict(orient="records")
        else:
            data_list = data
        
        # Normalize content fields
        if isinstance(page_content_fields, str):
            page_content_fields = [page_content_fields] if page_content_fields else []
        if not page_content_fields:
            raise ValueError("page_content_fields must name at least one field")

        # Continue ids after documents that are already indexed
        start = getattr(getattr(self, "vector_store", None), "index", None)
        offset = start.ntotal if start is not None else 0
        
        for i, item in enumerate(data_list, start=offset):
            # Combine content fields
            content_parts = []
            for field in page_content_fields:
                value = item.get(field)
                if _is_missing(value):
                    continue
                text = str(value).strip()
                if text:
                    content_parts.append(text)
            
            content = " ".join(content_parts)
            
            if not content.strip():
                continue
            
            # Extract metadata
            metadata = {"id": str(i)}
            if metadata_fields:
                for field in metadata_fields:
                    if field in item:
                        value = item[field]
                        # Convert to JSON-serializable type
                        if _is_missing(value):
                            continue
                        if hasattr(value, "item") and not isinstance(value, (str, bytes)):
                            try:
                                value = value.item()  # numpy scalar -> Python scalar
                            except (ValueError, TypeError):
                                pass
                        metadata[field] = value if isinstance(value, (int, float, bool, str)) else str(value)
            
            documents.append(Document(page_content=content, metadata=metadata))
        
        return documents

    def add_documents(
        self,
        data: pd.DataFrame | list[dict[str, Any]],
        page_content_fields: str | list[str],
        metadata_fields: list[str] | None = None
    ) -> int:
        """
        Add new documents to the vector store.
        
        Args:
            data: New data to add
            page_content_fields: Field(s) to use as content
            metadata_fields: Fields to include as metadata
            
        Returns:
            Number of documents added
        """
        documents = self._prepare_documents(data, page_content_fields, metadata_fields)
        if not documents:
            return 0
        self.vector_store.add_documents(documents)
        
        # Save updated index
        index_path = self.db_location / self.collection_name
        self.vector_store.save_local(str(index_path))
        
        return len(documents)

    def add_files(self, source: Any) -> int:
        """Index more documents (a file, a folder, or a list of them)."""
        from .io import load_documents

        records = load_documents(source, chunk_size=self.chunk_size, overlap=self.chunk_overlap)
        return self.add_documents(records, "text", ["source", "page", "row"])

    @classmethod
    def from_files(cls, source: Any, **kwargs: Any) -> "QAAgent":
        """Build an agent over documents: a file, a folder, or a list of them.

        Supports PDF, Word (.docx), text, Markdown, HTML, CSV, Excel and JSON.
        Other options are those of the constructor (``llm=``, ``embeddings=``,
        ``k=``, ``system_prompt=`` ...).
        """
        kwargs.setdefault("rebuild", True)
        return cls(data=str(source) if isinstance(source, Path) else source, **kwargs) \
            if isinstance(source, (str, Path)) else cls._from_many(source, **kwargs)

    @classmethod
    def _from_many(cls, sources: Any, **kwargs: Any) -> "QAAgent":
        from .io import load_documents

        records = load_documents(sources, chunk_size=kwargs.get("chunk_size", 1000),
                                 overlap=kwargs.get("chunk_overlap", 150))
        return cls(data=records, page_content_fields="text",
                   metadata_fields=["source", "page", "row"], **kwargs)

    def ask(self, question: str, return_sources: bool = False) -> QueryResult | str:
        """Alias of :meth:`query`."""
        return self.query(question, return_sources=return_sources)

    def similarity_search(self, query: str, k: int | None = None) -> list[Document]:
        """
        Perform direct similarity search without LLM generation.
        
        Args:
            query: Search query
            k: Number of results (uses default if None)
            
        Returns:
            List of similar documents
        """
        return self.vector_store.similarity_search(query, k=k or self.k)

    def query(self, question: str, return_sources: bool = False) -> QueryResult | str:
        """
        Query the agent with a question.
        
        Args:
            question: The question to ask
            return_sources: Whether to return source documents
            
        Returns:
            QueryResult dict if return_sources=True, otherwise just the answer string
        """
        retrieved_docs = self.retriever.invoke(question)
        
        # Format documents for the prompt
        reviews_text = "\n\n".join([
            f"Document {i+1}:\n{doc.page_content}"
            for i, doc in enumerate(retrieved_docs)
        ])
        
        # Generate answer
        result = self.chain.invoke({
            "system_prompt": self.system_prompt,
            "reviews": reviews_text,
            "question": question
        })
        
        # Chat models return a message object; plain LLMs return a string
        result = getattr(result, "content", result)

        if return_sources:
            return QueryResult(
                answer=result,
                sources=[{"content": doc.page_content, "metadata": doc.metadata} for doc in retrieved_docs],
                query=question
            )
        
        return result

    def interactive_mode(self) -> None:
        """Start an interactive query session."""
        print("\n=== Interactive QA Mode ===")
        print("Type 'q' or 'quit' to exit\n")
        
        while True:
            try:
                question = input("Ask: ").strip()
                if question.lower() in ("q", "quit", "exit"):
                    print("Goodbye!")
                    break
                
                if not question:
                    continue
                
                result = self.query(question)
                print(f"\nAnswer: {result}\n")
                print("-" * 40 + "\n")
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break

    def clear_index(self) -> None:
        """Delete the vector store index."""
        import shutil
        index_path = self.db_location / self.collection_name
        if index_path.exists():
            shutil.rmtree(index_path)
            print(f"Deleted index at {index_path}")