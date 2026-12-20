import numpy as np
import pandas as pd
import pytest

pytest.importorskip("langchain_ollama")
pytest.importorskip("langchain_community")
pytest.importorskip("faiss")

from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402
from langchain_core.language_models import FakeListLLM  # noqa: E402

import gurulearn.AgentQA as qa  # noqa: E402


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(qa, "make_embeddings", lambda spec: DeterministicFakeEmbedding(size=16))
    monkeypatch.setattr(qa, "make_llm", lambda spec, temperature=None: FakeListLLM(responses=["an answer"] * 5))


def test_build_query_reload(tmp_path):
    df = pd.DataFrame({
        "title": ["a", "b", None],
        "review": ["good", np.nan, "bad"],
        "rating": np.array([5, 4, 1]),
        "tags": [["x"], ["y"], ["z"]],
    })
    agent = qa.QAAgent(data=df, page_content_fields=["title", "review"],
                       metadata_fields=["rating", "tags"], db_location=tmp_path)
    res = agent.query("what?", return_sources=True)
    assert res["answer"] == "an answer"
    assert {s["metadata"]["rating"] for s in res["sources"]} == {1, 4, 5}
    assert agent.add_documents(pd.DataFrame({"title": ["c"]}), "title") == 1
    ids = {d.metadata["id"] for d in qa.QAAgent(db_location=tmp_path).similarity_search("c", k=10)}
    assert ids == {"0", "1", "2", "3"}  # ids keep counting after add_documents


def test_empty_documents_give_clear_error(tmp_path):
    with pytest.raises(ValueError, match="No documents"):
        qa.QAAgent(data=pd.DataFrame({"a": [1]}), page_content_fields="missing",
                   db_location=tmp_path)
