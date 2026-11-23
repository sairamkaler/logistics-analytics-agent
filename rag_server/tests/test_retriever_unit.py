from types import SimpleNamespace

import pytest
from qdrant_client.http import models

from mcp_common.config import CommonConfig, RagConfig
from rag_server.retriever import Retriever
from rag_server.utils import create_app


class FakeClient:
    def __init__(self):
        self.calls = []

    def query_points(self, **kwargs):
        self.calls.append(kwargs)
        point = SimpleNamespace(id=1, payload={"text": "Refunds within 14 days.", "document_name": "POL-APPROVAL"})
        return SimpleNamespace(points=[point])


def make_retriever():
    embedder = SimpleNamespace(embed_query=lambda q: [0.1, 0.2])
    sparse = SimpleNamespace(embed_query=lambda q: models.SparseVector(indices=[1], values=[1.0]))
    reranker = SimpleNamespace(score=lambda q, texts: [0.9] * len(texts), model_name="fake")
    client = FakeClient()
    return Retriever(RagConfig(collection="docs"), client, embedder, sparse, reranker), client


def test_filters_are_applied_to_both_prefetches():
    retriever, client = make_retriever()
    result = retriever.search("refund", filters={"source_file": "POL-APPROVAL", "page": [3, 4]})

    expected = models.Filter(must=[
        models.FieldCondition(key="document_name", match=models.MatchAny(any=["POL-APPROVAL"])),
        models.FieldCondition(key="page_number", match=models.MatchAny(any=[3, 4])),
    ])
    prefetches = client.calls[0]["prefetch"]
    assert len(prefetches) == 2 and all(p.filter == expected for p in prefetches)
    assert result["chunks"][0]["source_file"] == "POL-APPROVAL"


@pytest.mark.parametrize("filters", [None, {}])
def test_no_filters_means_no_qdrant_filter(filters):
    retriever, client = make_retriever()
    retriever.search("refund", filters=filters)
    assert all(p.filter is None for p in client.calls[0]["prefetch"])


@pytest.mark.parametrize("filters, message", [
    ({"author": "x"}, "Unknown filter key 'author'"),
    ({"page": []}, "Filter 'page'"),
    ({"page": ["3", 4]}, "Filter 'page'"),
    ({"type": True}, "Filter 'type'"),
    ({"type": {"a": 1}}, "Filter 'type'"),
])
def test_invalid_filters_are_rejected_before_searching(filters, message):
    retriever, client = make_retriever()
    with pytest.raises(ValueError, match=message):
        retriever.search("refund", filters=filters)
    assert client.calls == []


def test_app_refuses_to_start_without_auth_token():
    retriever, _ = make_retriever()
    with pytest.raises(RuntimeError, match="MCP_AUTH_TOKEN must be set"):
        create_app(retriever, CommonConfig(auth_token=None))


def test_app_requires_bearer_token_when_set():
    from starlette.testclient import TestClient

    retriever, _ = make_retriever()
    client = TestClient(create_app(retriever, CommonConfig(auth_token="secret")))
    assert client.post("/mcp", json={}).status_code == 401
