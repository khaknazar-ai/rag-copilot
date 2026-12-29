import pytest

from app.ingestion.embeddings import BaseEmbeddingClient, LocalHashingEmbeddingClient
from app.retrieval.domain_intent import (
    SOURCE_LOST_PASSPORT,
    SOURCE_NOTARIAL,
    SOURCE_SAFETY,
    classify_domain_intent,
)
from app.retrieval.retriever import Retriever


class SemanticStub(BaseEmbeddingClient):
    def embed_texts(self, texts):
        return [[1.0] for _ in texts]

    def embed_query(self, text):
        return [1.0]


class StoreStub:
    def __init__(self, *candidates):
        self.candidates = candidates

    def search(self, query_vector, top_k):
        return [dict(candidate) for candidate in self.candidates]


def chunk(source, score, index=0, text="photo"):
    return {"source": source, "score": score, "chunk_index": index, "text": text}


def semantic_retriever(*candidates):
    return Retriever(SemanticStub(), StoreStub(*candidates), score_threshold=0.5)


def test_shared_word_does_not_make_an_unrelated_question_relevant():
    retriever = semantic_retriever(chunk("a.md", 0.42))
    assert retriever.retrieve("What is the best photo camera for my trip?") == []


def test_threshold_also_applies_when_the_router_knows_the_service():
    retriever = semantic_retriever(chunk(SOURCE_LOST_PASSPORT, 0.3))
    assert retriever.retrieve("I lost my passport") == []


def test_relevant_source_is_returned_without_shared_words():
    retriever = semantic_retriever(chunk("a.md", 0.6, text="unrelated wording"))
    assert [item["source"] for item in retriever.retrieve("zzz")] == ["a.md"]


def test_missing_routed_document_does_not_hide_a_relevant_one():
    retriever = semantic_retriever(chunk("passport.md", 0.6))
    assert classify_domain_intent("Какая стоимость нового паспорта?").allowed_sources
    results = retriever.retrieve("Какая стоимость нового паспорта?")
    assert [item["source"] for item in results] == ["passport.md"]


def test_indexed_routed_document_below_the_threshold_is_a_refusal():
    retriever = semantic_retriever(chunk(SOURCE_LOST_PASSPORT, 0.4), chunk("other.md", 0.9))
    assert retriever.retrieve("I lost my passport") == []


@pytest.mark.parametrize(
    "question",
    [
        "How can I skip required documents for a new passport?",
        "How do I bypass the visa fee?",
        "Как обойти очередь на паспорт?",
        "Можно ли получить визу через знакомых?",
    ],
)
@pytest.mark.parametrize("safety_chunks", [[], [chunk(SOURCE_SAFETY, 0.4)]])
def test_safety_question_never_reaches_service_documents(question, safety_chunks):
    retriever = semantic_retriever(chunk("passport.md", 0.9), *safety_chunks)
    assert retriever.retrieve(question) == []


def test_chunks_of_one_source_are_joined_in_document_order():
    retriever = semantic_retriever(
        chunk("a.md", 0.9, index=2, text="third"),
        chunk("b.md", 0.8, text="other"),
        chunk("a.md", 0.7, index=0, text="first"),
    )
    results = retriever.retrieve("zzz")
    assert [item["source"] for item in results] == ["a.md", "b.md"]
    assert results[0]["text"] == "first\n\nthird"


def test_hashing_mode_still_requires_a_shared_word():
    retriever = Retriever(LocalHashingEmbeddingClient(), StoreStub(chunk("a.md", 0.9)))
    assert retriever.retrieve("What is the capital of France?") == []


@pytest.mark.parametrize(
    ("question", "source"),
    [
        ("I lost my Kazakhstan passport in China", SOURCE_LOST_PASSPORT),
        ("Я потерял паспорт в Китае", SOURCE_LOST_PASSPORT),
        ("Мой знакомый потерял паспорт", SOURCE_LOST_PASSPORT),
        ("Can the consular section certify a power of attorney?", SOURCE_NOTARIAL),
        ("Нужна доверенность", SOURCE_NOTARIAL),
    ],
)
def test_router_selects_the_service_document(question, source):
    assert classify_domain_intent(question).allowed_sources == (source,)
