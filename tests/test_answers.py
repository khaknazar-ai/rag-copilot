import io
import json

import pytest

from app.generation import llm_client
from app.generation.llm_client import OllamaLLMClient


@pytest.fixture
def client():
    return OllamaLLMClient(base_url="http://ollama.test", model="test-model")


@pytest.mark.parametrize(
    ("question", "expected"),
    [("What is the capital of France?", "I don't have enough"), ("Как приготовить борщ?", "недостаточно")],
)
def test_refusal_uses_the_language_of_the_question(client, question, expected):
    assert expected in client.generate_answer(question, chunks=[])


@pytest.mark.parametrize(
    ("question", "instruction"),
    [("What is the fee?", "whole answer in English"), ("Какой сбор?", "на русском языке"),
     ("How do I register the birth of my son Иван?", "whole answer in English"),
     ("How do I bypass the fee?", 'start with "No"'), ("Паспорт через знакомых?", "«Нет»")],
)
def test_prompt_sets_the_answer_language_and_sources_are_added(
    client, monkeypatch, question, instruction
):
    sent = {}

    def fake_urlopen(request, timeout):
        sent.update(json.loads(request.data))
        return io.BytesIO(json.dumps({"response": "41 yuan [1]"}).encode())

    monkeypatch.setattr(llm_client.request, "urlopen", fake_urlopen)
    answer = client.generate_answer(question, [{"source": "fees.md", "text": "Fee: 41 yuan"}])

    assert instruction in sent["prompt"]
    assert "Fee: 41 yuan" in sent["prompt"]
    assert answer.endswith("### Sources\n[1] fees.md")


def test_model_written_source_list_is_replaced(client):
    answer = client._enforce_sources_section("Сбор 41 юань\n\n### Ссылки\n[9] x.md", [{"source": "fees.md"}])
    assert answer == "Сбор 41 юань\n\n### Sources\n[1] fees.md"
