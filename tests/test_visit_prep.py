from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import src.main as main_mod
import src.rag.chain as chain_mod
from src.rag import visit_prep


def _make_doc(content: str, title: str, url: str, section_path: str = "", publisher: str = "") -> Document:
    return Document(
        page_content=content,
        metadata={
            "title": title,
            "url": url,
            "section_path": section_path,
            "publisher": publisher,
        },
    )


def test_visit_prep_rejects_unsupported_topic_in_legacy_mode(monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVAL_MODE", "legacy")
    client = TestClient(main_mod.app)

    resp = client.post("/visit-prep", json={"topic": "Chronic Kidney Disease"})
    assert resp.status_code == 400
    assert "not supported" in resp.json()["detail"].lower()


def test_visit_prep_handles_missing_evidence_and_guardrail_filtering(monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVAL_MODE", "hybrid")
    client = TestClient(main_mod.app)

    ckd_doc = _make_doc(
        "CKD is diagnosed using blood eGFR and urine albumin tests. Diabetes and hypertension are major risk factors.",
        title="Chronic Kidney Disease (CKD)",
        url="https://www.niddk.nih.gov/health-information/kidney-disease/chronic-kidney-disease-ckd",
        section_path="CKD > Overview",
        publisher="NIDDK (NIH)",
    )

    def _fake_retrieve(query: str):
        if "warning signs" in query.lower():
            return {"context": "GATE_REJECTED", "docs": []}
        return {"context": ckd_doc.page_content, "docs": [ckd_doc]}

    replies = iter([
        '["What blood and urine tests check kidney function?", "Take 500 mg of medicine daily."]',
        '["Note any history of diabetes or high blood pressure.", "Take 2 g of antibiotic daily."]',
    ])

    with (
        patch.object(chain_mod, "retrieve_and_gate", side_effect=_fake_retrieve),
        patch.object(chain_mod, "llm", RunnableLambda(lambda _in: AIMessage(content=next(replies)))),
    ):
        resp = client.post("/visit-prep", json={"topic": "Chronic Kidney Disease"})

    assert resp.status_code == 200
    data = resp.json()
    assert data["topic"] == "Chronic Kidney Disease"
    assert "browser" in data["disclaimer"].lower()

    q_sec = data["sections"]["questions_to_ask"]
    assert q_sec["has_evidence"] is True
    assert q_sec["items"] == ["What blood and urine tests check kidney function?"]
    assert len(q_sec["sources"]) == 1
    assert q_sec["sources"][0]["publisher"] == "NIDDK (NIH)"
    assert q_sec["sources"][0]["section_path"] == "CKD > Overview"

    n_sec = data["sections"]["things_to_note"]
    assert n_sec["has_evidence"] is True
    assert n_sec["items"] == ["Note any history of diabetes or high blood pressure."]

    w_sec = data["sections"]["warning_signs"]
    assert w_sec["has_evidence"] is False
    assert w_sec["items"] == []
    assert w_sec["sources"] == []
    assert "insufficient guideline evidence" in w_sec["message"].lower()


def test_visit_prep_empty_json_returns_insufficient_evidence():
    doc = _make_doc("General info only.", "WHO Asthma", "https://who.int/asthma")
    with (
        patch.object(chain_mod, "retrieve_and_gate", return_value={"context": doc.page_content, "docs": [doc]}),
        patch.object(chain_mod, "llm", RunnableLambda(lambda _in: AIMessage(content="[]"))),
    ):
        sec = visit_prep.generate_visit_prep_section("Asthma", "warning_signs")

    assert sec["has_evidence"] is False
    assert sec["items"] == []
    assert sec["sources"] == []
