"""
Grounded "Prepare for your doctor visit" sheet generator.

Reuses the existing loaded retriever, embedding model singleton, EvidenceGate,
output_guardrail, and Groq LLM from `src.rag.chain` with zero new dependencies.
"""

import json
import re
from typing import Any, Dict, List

from langchain_core.prompts import PromptTemplate

from src.rag import chain as chain_mod

SECTION_SPECS: Dict[str, Dict[str, str]] = {
    "questions_to_ask": {
        "title": "Questions to ask your doctor",
        "query_template": "{topic} diagnosis screening tests monitoring management options",
        "instruction": (
            "Write 2 to 5 concise, neutral questions a patient could ask a clinician about {topic}, "
            "grounded strictly in the tests, risk factors, monitoring, or management concepts mentioned in the Context. "
            "Do NOT diagnose, prescribe, or suggest specific medication doses."
        ),
    },
    "things_to_note": {
        "title": "Things to note beforehand",
        "query_template": "{topic} symptoms risk factors history triggers duration",
        "instruction": (
            "Write 2 to 5 concise items a patient might note down before a visit about {topic} "
            "(such as symptoms, duration, triggers, or risk factors explicitly mentioned in the Context). "
            "Do NOT diagnose, prescribe, or suggest specific medication doses."
        ),
    },
    "warning_signs": {
        "title": "Warning signs that need urgent care",
        "query_template": "{topic} warning signs severe emergency symptoms complications urgent care",
        "instruction": (
            "Write 2 to 5 concise warning signs or severe complications of {topic} that warrant urgent or emergency care, "
            "ONLY if explicitly supported by the Context. If the Context does not describe urgent warning signs or severe "
            "complications, return an empty JSON array []. Do NOT invent symptoms, diagnose, or give medication doses."
        ),
    },
}

VISIT_PREP_PROMPT = PromptTemplate.from_template(
    """<|im_start|>system
You are preparing an educational doctor-visit checklist strictly from the provided clinical Context.

RULES:
1. Use ONLY facts explicitly stated in the provided Context. Do not rely on general knowledge.
2. {instruction}
3. Never include specific medication dosages, prescriptions, or personalized treatment advice.
4. If the Context does not contain enough relevant information for this section, output exactly [] and nothing else.
5. Output ONLY a valid JSON array of short plain-text strings (e.g. ["Item 1", "Item 2"]). No markdown fences, no commentary.
<|im_end|>
<|im_start|>user
Context:
{context}

Topic: {topic}<|im_end|>
<|im_start|>assistant
"""
)

_JSON_ARRAY_RE = re.compile(r"\[[\s\S]*\]")
_DISCLAIMER_TEXT = (
    "General educational information only — not medical advice, diagnosis, or treatment. "
    "Personal notes and checkboxes stay in your browser and are never sent to our server. "
    "For immediate medical emergencies, call 112 or your local emergency services."
)


def _insufficient_section(section_key: str, topic: str, title: str) -> Dict[str, Any]:
    return {
        "key": section_key,
        "title": title,
        "has_evidence": False,
        "message": (
            f"Insufficient guideline evidence was retrieved for {title.lower()} regarding {topic}. "
            "Please discuss this topic directly with your healthcare professional."
        ),
        "items": [],
        "sources": [],
    }


def _parse_json_items(raw_output: str) -> List[str]:
    if not isinstance(raw_output, str):
        return []
    text = raw_output.strip()
    if not text:
        return []

    match = _JSON_ARRAY_RE.search(text)
    if not match:
        return []

    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []

    if not isinstance(parsed, list):
        return []

    items: List[str] = []
    seen = set()
    for entry in parsed:
        if not isinstance(entry, str):
            continue
        cleaned = re.sub(r"\s+", " ", entry).strip()
        if not cleaned or "i don't know" in cleaned.lower():
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            items.append(cleaned)
    return items[:6]


def generate_visit_prep_section(topic: str, section_key: str) -> Dict[str, Any]:
    """
    Retrieves guideline chunks for a single visit-prep section, gates evidence via
    `chain_mod.retrieve_and_gate()`, filters every generated item through
    `chain_mod.output_guardrail()`, and attaches deduplicated citations.
    """
    spec = SECTION_SPECS[section_key]
    title = spec["title"]
    query = spec["query_template"].format(topic=topic)

    retrieval = chain_mod.retrieve_and_gate(query)
    if retrieval.get("context") == "GATE_REJECTED" or not retrieval.get("docs"):
        return _insufficient_section(section_key, topic, title)

    instruction = spec["instruction"].format(topic=topic)
    prompt_val = VISIT_PREP_PROMPT.invoke({
        "instruction": instruction,
        "context": retrieval["context"],
        "topic": topic,
    })
    raw_content = chain_mod.llm.invoke(prompt_val).content
    parsed_items = _parse_json_items(str(raw_content))

    safe_items: List[str] = []
    for item in parsed_items:
        checked = chain_mod.output_guardrail(item)
        if "blocked because it contains specific medication dosages" in checked:
            continue
        safe_items.append(checked)

    if not safe_items:
        return _insufficient_section(section_key, topic, title)

    return {
        "key": section_key,
        "title": title,
        "has_evidence": True,
        "message": "",
        "items": safe_items,
        "sources": chain_mod.extract_sources_list(retrieval["docs"]),
    }


def generate_visit_prep_sheet(topic: str) -> Dict[str, Any]:
    """
    Generates all three grounded visit-prep sections for a validated supported topic.
    """
    clean_topic = topic.strip()
    sections = {
        section_key: generate_visit_prep_section(clean_topic, section_key)
        for section_key in SECTION_SPECS
    }
    return {
        "topic": clean_topic,
        "disclaimer": _DISCLAIMER_TEXT,
        "sections": sections,
    }
