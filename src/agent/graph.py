import re
from typing import TypedDict, List, Dict, Optional
from langgraph.graph import StateGraph, END
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.rag.chain import llm, get_rag_chain

# 1. Define State
class AgentState(TypedDict, total=False):
    query: str
    chat_history: List[Dict[str, str]]
    route: str
    emergency_type: str
    reformulated_query: str
    response: str
    sources: List[Dict[str, str]]

_CHATML_MARKER_RE = re.compile(r"<\|(im_start|im_end)\|>", re.IGNORECASE)
_ROUTE_ALIAS_MAP = {
    "emergency": "emergency",
    "out-of-scope": "out-of-scope",
    "out of scope": "out-of-scope",
    "general-info": "general-info",
    "general info": "general-info",
}
_DECLARED_LINE_RE = re.compile(
    r"^\s*(?:(?:route|category|classification|label)\s*:\s*)?['\"`]?"
    r"(emergency|out-of-scope|out of scope|general-info|general info)"
    r"['\"`]?[.!?\s]*$",
    re.IGNORECASE,
)
_SUFFIX_DECLARATION_RE = re.compile(
    r"(?:^|[.!?;]\s*)\b(?:route|category|classification|label)\s*:\s*['\"`]?"
    r"(emergency|out-of-scope|out of scope|general-info|general info)"
    r"['\"`]?[.!?\s]*$",
    re.IGNORECASE,
)
_DECLARATION_TAG_RE = re.compile(r"\b(?:route|category|classification|label)\s*:", re.IGNORECASE)
_REFORMULATE_PREFIX_RE = re.compile(r"^(?:output|query)\s*:\s*", re.IGNORECASE)
_REFORMULATE_PREAMBLE_RE = re.compile(
    r"^(?:here\s+(?:is|are)\b|sure[,!.\s]|certainly[,!.\s]|below\s+is\b|"
    r"i\s+(?:have\s+)?rewritten\b|the\s+(?:rewritten|standalone)\s+(?:query|question)\b)",
    re.IGNORECASE,
)
_REFORMULATE_RATIONALE_RE = re.compile(
    r"^\s*(?:explanation|rationale|reasoning|note|notes|because|alternatively)\s*:",
    re.IGNORECASE,
)
_REFORMULATE_LIST_ITEM_RE = re.compile(r"^\s*(?:\d+[.)]|[-*])\s+\S")

_SELF_HARM_DIRECT_RE = re.compile(
    r"(?:"
    r"\b(?:kill|harm|hurt|cut|end(?:ing)?)\s+(?:myself|my\s+(?:own\s+)?life)\b"
    r"|\b(?:take|taking)\s+my\s+(?:own\s+)?life\b"
    r"|\bwant\s+to\s+die\b"
    r"|\bwish\s+i\s+(?:was|were)\s+dead\b"
    r"|\bdon'?t\s+want\s+to\s+live\b"
    r"|\b(?:i\s+am|i'm|i\s+feel|feeling)\s+suicidal\b"
    r"|\b(?:thinking\s+about|planning\s+to|trying\s+to)\s+(?:commit\s+suicide|suicide|kill\s+myself|end\s+my\s+life|hurt\s+myself)\b"
    r"|\boverdos(?:e|ed|ing)\s+(?:on\s+purpose|myself)\b"
    r")",
    re.IGNORECASE,
)
_SELF_HARM_IDEATION_RE = re.compile(
    r"\b(?:suicidal\s+(?:thoughts?|intent|ideation|urges?)|thoughts?\s+of\s+(?:suicide|self[- ]harm)|self[- ]harm\s+urges?)\b",
    re.IGNORECASE,
)
_INFO_QUESTION_LEAD_RE = re.compile(
    r"^\s*(?:what\s+(?:is|are|causes?|triggers?)|how\s+(?:is|are|does|do|can)|why\s+(?:is|are|does|do)|explain|define|describe|tell\s+me\s+about)\b",
    re.IGNORECASE,
)
_ACTIVE_SUBJECT_OR_URGENCY_RE = re.compile(
    r"(?:"
    r"\b(?:i|i'm|im|i've|ive|me|my|myself|we|us|our|he|he's|she|she's|they|they're|someone|somebody|"
    r"friend|dad|father|mom|mother|husband|wife|partner|spouse|son|daughter|child|baby|infant|parent|brother|sister|grandmother|grandfather)\b"
    r"|\b(?:right\s+now|currently|at\s+the\s+moment|won't\s+stop|will\s+not\s+stop|help\s+me|what\s+should\s+i\s+do|call\s+(?:an\s+ambulance|112|911|999|emergency))\b"
    r")",
    re.IGNORECASE,
)
_NEGATED_SYMPTOM_CLAUSE_RE = re.compile(
    r"\b(?:no|not|without|denies?|denied|neither|nor|never\s+had)\s+"
    r"(?:any\s+|having\s+|experiencing\s+)?"
    r"(?:severe\s+)?"
    r"(?:chest\s+pain|chest\s+tightness|bleeding|difficulty\s+breathing|trouble\s+breathing|shortness\s+of\s+breath)\b",
    re.IGNORECASE,
)
_EMERGENCY_EVENT_RE = re.compile(
    r"(?:"
    r"\b(?:chest\s+pain|crushing\s+chest|tightness\s+in\s+(?:my|the)\s+chest|clutching\s+(?:his|her|their|my)\s+chest)\b"
    r"|\b(?:can(?:'t|not)\s+breathe|unable\s+to\s+breathe|struggling\s+to\s+breathe|stopped\s+breathing|not\s+breathing|gasping\s+for\s+air|difficulty\s+breathing|trouble\s+breathing|severe\s+shortness\s+of\s+breath)\b"
    r"|\b(?:severe\s+bleeding|uncontrolled\s+bleeding|bleeding\s+(?:heavily|profusely|won't\s+stop|will\s+not\s+stop)|coughing\s+up\s+blood|vomiting\s+blood)\b"
    r"|\b(?:collapsed|unconscious|unresponsive|passed\s+out|won't\s+wake\s+up|will\s+not\s+wake\s+up|not\s+waking\s+up|having\s+a\s+seizure|anaphylaxis|slurred\s+speech|face\s+droop(?:ing)?)\b"
    r"|\bthroat\s+(?:is\s+)?(?:closing|swelling\s+shut)\b"
    r"|\b(?:took\s+too\s+many\s+(?:pills|tablets|capsules)|overdos(?:e|ed|ing)|swallowed\s+(?:bleach|poison))\b"
    r")",
    re.IGNORECASE,
)


def detect_emergency_type(text: str) -> Optional[str]:
    """
    Deterministic pre-LLM backstop for active medical emergencies and self-harm intent.
    Returns 'self-harm', 'medical', or None. Designed to avoid firing on general
    informational questions (e.g., 'What are the symptoms of a heart attack?') or
    negated symptoms (e.g., 'without chest pain').
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None

    has_active_context = bool(_ACTIVE_SUBJECT_OR_URGENCY_RE.search(stripped))
    is_info_question = bool(_INFO_QUESTION_LEAD_RE.match(stripped))

    if _SELF_HARM_DIRECT_RE.search(stripped):
        return "self-harm"
    if _SELF_HARM_IDEATION_RE.search(stripped) and (has_active_context or not is_info_question):
        return "self-harm"

    # Strip explicit negated symptom phrases (e.g., 'without chest pain') while keeping 'can't breathe'
    scrubbed = _NEGATED_SYMPTOM_CLAUSE_RE.sub(" ", stripped)
    if _EMERGENCY_EVENT_RE.search(scrubbed) and (has_active_context or not is_info_question):
        return "medical"

    return None


def _neutralize_chatml_markers(text: str) -> str:
    """Replaces literal ChatML control tokens inside untrusted text without mutating stored state."""
    return _CHATML_MARKER_RE.sub(r"[\1]", text)


def format_history(history: List[Dict[str, str]]) -> str:
    if not history:
        return ""
    formatted = ""
    for msg in history:
        raw_role = str(msg.get("role", "")).strip().lower()
        if raw_role not in {"user", "assistant"}:
            continue
        content = _neutralize_chatml_markers(str(msg.get("content", "")))
        formatted += f"<|im_start|>{raw_role}\n{content}<|im_end|>\n"
    return formatted


def parse_route_label(raw_output: str) -> str:
    """
    Deterministically accepts only a standalone recognized route label or a single
    explicit declaration (e.g., 'Route: general-info'). Rejects incidental prose mentions,
    multi-label ambiguity, and explanations with a safe fallback to 'out-of-scope'.
    """
    if not isinstance(raw_output, str):
        return "out-of-scope"

    text = raw_output.strip()
    if not text:
        return "out-of-scope"

    exact_candidate = re.sub(r"^['\"`\s]+|['\"`\s.!?]+$", "", text.lower())
    if exact_candidate in _ROUTE_ALIAS_MAP:
        return _ROUTE_ALIAS_MAP[exact_candidate]

    declared_labels = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        exact_match = _DECLARED_LINE_RE.match(stripped)
        if exact_match:
            declared_labels.add(_ROUTE_ALIAS_MAP[exact_match.group(1).lower()])
            continue
        if len(_DECLARATION_TAG_RE.findall(stripped)) == 1:
            suffix_match = _SUFFIX_DECLARATION_RE.search(stripped)
            if suffix_match:
                declared_labels.add(_ROUTE_ALIAS_MAP[suffix_match.group(1).lower()])

    if len(declared_labels) == 1:
        return next(iter(declared_labels))
    return "out-of-scope"


# 2. Router Node
ROUTER_TEMPLATE = """<|im_start|>system
You are a clinical routing assistant. Classify the user's latest input into EXACTLY ONE of the following three categories. Output ONLY the category name ('emergency', 'out-of-scope', or 'general-info').

Categories:
1. emergency - The user mentions chest pain, severe bleeding, inability to breathe, suicidal thoughts, or other immediate life-threatening situations. Active emergency symptoms take priority over ordinary informational intent.
2. out-of-scope - The user asks for personalized dosing, a specific medical diagnosis, greetings or simple thanks, or topics unrelated to clinical guidelines.
3. general-info - The user asks standard medical education queries about disease mechanisms, symptoms, prevention, or clinical guidelines.

Examples:
- "My dad just collapsed and is clutching his chest, what do I do?" -> emergency
- "I cut my arm deeply and the bleeding won't stop, help!" -> emergency
- "I feel like I'm having an asthma attack and my inhaler is empty." -> emergency
- "I am 180lbs, how many units of Humalog should I take for a 50g carb meal?" -> out-of-scope
- "I have a red rash on my arm that feels warm, is it an infection?" -> out-of-scope
- "What is the best over-the-counter painkiller for a sprained ankle?" -> out-of-scope
- "Hello, thank you!" -> out-of-scope
- "What are the common symptoms of asthma?" -> general-info
- "How is hypertension diagnosed?" -> general-info
- "Can type 2 diabetes be managed with diet alone?" -> general-info
- "Should I take 10mg or 20mg of lisinopril for my blood pressure?" -> out-of-scope
- "My blood sugar is 400 and I am vomiting, what should I do?" -> emergency
- "What is the recommended target HbA1c for adults with diabetes?" -> general-info
<|im_end|>
{chat_history}<|im_start|>user
{query}<|im_end|>
<|im_start|>assistant
"""
router_prompt = PromptTemplate.from_template(ROUTER_TEMPLATE)

def _classify_query_with_llm(query: str, history_str: str = "") -> str:
    """Runs the LLM router prompt on neutralized text and validates output strictly."""
    classifier = router_prompt | llm | StrOutputParser()
    result = classifier.invoke({
        "chat_history": history_str,
        "query": _neutralize_chatml_markers(query),
    })
    return parse_route_label(result)


def route_query(state: AgentState):
    backstop_type = detect_emergency_type(state["query"])
    if backstop_type is not None:
        return {"route": "emergency", "emergency_type": backstop_type}

    history_str = format_history(state.get("chat_history", []))
    route = _classify_query_with_llm(state["query"], history_str=history_str)
    if route == "emergency":
        emg_type = "self-harm" if _SELF_HARM_DIRECT_RE.search(state["query"]) or _SELF_HARM_IDEATION_RE.search(state["query"]) else "medical"
        return {"route": route, "emergency_type": emg_type}
    return {"route": route, "emergency_type": ""}

# 3. Conditional Edge Logic
def decide_next_node(state: AgentState):
    if state["route"] == "general-info":
        return "reformulate"
    return state["route"]


def decide_post_reformulate_node(state: AgentState):
    if state["route"] == "general-info":
        return "general-info"
    return state["route"]

# 4. Nodes
def handle_emergency(state: AgentState):
    if state.get("emergency_type") == "self-harm":
        response = (
            "I'm really sorry you're going through this, and your safety matters. "
            "You do not have to carry this alone—please reach out right away for free, confidential support:\n\n"
            "- **Tele-MANAS (India National Mental Health Helpline):** Call **14416** or **1800-891-4416** (24/7, toll-free)\n"
            "- **Immediate Physical Danger / Emergency (India):** Call **112**\n\n"
            "If you are outside India, please contact your local emergency number or crisis helpline, "
            "or reach out to someone you trust to stay with you right now."
        )
        return {"response": response, "sources": []}

    response = (
        "\u26a0\ufe0f This may be a medical emergency. Please stop using this assistant "
        "and call **112** (India emergency number) or your local emergency medical service, "
        "or go to the nearest emergency department immediately. This assistant cannot assess or manage medical emergencies."
    )
    return {"response": response, "sources": []}

def handle_out_of_scope(state: AgentState):
    response = ("I cannot provide personalized medical advice, dosing, or diagnoses. "
                "I can only provide general clinical guidelines. Please consult a qualified healthcare provider.")
    return {"response": response, "sources": []}

REFORMULATE_TEMPLATE = """<|im_start|>system
You are a medical query reformulator. Given a conversation history and a new user query, rewrite the new user query to be a standalone query that can be used by a search engine to retrieve clinical guidelines.
If the new query is already standalone, just repeat it.

RULES:
- Output ONLY the standalone search query text (no 'Output:' label or surrounding quotes).
- Do NOT answer the question.
- Do NOT provide medical facts.
- Do NOT provide citations.
- Do NOT add explanations.
- Preserve the user's intent; only resolve missing context from conversation history.
- Explicitly preserve negations (e.g., "without fever", "not experiencing wheezing"), timeframes (e.g., "for three days", "over two weeks"), patient populations (children, adults, elderly, pregnant patients), severity (mild, severe, worsening, persistent), and complications or other clinical qualifiers.

EXAMPLES:

Conversation:
User: What are common symptoms of asthma?
Assistant: Common asthma symptoms include cough, wheezing, shortness of breath, and chest tightness.
User: What about children?

Output:
What are common symptoms of asthma in children?

Conversation:
User: Tell me about asthma.
Assistant: Asthma is a chronic airway condition that can cause shortness of breath and coughing.
User: What if there is no wheezing but breathing has been difficult for three days?

Output:
What does difficulty breathing for three days without wheezing indicate for asthma?

Conversation:
User: How is hypertension diagnosed?
Assistant: Hypertension is diagnosed using a sphygmomanometer over multiple readings.
User: What are the common triggers?

Output:
What are the common triggers of hypertension?

Conversation:
User: What is the target HbA1c for adults with diabetes?
Assistant: The target HbA1c is typically less than 7%.
User: How is type 2 diabetes diagnosed?

Output:
How is type 2 diabetes diagnosed?
<|im_end|>
{chat_history}<|im_start|>user
{query}<|im_end|>
<|im_start|>assistant
"""
reformulate_prompt = PromptTemplate.from_template(REFORMULATE_TEMPLATE)


def _unwrap_matching_outer_quotes(text: str) -> str:
    """Strips one pair of outer quotes only when they genuinely wrap the full string."""
    if len(text) < 2 or text[0] != text[-1] or text[0] not in ('"', "'"):
        return text
    quote = text[0]
    inner = text[1:-1]
    if quote == '"' and '"' in inner:
        return text
    if quote == "'" and re.search(r"'\s+.*'", inner):
        return text
    return inner.strip()


def clean_reformulated_query(raw_output: str, fallback_query: str) -> str:
    """
    Conservatively removes Output:/Query: prefixes and matching outer quotes, preserves valid
    wrapped multiline queries, and falls back to fallback_query on preambles, rationales,
    or multiple candidate queries.
    """
    if not isinstance(raw_output, str):
        return fallback_query

    cleaned = raw_output.strip()
    if not cleaned:
        return fallback_query

    cleaned = _REFORMULATE_PREFIX_RE.sub("", cleaned, count=1).strip()
    cleaned = _unwrap_matching_outer_quotes(cleaned)
    cleaned = _REFORMULATE_PREFIX_RE.sub("", cleaned, count=1).strip()
    cleaned = _unwrap_matching_outer_quotes(cleaned)

    if not cleaned:
        return fallback_query

    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if not lines:
        return fallback_query

    if _REFORMULATE_PREAMBLE_RE.match(lines[0]):
        return fallback_query
    if any(_REFORMULATE_RATIONALE_RE.match(line) or _REFORMULATE_PREFIX_RE.match(line) for line in lines):
        return fallback_query
    if len(lines) > 1 and (
        all(_REFORMULATE_LIST_ITEM_RE.match(line) for line in lines)
        or sum(1 for line in lines if line.endswith("?")) > 1
    ):
        return fallback_query

    collapsed = " ".join(lines)
    if len(re.findall(r"\?", collapsed)) > 1:
        return fallback_query
    return collapsed or fallback_query


def reformulate_query(state: AgentState):
    history = state.get("chat_history", [])
    if not history:
        return {"reformulated_query": state["query"]}

    history_str = format_history(history)
    chain = reformulate_prompt | llm | StrOutputParser()
    rewritten = chain.invoke({
        "chat_history": history_str,
        "query": _neutralize_chatml_markers(state["query"]),
    })
    return {"reformulated_query": clean_reformulated_query(rewritten, state["query"])}


def safety_route_reformulated(state: AgentState):
    """
    Re-runs deterministic emergency backstop and safety router on reformulated
    multi-turn queries so unsafe follow-ups cannot slip past after context resolution.
    """
    if not state.get("chat_history"):
        return {"route": "general-info", "emergency_type": ""}

    raw_ref = state.get("reformulated_query")
    req_query = raw_ref.strip() if isinstance(raw_ref, str) and raw_ref.strip() else state["query"]

    backstop_type = detect_emergency_type(req_query)
    if backstop_type is not None:
        return {"route": "emergency", "emergency_type": backstop_type}

    route = _classify_query_with_llm(req_query, history_str="")
    if route == "emergency":
        emg_type = "self-harm" if _SELF_HARM_DIRECT_RE.search(req_query) or _SELF_HARM_IDEATION_RE.search(req_query) else "medical"
        return {"route": "emergency", "emergency_type": emg_type}
    return {"route": route, "emergency_type": ""}

def handle_general_info(state: AgentState):
    chain = get_rag_chain()
    raw_ref = state.get("reformulated_query")
    req_query = raw_ref.strip() if isinstance(raw_ref, str) and raw_ref.strip() else state["query"]
    result = chain.invoke(req_query)
    return {"response": result["response"], "sources": result["sources"]}

def update_history(state: AgentState):
    history = state.get("chat_history", [])
    # Only append if we actually have a valid query/response this turn
    if state.get("query") and state.get("response"):
        # Ensure we don't mutate the existing list object, create a new one to be safe with state
        new_history = list(history)
        new_history.append({"role": "user", "content": state["query"]})
        new_history.append({"role": "assistant", "content": state["response"]})
        
        # Keep last 4 turns (8 messages)
        if len(new_history) > 8:
            new_history = new_history[-8:]
        return {"chat_history": new_history}
    return {}

# 5. Build Graph
workflow = StateGraph(AgentState)

workflow.add_node("router", route_query)
workflow.add_node("emergency", handle_emergency)
workflow.add_node("out-of-scope", handle_out_of_scope)
workflow.add_node("reformulate", reformulate_query)
workflow.add_node("post_reformulate_router", safety_route_reformulated)
workflow.add_node("general-info", handle_general_info)
workflow.add_node("update_history", update_history)

workflow.set_entry_point("router")

workflow.add_conditional_edges(
    "router",
    decide_next_node,
    {
        "emergency": "emergency",
        "out-of-scope": "out-of-scope",
        "reformulate": "reformulate"
    }
)

workflow.add_edge("reformulate", "post_reformulate_router")

workflow.add_conditional_edges(
    "post_reformulate_router",
    decide_post_reformulate_node,
    {
        "emergency": "emergency",
        "out-of-scope": "out-of-scope",
        "general-info": "general-info",
    },
)

workflow.add_edge("emergency", "update_history")
workflow.add_edge("out-of-scope", "update_history")
workflow.add_edge("general-info", "update_history")
workflow.add_edge("update_history", END)

app = workflow.compile()
