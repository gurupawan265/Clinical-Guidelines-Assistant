import os
from dotenv import load_dotenv, find_dotenv

# Set threading and HuggingFace environment limits before importing heavy ML libraries
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Ensure environment variables are loaded securely from the root .env before importing agent logic
load_dotenv(find_dotenv())

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Dict, List, Optional
import uvicorn
import traceback

from src.agent.graph import app as workflow_app
from src.config import (
    TOPIC_TO_DOMAIN_MAP,
    BackendInitializationError,
    BackendRetrievalError,
    ConfigurationError,
    get_rag_retrieval_mode,
)
from src.directory.service import (
    AuthError,
    AuthenticatedUser,
    NotFoundError,
    PermissionDeniedError,
    authenticate_bearer_token,
    get_specialist_categories,
    store as directory_store,
)

app = FastAPI(title="Clinical Guidelines Assistant API")

# Configure CORS
# Allow setting CORS_ORIGINS from environment (e.g. "https://my-frontend.vercel.app,http://localhost:5173" or "*")
cors_origins_env = os.environ.get("CORS_ORIGINS", "*")
if cors_origins_env.strip() == "*":
    allow_origins = ["*"]
    allow_credentials = False
else:
    allow_origins = [origin.strip() for origin in cors_origins_env.split(",") if origin.strip()]
    allow_credentials = True

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=allow_credentials,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# In-memory dictionary for conversation history
# conversation_id -> list of chat messages
conversations: Dict[str, List[Dict[str, str]]] = {}

class ChatRequest(BaseModel):
    message: str
    conversation_id: str

class Source(BaseModel):
    title: str
    url: str
    section_path: str = ""
    publisher: str = ""
    excerpt: str = ""

class ChatResponse(BaseModel):
    answer: str
    route: str
    sources: List[Source]


class VisitPrepRequest(BaseModel):
    topic: str


class VisitPrepSection(BaseModel):
    key: str
    title: str
    has_evidence: bool
    message: str = ""
    items: List[str] = []
    sources: List[Source] = []


class VisitPrepResponse(BaseModel):
    topic: str
    disclaimer: str
    sections: Dict[str, VisitPrepSection]


class AppointmentCreateRequest(BaseModel):
    doctor_id: str
    topic_category: str
    preferred_date: str
    note: str = ""


class AppointmentStatusRequest(BaseModel):
    status: str


class RoleUpdateRequest(BaseModel):
    role: str


def _require_auth_user(authorization: Optional[str] = Header(default=None)) -> AuthenticatedUser:
    try:
        return authenticate_bearer_token(authorization)
    except AuthError as e:
        raise HTTPException(status_code=401, detail=str(e))


@app.get("/specialists")
def list_specialists():
    return {"categories": get_specialist_categories()}


@app.get("/doctors")
def list_doctors_endpoint(
    specialty: Optional[str] = None,
    category: Optional[str] = None,
    query: Optional[str] = None,
):
    return {
        "is_demo": True,
        "doctors": directory_store.list_doctors(specialty=specialty, category=category, query=query),
    }


@app.get("/doctors/{doctor_id}")
def get_doctor_endpoint(doctor_id: str):
    try:
        return directory_store.get_doctor(doctor_id)
    except NotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/appointments", status_code=201)
def create_appointment_endpoint(
    req: AppointmentCreateRequest,
    user: AuthenticatedUser = Depends(_require_auth_user),
):
    try:
        return directory_store.create_appointment(
            user=user,
            doctor_id=req.doctor_id,
            topic_category=req.topic_category,
            preferred_date=req.preferred_date,
            note=req.note,
        )
    except PermissionDeniedError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except NotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/appointments")
def list_appointments_endpoint(
    user: AuthenticatedUser = Depends(_require_auth_user),
):
    return {"role": user.role, "appointments": directory_store.list_appointments(user)}


@app.patch("/appointments/{request_id}")
def update_appointment_status_endpoint(
    request_id: str,
    req: AppointmentStatusRequest,
    user: AuthenticatedUser = Depends(_require_auth_user),
):
    try:
        return directory_store.update_appointment_status(user, request_id, req.status)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except PermissionDeniedError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except NotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.patch("/admin/users/{target_user_id}/role")
def admin_update_role_endpoint(
    target_user_id: str,
    req: RoleUpdateRequest,
    user: AuthenticatedUser = Depends(_require_auth_user),
):
    try:
        return directory_store.admin_update_role(user, target_user_id, req.role)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except PermissionDeniedError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except NotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

LEGACY_SUPPORTED_TOPICS = [
    "Asthma",
    "COPD",
    "Dengue",
    "Diabetes",
    "Hypertension",
    "Tuberculosis",
]


@app.get("/health")
def health_check():
    try:
        mode = get_rag_retrieval_mode()
    except ConfigurationError:
        mode = "legacy"
    supported_topics = (
        sorted(TOPIC_TO_DOMAIN_MAP.keys())
        if mode == "hybrid"
        else list(LEGACY_SUPPORTED_TOPICS)
    )
    return {
        "status": "ok",
        "retrieval_mode": mode,
        "supported_topics": supported_topics,
    }

@app.get("/test-groq")
def test_groq():
    groq_key = os.environ.get("GROQ_API_KEY")
    if not groq_key:
        return {"status": "error", "message": "GROQ_API_KEY environment variable is missing on server"}
    try:
        from src.rag.chain import llm
        res = llm.invoke("Hi").content
        return {"status": "ok", "response": res}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/test-chroma")
def test_chroma():
    try:
        mode = get_rag_retrieval_mode()
    except ConfigurationError as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "error_type": "configuration_error", "message": str(e)},
        )

    try:
        if mode == "hybrid":
            from src.rag.chain import get_hybrid_retriever

            retriever = get_hybrid_retriever()
        else:
            from src.rag.vector_store import get_vector_store

            vs = get_vector_store()
    except (BackendInitializationError, FileNotFoundError) as e:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "error_type": "initialization_error", "message": str(e)},
        )
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "error_type": "initialization_error", "message": str(e)},
        )

    try:
        if mode == "hybrid":
            docs = retriever.get_documents("asthma", top_k=1)
        else:
            docs = vs.similarity_search("asthma", k=1)
        return {"status": "ok", "mode": mode, "docs_count": len(docs)}
    except (BackendRetrievalError, Exception) as e:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "error_type": "retrieval_error", "message": str(e)},
        )


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    if not req.message or not req.conversation_id:
        raise HTTPException(status_code=400, detail="message and conversation_id are required")

    try:
        get_rag_retrieval_mode()
    except ConfigurationError as e:
        return JSONResponse(
            status_code=500,
            content={"error_type": "configuration_error", "detail": str(e)},
        )

    # Retrieve existing history
    chat_history = conversations.get(req.conversation_id, [])
    
    # Invoke LangGraph
    try:
        result = workflow_app.invoke({
            "query": req.message,
            "chat_history": chat_history
        })
    except ConfigurationError as e:
        return JSONResponse(
            status_code=500,
            content={"error_type": "configuration_error", "detail": str(e)},
        )
    except (BackendInitializationError, FileNotFoundError) as e:
        return JSONResponse(
            status_code=503,
            content={"error_type": "initialization_error", "detail": str(e)},
        )
    except BackendRetrievalError as e:
        return JSONResponse(
            status_code=503,
            content={"error_type": "retrieval_error", "detail": str(e)},
        )
    except RuntimeError as e:
        if "temporarily unavailable" in str(e):
            return ChatResponse(
                answer=str(e),
                route="general-info",
                sources=[]
            )
        print(f"[ERROR] Workflow RuntimeError: {e}")
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"error_type": "internal_error", "detail": f"Internal Server Error: {str(e)}"},
        )
    except Exception as e:
        print(f"[ERROR] Workflow Exception: {e}")
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"error_type": "internal_error", "detail": f"Internal Server Error: {str(e)}"},
        )
    
    # Extract values from state
    answer = result.get("response", "No response generated.")
    route = result.get("route", "general-info")
    raw_sources = result.get("sources", [])

    lowered_answer = answer.lower()
    is_refusal_or_blocked = (
        route in ("emergency", "out-of-scope")
        or "blocked because it contains specific medication dosages" in lowered_answer
        or "don't have enough relevant information in my clinical guideline sources" in lowered_answer
    )
    sources = [] if is_refusal_or_blocked else raw_sources

    # Update our in-memory store using the updated history from graph
    conversations[req.conversation_id] = result.get("chat_history", chat_history)

    return ChatResponse(
        answer=answer,
        route=route,
        sources=[
            Source(
                title=str(s.get("title", "")),
                url=str(s.get("url", "")),
                section_path=str(s.get("section_path", "")),
                publisher=str(s.get("publisher", "")),
                excerpt=str(s.get("excerpt", "")),
            )
            for s in sources
        ],
    )


@app.post("/visit-prep", response_model=VisitPrepResponse)
def visit_prep_endpoint(req: VisitPrepRequest):
    topic = (req.topic or "").strip()
    if not topic:
        raise HTTPException(status_code=400, detail="topic is required")

    try:
        mode = get_rag_retrieval_mode()
    except ConfigurationError as e:
        return JSONResponse(
            status_code=500,
            content={"error_type": "configuration_error", "detail": str(e)},
        )

    allowed_topics = (
        sorted(TOPIC_TO_DOMAIN_MAP.keys())
        if mode == "hybrid"
        else list(LEGACY_SUPPORTED_TOPICS)
    )
    allowed_lookup = {t.lower(): t for t in allowed_topics}
    canonical_topic = allowed_lookup.get(topic.lower())
    if not canonical_topic:
        raise HTTPException(
            status_code=400,
            detail=f"Topic '{topic}' is not supported in the active '{mode}' retrieval mode.",
        )

    from src.rag.visit_prep import generate_visit_prep_sheet

    try:
        sheet = generate_visit_prep_sheet(canonical_topic)
    except (BackendInitializationError, FileNotFoundError) as e:
        return JSONResponse(
            status_code=503,
            content={"error_type": "initialization_error", "detail": str(e)},
        )
    except BackendRetrievalError as e:
        return JSONResponse(
            status_code=503,
            content={"error_type": "retrieval_error", "detail": str(e)},
        )
    except Exception as e:
        print(f"[ERROR] VisitPrep Exception: {e}")
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"error_type": "internal_error", "detail": f"Internal Server Error: {str(e)}"},
        )

    return VisitPrepResponse(
        topic=sheet["topic"],
        disclaimer=sheet["disclaimer"],
        sections={
            key: VisitPrepSection(
                key=sec["key"],
                title=sec["title"],
                has_evidence=sec["has_evidence"],
                message=sec["message"],
                items=sec["items"],
                sources=[
                    Source(
                        title=str(s.get("title", "")),
                        url=str(s.get("url", "")),
                        section_path=str(s.get("section_path", "")),
                        publisher=str(s.get("publisher", "")),
                        excerpt=str(s.get("excerpt", "")),
                    )
                    for s in sec["sources"]
                ],
            )
            for key, sec in sheet["sections"].items()
        },
    )

if __name__ == "__main__":
    uvicorn.run("src.main:app", host="0.0.0.0", port=8000, reload=True)

