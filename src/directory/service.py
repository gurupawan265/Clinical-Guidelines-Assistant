"""
Server-enforced specialist directory, role management, and appointment request service.

Security guarantees:
- Valid roles: 'patient', 'doctor', 'admin'.
- Roles are set server-side only; self-promotion to 'admin' or 'doctor' is strictly forbidden.
- When SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are configured, Bearer tokens are
  verified against Supabase Auth `/auth/v1/user` (service role key stays backend-only).
- Without Supabase configured, an isolated in-memory store supports local demo workflows
  and strict automated permission testing (zero new dependencies).
"""

import os
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

import httpx

from src.directory.specialists import DEMO_DOCTORS, SPECIALIST_CATEGORY_MAP

VALID_ROLES = ("patient", "doctor", "admin")
VALID_STATUSES = ("pending", "accepted", "declined")


class AuthError(Exception):
    """Raised when authentication fails (HTTP 401)."""


class PermissionDeniedError(Exception):
    """Raised when a user lacks permission for an operation (HTTP 403)."""


class NotFoundError(Exception):
    """Raised when a requested resource is missing (HTTP 404)."""


@dataclass(frozen=True)
class AuthenticatedUser:
    id: str
    email: str
    role: str
    display_name: str = ""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_supabase_directory_configured() -> bool:
    return bool(
        os.environ.get("SUPABASE_URL", "").strip()
        and os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    )


def _supabase_headers() -> Dict[str, str]:
    key = os.environ["SUPABASE_SERVICE_ROLE_KEY"].strip()
    return {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }


def _supabase_url(path: str) -> str:
    return f"{os.environ['SUPABASE_URL'].strip().rstrip('/')}{path}"


class DirectoryStore:
    """
    Thread-safe in-memory directory & appointments store enforcing identical
    role and row-ownership rules as `sql/directory_rls_schema.sql`.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.profiles: Dict[str, Dict] = {}
        self.doctors: Dict[str, Dict] = {d["id"]: dict(d) for d in DEMO_DOCTORS}
        self.appointments: Dict[str, Dict] = {}

    def reset_for_tests(self) -> None:
        with self._lock:
            self.profiles.clear()
            self.doctors = {d["id"]: dict(d) for d in DEMO_DOCTORS}
            self.appointments.clear()

    def ensure_profile(self, user_id: str, email: str, display_name: str = "") -> Dict:
        with self._lock:
            if user_id not in self.profiles:
                # Server always defaults new accounts to 'patient'
                self.profiles[user_id] = {
                    "id": user_id,
                    "email": email,
                    "display_name": display_name or email.split("@")[0],
                    "role": "patient",
                    "created_at": _utc_now(),
                }
            return dict(self.profiles[user_id])

    def get_profile(self, user_id: str) -> Optional[Dict]:
        with self._lock:
            prof = self.profiles.get(user_id)
            return dict(prof) if prof else None

    def set_role_server_side(self, user_id: str, role: str) -> Dict:
        """Internal/admin-only role assignment helper."""
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role '{role}'. Must be one of {VALID_ROLES}.")
        with self._lock:
            if user_id not in self.profiles:
                raise NotFoundError(f"User profile '{user_id}' not found.")
            self.profiles[user_id]["role"] = role
            return dict(self.profiles[user_id])

    def list_doctors(
        self,
        specialty: Optional[str] = None,
        category: Optional[str] = None,
        query: Optional[str] = None,
    ) -> List[Dict]:
        spec_norm = (specialty or "").strip().lower()
        cat_norm = (category or "").strip().lower()
        q_norm = (query or "").strip().lower()

        with self._lock:
            results = []
            for doc in self.doctors.values():
                if spec_norm and doc["specialty"].lower() != spec_norm:
                    continue
                if cat_norm and cat_norm not in [c.lower() for c in doc.get("categories", [])]:
                    continue
                if q_norm:
                    haystack = " ".join([
                        doc["display_name"],
                        doc["specialty"],
                        doc.get("bio", ""),
                        " ".join(doc.get("categories", [])),
                    ]).lower()
                    if q_norm not in haystack:
                        continue
                results.append(dict(doc))
            return results

    def get_doctor(self, doctor_id: str) -> Dict:
        with self._lock:
            doc = self.doctors.get(doctor_id)
            if not doc:
                raise NotFoundError(f"Doctor '{doctor_id}' not found.")
            return dict(doc)

    def create_appointment(
        self,
        user: AuthenticatedUser,
        doctor_id: str,
        topic_category: str,
        preferred_date: str,
        note: str = "",
    ) -> Dict:
        if user.role != "patient":
            raise PermissionDeniedError("Only patients can send appointment requests.")
        with self._lock:
            doctor = self.doctors.get(doctor_id)
            if not doctor:
                raise NotFoundError(f"Doctor '{doctor_id}' not found.")
            req_id = str(uuid.uuid4())
            now = _utc_now()
            record = {
                "id": req_id,
                "patient_id": user.id,
                "patient_email": user.email,
                "doctor_id": doctor_id,
                "doctor_name": doctor["display_name"],
                "specialty": doctor["specialty"],
                "topic_category": topic_category.strip(),
                "preferred_date": preferred_date.strip(),
                "note": note.strip()[:500],
                "status": "pending",
                "created_at": now,
                "updated_at": now,
            }
            self.appointments[req_id] = record
            return dict(record)

    def list_appointments(self, user: AuthenticatedUser) -> List[Dict]:
        with self._lock:
            if user.role == "admin":
                return [dict(a) for a in self.appointments.values()]
            if user.role == "patient":
                return [dict(a) for a in self.appointments.values() if a["patient_id"] == user.id]
            if user.role == "doctor":
                owned_doctor_ids = {
                    d["id"] for d in self.doctors.values() if d.get("user_id") == user.id
                }
                return [
                    dict(a) for a in self.appointments.values() if a["doctor_id"] in owned_doctor_ids
                ]
            return []

    def update_appointment_status(
        self,
        user: AuthenticatedUser,
        request_id: str,
        new_status: str,
    ) -> Dict:
        if new_status not in ("accepted", "declined"):
            raise ValueError("Status must be 'accepted' or 'declined'.")
        with self._lock:
            appt = self.appointments.get(request_id)
            if not appt:
                raise NotFoundError(f"Appointment request '{request_id}' not found.")
            doctor = self.doctors.get(appt["doctor_id"])
            is_assigned_doctor = bool(
                user.role == "doctor" and doctor and doctor.get("user_id") == user.id
            )
            if not (user.role == "admin" or is_assigned_doctor):
                raise PermissionDeniedError(
                    "Only the assigned doctor or an admin can update this appointment request."
                )
            appt["status"] = new_status
            appt["updated_at"] = _utc_now()
            return dict(appt)

    def admin_update_role(self, actor: AuthenticatedUser, target_user_id: str, role: str) -> Dict:
        if actor.role != "admin":
            raise PermissionDeniedError("Only admins can assign or change user roles.")
        return self.set_role_server_side(target_user_id, role)


store = DirectoryStore()


def authenticate_bearer_token(authorization_header: Optional[str]) -> AuthenticatedUser:
    """
    Validates a Bearer token strictly on the server:
    - When Supabase env vars are configured, verifies via `GET /auth/v1/user` and reads
      the server-assigned role from `public.profiles`.
    - Otherwise rejects unauthenticated requests with 401.
    """
    if not authorization_header or not authorization_header.lower().startswith("bearer "):
        raise AuthError("Missing or invalid Authorization Bearer token.")

    token = authorization_header.split(" ", 1)[1].strip()
    if not token:
        raise AuthError("Empty Bearer token.")

    if not is_supabase_directory_configured():
        raise AuthError(
            "Authentication backend is not configured on this server (missing SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY)."
        )

    try:
        resp = httpx.get(
            _supabase_url("/auth/v1/user"),
            headers={
                "apikey": os.environ["SUPABASE_SERVICE_ROLE_KEY"].strip(),
                "Authorization": f"Bearer {token}",
            },
            timeout=10.0,
        )
    except httpx.HTTPError as e:
        raise AuthError(f"Failed to verify token with auth server: {e}") from e

    if resp.status_code != 200:
        raise AuthError("Invalid or expired access token.")

    user_data = resp.json()
    user_id = str(user_data.get("id", ""))
    email = str(user_data.get("email", ""))
    if not user_id:
        raise AuthError("Malformed auth user response.")

    prof = _fetch_or_create_supabase_profile(user_id, email)
    return AuthenticatedUser(
        id=user_id,
        email=email,
        role=str(prof.get("role", "patient")),
        display_name=str(prof.get("display_name", "")),
    )


def _fetch_or_create_supabase_profile(user_id: str, email: str) -> Dict:
    headers = _supabase_headers()
    get_resp = httpx.get(
        _supabase_url(f"/rest/v1/profiles?id=eq.{user_id}&select=*"),
        headers=headers,
        timeout=10.0,
    )
    if get_resp.status_code == 200:
        rows = get_resp.json()
        if rows:
            return rows[0]

    # Always create new profile as 'patient' on server
    create_resp = httpx.post(
        _supabase_url("/rest/v1/profiles"),
        headers={**headers, "Prefer": "return=representation"},
        json={"id": user_id, "email": email, "display_name": email.split("@")[0], "role": "patient"},
        timeout=10.0,
    )
    if create_resp.status_code in (200, 201) and create_resp.json():
        return create_resp.json()[0]
    return {"id": user_id, "email": email, "role": "patient"}


def get_specialist_categories() -> List[Dict[str, str]]:
    return list(SPECIALIST_CATEGORY_MAP)
