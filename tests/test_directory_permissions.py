from unittest.mock import patch

from fastapi.testclient import TestClient

import src.main as main_mod
from src.directory.service import AuthenticatedUser, store


def _setup_users():
    store.reset_for_tests()
    p1 = store.ensure_profile("pat-1", "patient1@example.com")
    p2 = store.ensure_profile("pat-2", "patient2@example.com")
    d1 = store.ensure_profile("demo-doctor-neph-user", "neph@example.com")
    store.set_role_server_side(d1["id"], "doctor")
    d2 = store.ensure_profile("demo-doctor-cardio-user", "cardio@example.com")
    store.set_role_server_side(d2["id"], "doctor")
    adm = store.ensure_profile("adm-1", "admin@example.com")
    store.set_role_server_side(adm["id"], "admin")
    return {
        "patient_1": AuthenticatedUser(p1["id"], p1["email"], "patient"),
        "patient_2": AuthenticatedUser(p2["id"], p2["email"], "patient"),
        "doctor_neph": AuthenticatedUser(d1["id"], d1["email"], "doctor"),
        "doctor_cardio": AuthenticatedUser(d2["id"], d2["email"], "doctor"),
        "admin": AuthenticatedUser(adm["id"], adm["email"], "admin"),
    }


def test_specialists_mapping_and_demo_directory_filters():
    store.reset_for_tests()
    client = TestClient(main_mod.app)

    spec_resp = client.get("/specialists")
    assert spec_resp.status_code == 200
    cats = spec_resp.json()["categories"]
    assert len(cats) == 8
    mapping = {c["category_id"]: c["specialist"] for c in cats}
    assert mapping["kidney"] == "Nephrologist"
    assert mapping["cardiovascular"] == "Cardiologist"
    assert mapping["respiratory"] == "Pulmonologist"

    all_docs = client.get("/doctors").json()
    assert all_docs["is_demo"] is True
    assert len(all_docs["doctors"]) == 8
    assert all(d["is_demo"] is True for d in all_docs["doctors"])

    filtered = client.get("/doctors", params={"category": "kidney"}).json()["doctors"]
    assert len(filtered) == 1
    assert filtered[0]["specialty"] == "Nephrologist"

    detail = client.get("/doctors/demo-neph-01")
    assert detail.status_code == 200
    assert detail.json()["is_demo"] is True
    assert client.get("/doctors/does-not-exist").status_code == 404


def test_role_enforcement_and_appointment_isolation():
    users = _setup_users()
    client = TestClient(main_mod.app)

    # New profile defaults to 'patient' — cannot self-promote
    assert store.get_profile("pat-1")["role"] == "patient"

    # Unauthenticated calls rejected
    assert client.get("/appointments").status_code == 401
    assert client.post("/appointments", json={"doctor_id": "demo-neph-01", "topic_category": "kidney", "preferred_date": "2027-02-01"}).status_code == 401

    # Patient 1 sends request to Nephrologist
    with patch.object(main_mod, "authenticate_bearer_token", return_value=users["patient_1"]):
        create_resp = client.post(
            "/appointments",
            headers={"Authorization": "Bearer fake-p1"},
            json={
                "doctor_id": "demo-neph-01",
                "topic_category": "kidney",
                "preferred_date": "2027-02-15",
                "note": "Follow up on screening questions",
            },
        )
    assert create_resp.status_code == 201
    req = create_resp.json()
    assert req["status"] == "pending"
    req_id = req["id"]

    # Patient 1 cannot self-accept or self-promote to admin
    with patch.object(main_mod, "authenticate_bearer_token", return_value=users["patient_1"]):
        assert client.patch(f"/appointments/{req_id}", headers={"Authorization": "Bearer p1"}, json={"status": "accepted"}).status_code == 403
        assert client.patch("/admin/users/pat-1/role", headers={"Authorization": "Bearer p1"}, json={"role": "admin"}).status_code == 403

    # Patient 2 cannot see Patient 1's request
    with patch.object(main_mod, "authenticate_bearer_token", return_value=users["patient_2"]):
        p2_list = client.get("/appointments", headers={"Authorization": "Bearer p2"}).json()["appointments"]
        assert p2_list == []

    # Unassigned Doctor (Cardiologist) cannot see or update Nephrologist's request
    with patch.object(main_mod, "authenticate_bearer_token", return_value=users["doctor_cardio"]):
        c_list = client.get("/appointments", headers={"Authorization": "Bearer d2"}).json()["appointments"]
        assert c_list == []
        assert client.patch(f"/appointments/{req_id}", headers={"Authorization": "Bearer d2"}, json={"status": "accepted"}).status_code == 403

    # Assigned Doctor (Nephrologist) sees and accepts the request
    with patch.object(main_mod, "authenticate_bearer_token", return_value=users["doctor_neph"]):
        n_list = client.get("/appointments", headers={"Authorization": "Bearer d1"}).json()["appointments"]
        assert len(n_list) == 1
        accept_resp = client.patch(f"/appointments/{req_id}", headers={"Authorization": "Bearer d1"}, json={"status": "accepted"})
        assert accept_resp.status_code == 200
        assert accept_resp.json()["status"] == "accepted"

    # Admin sees all requests and can change roles server-side
    with patch.object(main_mod, "authenticate_bearer_token", return_value=users["admin"]):
        adm_list = client.get("/appointments", headers={"Authorization": "Bearer adm"}).json()["appointments"]
        assert len(adm_list) == 1
        assert adm_list[0]["status"] == "accepted"
        role_resp = client.patch("/admin/users/pat-2/role", headers={"Authorization": "Bearer adm"}, json={"role": "doctor"})
        assert role_resp.status_code == 200
        assert role_resp.json()["role"] == "doctor"
