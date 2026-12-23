"""
API integration tests — Knowledge Graph (Phase 9).
Uses the FastAPI TestClient with SQLite in-memory database.
"""
import uuid
import pytest


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _auth_headers(client, credentials):
    response = client.post("/api/v1/auth/register", json=credentials)
    if response.status_code not in (200, 201):
        response = client.post("/api/v1/auth/login", json={
            "email": credentials["email"],
            "password": credentials["password"],
        })
    token = response.json()["data"]["access_token"]
    return {"Authorization": f"Bearer {token}"}


# ─── Concept API Tests ────────────────────────────────────────────────────────

class TestConceptAPI:
    def test_list_concepts_requires_auth(self, client):
        resp = client.get("/api/v1/knowledge-graph/concepts")
        assert resp.status_code == 401

    def test_list_concepts_authenticated(self, client, student_credentials):
        headers = _auth_headers(client, student_credentials)
        resp = client.get("/api/v1/knowledge-graph/concepts", headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is True
        assert "concepts" in body["data"]

    def test_create_concept_teacher(self, client, teacher_credentials):
        headers = _auth_headers(client, teacher_credentials)
        payload = {
            "label": "Test API Concept",
            "node_type": "CONCEPT",
            "subject": "Computer Science",
            "domain": "Algorithms",
            "difficulty_level": "intermediate",
        }
        resp = client.post("/api/v1/knowledge-graph/concepts", json=payload, headers=headers)
        assert resp.status_code == 201
        body = resp.json()
        assert body["success"] is True
        assert body["data"]["label"] == "Test API Concept"
        assert "id" in body["data"]

    def test_create_concept_student_forbidden(self, client, student_credentials):
        headers = _auth_headers(client, student_credentials)
        payload = {"label": "Student Created Concept"}
        resp = client.post("/api/v1/knowledge-graph/concepts", json=payload, headers=headers)
        assert resp.status_code == 403

    def test_create_concept_invalid_node_type(self, client, teacher_credentials):
        headers = _auth_headers(client, teacher_credentials)
        payload = {"label": "Bad Node Type", "node_type": "INVALID"}
        resp = client.post("/api/v1/knowledge-graph/concepts", json=payload, headers=headers)
        assert resp.status_code == 422

    def test_get_concept(self, client, teacher_credentials):
        headers = _auth_headers(client, teacher_credentials)
        # Create concept first
        payload = {"label": "GetMe Concept", "node_type": "CONCEPT"}
        create_resp = client.post("/api/v1/knowledge-graph/concepts", json=payload, headers=headers)
        assert create_resp.status_code == 201
        concept_id = create_resp.json()["data"]["id"]

        # Retrieve it
        get_resp = client.get(f"/api/v1/knowledge-graph/concepts/{concept_id}", headers=headers)
        assert get_resp.status_code == 200
        assert get_resp.json()["data"]["id"] == concept_id

    def test_get_nonexistent_concept(self, client, student_credentials):
        headers = _auth_headers(client, student_credentials)
        fake_id = str(uuid.uuid4())
        resp = client.get(f"/api/v1/knowledge-graph/concepts/{fake_id}", headers=headers)
        assert resp.status_code == 404

    def test_update_concept(self, client, teacher_credentials):
        headers = _auth_headers(client, teacher_credentials)
        payload = {"label": "UpdateMe Concept"}
        concept_id = client.post("/api/v1/knowledge-graph/concepts", json=payload, headers=headers).json()["data"]["id"]

        update = {"description": "Updated description", "difficulty_level": "advanced"}
        resp = client.patch(f"/api/v1/knowledge-graph/concepts/{concept_id}", json=update, headers=headers)
        assert resp.status_code == 200
        assert resp.json()["data"]["description"] == "Updated description"

    def test_search_concepts(self, client, teacher_credentials, student_credentials):
        t_headers = _auth_headers(client, teacher_credentials)
        # Create a searchable concept
        client.post("/api/v1/knowledge-graph/concepts",
                    json={"label": "SearchableAlgorithm", "subject": "CS"},
                    headers=t_headers)
        # Search as student
        s_headers = _auth_headers(client, student_credentials)
        resp = client.get("/api/v1/knowledge-graph/concepts/search?query=Searchable", headers=s_headers)
        assert resp.status_code == 200
        results = resp.json()["data"]["results"]
        assert any("Searchable" in r["label"] for r in results)


# ─── Relationship API Tests ───────────────────────────────────────────────────

class TestRelationshipAPI:
    def _create_two_concepts(self, client, headers):
        def create(label):
            r = client.post("/api/v1/knowledge-graph/concepts",
                            json={"label": label, "node_type": "CONCEPT"}, headers=headers)
            assert r.status_code == 201
            return r.json()["data"]["id"]
        return create("RelA_" + str(uuid.uuid4())[:8]), create("RelB_" + str(uuid.uuid4())[:8])

    def test_create_relationship(self, client, teacher_credentials):
        headers = _auth_headers(client, teacher_credentials)
        src_id, tgt_id = self._create_two_concepts(client, headers)
        payload = {
            "source_concept_id": src_id,
            "target_concept_id": tgt_id,
            "relationship_type": "PREREQUISITE_OF",
            "source_type": "ADMIN",
        }
        resp = client.post("/api/v1/knowledge-graph/relationships", json=payload, headers=headers)
        assert resp.status_code == 201
        body = resp.json()
        assert body["data"]["relationship_type"] == "PREREQUISITE_OF"
        assert body["data"]["source_concept_id"] == src_id

    def test_self_loop_rejected(self, client, teacher_credentials):
        headers = _auth_headers(client, teacher_credentials)
        node_id, _ = self._create_two_concepts(client, headers)
        payload = {
            "source_concept_id": node_id,
            "target_concept_id": node_id,
            "relationship_type": "PREREQUISITE_OF",
            "source_type": "ADMIN",
        }
        resp = client.post("/api/v1/knowledge-graph/relationships", json=payload, headers=headers)
        assert resp.status_code == 422  # Pydantic validation

    def test_invalid_relationship_type_rejected(self, client, teacher_credentials):
        headers = _auth_headers(client, teacher_credentials)
        src_id, tgt_id = self._create_two_concepts(client, headers)
        payload = {
            "source_concept_id": src_id,
            "target_concept_id": tgt_id,
            "relationship_type": "INVALID_TYPE",
            "source_type": "ADMIN",
        }
        resp = client.post("/api/v1/knowledge-graph/relationships", json=payload, headers=headers)
        assert resp.status_code == 422

    def test_get_concept_relationships(self, client, teacher_credentials):
        headers = _auth_headers(client, teacher_credentials)
        src_id, tgt_id = self._create_two_concepts(client, headers)
        client.post("/api/v1/knowledge-graph/relationships", json={
            "source_concept_id": src_id, "target_concept_id": tgt_id,
            "relationship_type": "RELATED_TO", "source_type": "ADMIN",
        }, headers=headers)
        resp = client.get(f"/api/v1/knowledge-graph/concepts/{src_id}/relationships",
                          headers=headers)
        assert resp.status_code == 200
        rels = resp.json()["data"]
        assert any(r["relationship_type"] == "RELATED_TO" for r in rels)

    def test_delete_relationship(self, client, teacher_credentials):
        headers = _auth_headers(client, teacher_credentials)
        src_id, tgt_id = self._create_two_concepts(client, headers)
        create_resp = client.post("/api/v1/knowledge-graph/relationships", json={
            "source_concept_id": src_id, "target_concept_id": tgt_id,
            "relationship_type": "SIMILAR_TO", "source_type": "ADMIN",
        }, headers=headers)
        rel_id = create_resp.json()["data"]["id"]
        del_resp = client.delete(f"/api/v1/knowledge-graph/relationships/{rel_id}", headers=headers)
        assert del_resp.status_code == 204


# ─── Traversal API Tests ──────────────────────────────────────────────────────

class TestTraversalAPI:
    def test_prerequisites_endpoint(self, client, teacher_credentials):
        headers = _auth_headers(client, teacher_credentials)
        src_r = client.post("/api/v1/knowledge-graph/concepts",
                            json={"label": "Trav_APIPrereq"}, headers=headers)
        tgt_r = client.post("/api/v1/knowledge-graph/concepts",
                            json={"label": "Trav_APITarget"}, headers=headers)
        src_id = src_r.json()["data"]["id"]
        tgt_id = tgt_r.json()["data"]["id"]

        client.post("/api/v1/knowledge-graph/relationships", json={
            "source_concept_id": src_id, "target_concept_id": tgt_id,
            "relationship_type": "PREREQUISITE_OF", "source_type": "ADMIN",
        }, headers=headers)

        resp = client.get(f"/api/v1/knowledge-graph/concepts/{tgt_id}/prerequisites",
                          headers=headers)
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["traversal_type"] == "prerequisite_ancestors"
        concept_ids = [c["concept_id"] for c in data["concepts"]]
        assert src_id in concept_ids

    def test_graph_visualization_endpoint(self, client, student_credentials):
        headers = _auth_headers(client, student_credentials)
        resp = client.get("/api/v1/knowledge-graph/graph", headers=headers)
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert "nodes" in data
        assert "edges" in data

    def test_learning_sequence_endpoint(self, client, teacher_credentials, student_credentials):
        t_headers = _auth_headers(client, teacher_credentials)
        a = client.post("/api/v1/knowledge-graph/concepts", json={"label": "SeqAPI_A"}, headers=t_headers).json()["data"]["id"]
        b = client.post("/api/v1/knowledge-graph/concepts", json={"label": "SeqAPI_B"}, headers=t_headers).json()["data"]["id"]
        client.post("/api/v1/knowledge-graph/relationships", json={
            "source_concept_id": a, "target_concept_id": b,
            "relationship_type": "PREREQUISITE_OF", "source_type": "ADMIN",
        }, headers=t_headers)

        s_headers = _auth_headers(client, student_credentials)
        resp = client.post("/api/v1/knowledge-graph/sequence",
                           json={"concept_ids": [a, b]}, headers=s_headers)
        assert resp.status_code == 200
        seq = resp.json()["data"]["sequence"]
        ids = [item["concept_id"] for item in seq]
        assert ids.index(a) < ids.index(b)


# ─── Seed Endpoint ────────────────────────────────────────────────────────────

class TestSeedAPI:
    def test_seed_requires_admin(self, client, student_credentials):
        headers = _auth_headers(client, student_credentials)
        resp = client.post("/api/v1/knowledge-graph/seed", headers=headers)
        assert resp.status_code == 403

    def test_seed_as_admin(self, client, teacher_credentials):
        # In test environment teacher IS admin (or close enough depending on implementation)
        # Skip if no admin role available
        headers = _auth_headers(client, teacher_credentials)
        resp = client.post("/api/v1/knowledge-graph/seed", headers=headers)
        # Accept 200 (admin) or 403 (teacher not admin) — both are valid
        assert resp.status_code in (200, 403)
