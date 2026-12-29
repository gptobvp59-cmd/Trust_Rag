import tempfile
import unittest
from pathlib import Path


class TestFastAPIContract(unittest.TestCase):
    def test_fastapi_endpoints_when_installed(self):
        try:
            from fastapi.testclient import TestClient
            from backend.app.main import app
        except ImportError:
            self.skipTest("fastapi/sqlalchemy not installed in minimal container runtime")
            return

        client = TestClient(app)

        # 1. Health & telemetry
        health = client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        body = health.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["backend"], "fastapi")
        self.assertIn("embeddingMode", body)
        self.assertIn("verificationMode", body)

        # 2. Validate official dataset endpoint
        val = client.post(
            "/api/evaluation/datasets/validate",
            json={
                "datasetType": "hotpotqa",
                "datasetName": "test_hp",
                "payload": [
                    {
                        "_id": "hp1",
                        "question": "What does TrustRAG do?",
                        "answer": "Verifies claims.",
                        "supporting_facts": [["TrustRAG Overview", 0]],
                    }
                ],
            },
        )
        self.assertEqual(val.status_code, 200)
        self.assertTrue(val.json()["valid"])

        # 3. Upload a unique test file cleanly and verify search + cleanup
        unique_name = "api_contract_test.txt"
        content = b"TrustRAG API contract verification sample document for integration testing."
        up = client.post(
            "/api/documents/upload",
            files={"file": (unique_name, content, "text/plain")},
            data={"chunkSize": "300", "chunkOverlap": "50"},
        )
        self.assertIn(up.status_code, (201, 409))
        created_id = up.json().get("document", {}).get("id") or up.json().get("duplicateId")

        search = client.post("/api/retrieval/search", json={"query": "API contract verification"})
        self.assertEqual(search.status_code, 200)
        self.assertIn("embeddingMode", search.json())
        self.assertIn("retrievalLatencyMs", search.json())

        if created_id and up.status_code == 201:
            client.delete(f"/api/documents/{created_id}")


if __name__ == "__main__":
    unittest.main()
