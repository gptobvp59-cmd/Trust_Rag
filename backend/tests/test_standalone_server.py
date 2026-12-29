import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from backend.app.standalone_server import create_server


class TestStandalonePythonBridge(unittest.TestCase):
    def test_end_to_end_http_routes_and_auth_enforcement(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "bridge_test.db"
            srv = create_server(host="127.0.0.1", port=0, db_path=db_path)
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"

            def req(method: str, path: str, body=None, headers=None):
                data = json.dumps(body).encode("utf-8") if body is not None else None
                hdrs = {"Content-Type": "application/json", **(headers or {})}
                r = urllib.request.Request(f"{base}{path}", data=data, headers=hdrs, method=method)
                with urllib.request.urlopen(r, timeout=15) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))

            try:
                status, health = req("GET", "/api/health")
                self.assertEqual(status, 200)
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["backend"], "fastapi")

                status, ing = req("POST", "/api/documents/ingest-samples", {})
                self.assertEqual(status, 200)
                self.assertGreater(ing["insertedDocs"], 0)

                status, dash = req("GET", "/api/dashboard")
                self.assertEqual(status, 200)
                self.assertGreater(dash["stats"]["totalDocuments"], 0)

                status, srch = req("POST", "/api/retrieval/search", {"query": "hybrid retrieval BM25"})
                self.assertEqual(status, 200)
                self.assertGreater(len(srch["hybridResults"]), 0)

                status, qres = req("POST", "/api/query", {"query": "How does TrustRAG verify claims?"})
                self.assertEqual(status, 200)
                self.assertIn("verificationReport", qres)

                status, pkg = req("GET", "/api/evaluation/paper-package?format=json")
                self.assertEqual(status, 200)
                self.assertEqual(len(pkg["sections"]), 19)

                # Verify optional API_AUTH_TOKEN enforcement works identically to FastAPI middleware
                old_req_auth = os.environ.get("REQUIRE_API_AUTH")
                old_tok = os.environ.get("API_AUTH_TOKEN")
                try:
                    os.environ["REQUIRE_API_AUTH"] = "true"
                    os.environ["API_AUTH_TOKEN"] = "test-secret-token"
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        req("GET", "/api/dashboard")
                    self.assertEqual(ctx.exception.code, 401)
                    s2, _ = req("GET", "/api/dashboard", headers={"Authorization": "Bearer test-secret-token"})
                    self.assertEqual(s2, 200)
                finally:
                    if old_req_auth is None:
                        os.environ.pop("REQUIRE_API_AUTH", None)
                    else:
                        os.environ["REQUIRE_API_AUTH"] = old_req_auth
                    if old_tok is None:
                        os.environ.pop("API_AUTH_TOKEN", None)
                    else:
                        os.environ["API_AUTH_TOKEN"] = old_tok
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
