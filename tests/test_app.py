"""Unit tests for app/search.py and app/server.py helpers. Stdlib only.

    python3 -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app")
sys.path.insert(0, APP)
# server.py derives ENGINE_DIR from MODELS_DIR at import time; point it at a
# scratch dir so importing it touches nothing real.
os.environ.setdefault("MODELS_DIR", tempfile.mkdtemp(prefix="models-"))

import search  # noqa: E402
import server  # noqa: E402


class TestSearchScoring(unittest.TestCase):
    def test_engine_rank_dominates(self):
        r0 = {"title": "t", "snippet": "s", "url": "https://a.example/0", "engine_rank": 0}
        r5 = {"title": "t", "snippet": "s", "url": "https://a.example/5", "engine_rank": 5}
        self.assertGreater(search._score(r0, set(), set(), 0),
                           search._score(r5, set(), set(), 0))

    def test_score_ignores_hints_param_by_design(self):
        rec = {"title": "llama.cpp releases", "snippet": "", "url": "https://github.com/x",
               "engine_rank": 1}
        terms = search._terms("llama.cpp releases")
        self.assertEqual(search._score(rec, terms, set(), 0),
                         search._score(rec, terms, {"github.com"}, 0))

    def test_hints_match_query_topics(self):
        hints = search._hints("llama.cpp github hexagon npu docs")
        self.assertIn("github.com", hints)
        self.assertIn("qualcomm.com", hints)
        self.assertEqual(search._hints("how to boil rice"), set())

    def test_final_rank_assigns_global_rank_and_sorts(self):
        results = [
            {"title": "b", "snippet": "", "url": "https://b/2", "engine_rank": 2},
            {"title": "a", "snippet": "", "url": "https://a/1", "engine_rank": 1},
        ]
        ranked = search._final_rank([dict(r) for r in results], {"a"})
        self.assertEqual(ranked[0]["url"], "https://a/1")
        self.assertEqual(ranked[0]["global_rank"], 0)
        self.assertGreaterEqual(ranked[0]["score"], ranked[1]["score"])


class _FakeHeaders:
    def get_content_charset(self):
        return "utf-8"

    def get(self, k, d=None):
        return d


class _FakeResp:
    def __init__(self, body):
        self._body = body
        self.headers = _FakeHeaders()

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class TestUrllibTransport(unittest.TestCase):
    def test_get_returns_text_and_uses_read_timeout(self):
        seen = {}

        def fake_open(req, timeout=None):
            seen["timeout"] = timeout
            seen["url"] = req.full_url
            return _FakeResp("héllo".encode("utf-8"))

        with mock.patch.object(search._OPENER, "open", side_effect=fake_open):
            self.assertEqual(search._get("https://example.com/x", timeout=(3, 8)), "héllo")
        self.assertEqual(seen["timeout"], 8)

    def test_http_error_becomes_runtime_error(self):
        import urllib.error
        with mock.patch.object(search._OPENER, "open",
                               side_effect=urllib.error.HTTPError(
                                   "https://x", 500, "boom", None, None)):
            with self.assertRaises(RuntimeError):
                search._http("GET", "https://example.com", timeout=(3, 8))


class TestServerGuards(unittest.TestCase):
    def test_no_shell_true_anywhere(self):
        with open(os.path.join(APP, "server.py")) as f:
            src = f.read()
        self.assertNotIn("shell=True", src)

    def test_select_model_rejects_outside_paths(self):
        with tempfile.TemporaryDirectory() as td:
            server.MODELS_DIR = os.path.join(td, "models")
            server.DROP_MODELS_DIR = os.path.join(td, "drop")
            os.makedirs(server.MODELS_DIR)
            os.makedirs(server.DROP_MODELS_DIR)
            outside = os.path.join(td, "outside.gguf")
            with open(outside, "wb") as f:
                f.write(b"GGUF")
            res = server._select_model(outside)
            self.assertFalse(res["ok"])
            self.assertIn("outside", res["error"])

    def test_select_model_missing_inside_models_dir(self):
        with tempfile.TemporaryDirectory() as td:
            server.MODELS_DIR = os.path.join(td, "models")
            server.DROP_MODELS_DIR = os.path.join(td, "drop")
            os.makedirs(server.MODELS_DIR)
            res = server._select_model("nope")
            self.assertFalse(res["ok"])
            self.assertEqual(res["error"], "model not found")


if __name__ == "__main__":
    unittest.main()
