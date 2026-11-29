"""Local-model (Ollama) mentor: tested against a tiny fake Ollama server, so no real install is needed."""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import mentor

received = {}


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/api/tags":
            self._send(200, json.dumps({"models": [{"name": "llama3.2:3b"}, {"name": "qwen2.5:7b"}]}))

    def do_POST(self):
        received["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        lines = [{"message": {"content": "Start with "}, "done": False},
                 {"message": {"content": "Python."}, "done": False},
                 {"message": {"content": ""}, "done": True}]
        self._send(200, "\n".join(json.dumps(l) for l in lines) + "\n")

    def _send(self, code, text):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(text.encode())


@pytest.fixture(scope="module")
def fake_url():
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_detects_installed_models_and_prefers_the_best(fake_url):
    installed = mentor.ollama_models(fake_url)
    assert installed == ["llama3.2:3b", "qwen2.5:7b"]
    assert mentor.pick_ollama_model(installed) == "qwen2.5:7b"           # preferred order
    assert mentor.pick_ollama_model(installed, "llama3.2") == "llama3.2:3b"  # OLLAMA_MODEL setting
    assert mentor.pick_ollama_model([]) is None


def test_not_running_returns_none():
    assert mentor.ollama_models("http://127.0.0.1:9", timeout=0.5) is None


def test_streams_answer_with_student_context(fake_url):
    history = [{"role": "user", "content": "What should I learn first?"}]
    text = "".join(mentor.stream_ollama(history, None, "qwen2.5:7b", fake_url))
    assert text == "Start with Python."
    body = received["body"]
    assert body["model"] == "qwen2.5:7b" and body["stream"] is True
    assert body["messages"][0]["role"] == "system" and "<student_context>" in body["messages"][0]["content"]
    assert body["messages"][-1]["content"] == "What should I learn first?"


REAL = "https://cs231n.github.io/"          # in the curated library
FAKE = "https://huggingface.co/transformers/tutorials"  # invented by a model


def test_clean_links_keeps_curated_and_strips_invented():
    text = f"See [CS231n]({REAL}) and [HF tutorial]({FAKE}). Also {FAKE} and {REAL} ok."
    out = mentor.clean_links(text)
    assert f"[CS231n]({REAL})" in out
    assert FAKE not in out and "**HF tutorial**" in out
    assert out.count(REAL) == 2


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 11, 1000])
def test_safe_stream_handles_links_split_across_chunks(size):
    text = (f"Start here: [CS231n]({REAL}) then [Fake]({FAKE}). Bare: {FAKE} and {REAL}\n"
            f"* HF docs: <{FAKE}>\n* Notes: <{REAL}> and \"{FAKE}\" end")
    chunks = [text[i:i + size] for i in range(0, len(text), size)]
    out = "".join(mentor.safe_stream(iter(chunks)))
    assert out == mentor.clean_links(text)
    assert FAKE not in out and f"[CS231n]({REAL})" in out


def test_falls_back_to_offline_when_model_fails():
    history = [{"role": "user", "content": "What should I learn first?"}]
    text = "".join(mentor.stream_ollama(history, None, "qwen2.5:7b", "http://127.0.0.1:9"))
    assert "offline answer" in text and "Career finder" in text
