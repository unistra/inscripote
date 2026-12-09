"""Smoke test RAG : stub OpenAI-compatible (chat + embeddings) + Cohere (rerank)
en local, vrais docs (txt + pdf), vrai rag.py du repo.

Usage: python tests/smoke_rag.py
"""

import json
import os
import sys
import asyncio
import hashlib
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

WORK = tempfile.mkdtemp(prefix="smoke_rag_")
os.makedirs(f"{WORK}/docs")
os.makedirs(f"{WORK}/lancedb")

with open(f"{WORK}/docs/inscription.txt", "w") as f:
    f.write(
        "L'inscription a l'Universite de Strasbourg se fait via le portail "
        "etudiant entre janvier et mars. Il faut etre admis en premier lieu.\n"
    )


# PDF minimal fait main (1 page, texte extractible)
def make_pdf(path, text):
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length "
        + str(len(content)).encode()
        + b" >>\nstream\n"
        + content.encode()
        + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode() + b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    with open(path, "wb") as f:
        f.write(out)


make_pdf(
    f"{WORK}/docs/admissions.pdf", "Admissions: dossier sur dossier.etudiant.unistra.fr"
)

CALLS = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        CALLS.append((self.path, body))
        if self.path.endswith("/chat/completions"):
            data = {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": body.get("model", "x"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Reponse smoke: l'inscription se fait sur le portail.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            }
        elif self.path.endswith("/embeddings"):
            texts = body.get("input", [])
            if isinstance(texts, str):
                texts = [texts]
            data = {
                "object": "list",
                "model": body.get("model", "bge-m3"),
                "data": [
                    {
                        "object": "embedding",
                        "index": i,
                        "embedding": [
                            (
                                (hashlib.sha256(t.encode()).digest()[(i + j) % 32] + j)
                                % 255
                            )
                            / 255
                            for j in range(1024)
                        ],
                    }
                    for i, t in enumerate(texts)
                ],
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
            }
        elif self.path.endswith("/rerank"):
            n = min(len(body.get("documents", [])), body.get("top_n", 5))
            data = {
                "id": "rerank-1",
                "results": [
                    {"index": i, "relevance_score": round(0.9 - i * 0.1, 2)}
                    for i in range(n)
                ],
            }
        else:
            data = {}
        payload = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


server = HTTPServer(("127.0.0.1", 0), Handler)
port = server.server_address[1]
threading.Thread(target=server.serve_forever, daemon=True).start()

os.environ.update(
    {
        "API_KEY": "test-key",
        "API_URL": f"http://127.0.0.1:{port}/v1/chat/completions",
        "API_BASE": f"http://127.0.0.1:{port}",
        "MODEL": "qwen3",
        "MODEL_2": "qwen3-2",
        "LANCEDB_PATH": f"{WORK}/lancedb",
        "CONFIG_DB_PATH": f"{WORK}/config.sqlite3",
        "RAG_DOCS_DIR": f"{WORK}/docs",
        "RAG_DOCS_DIR_2": "",
        "RAG_EMBEDDING_MODEL": "bge-m3",
        "RAG_RERANKER_MODEL": "bge-reranker",
        "RAG_SYSTEM_PROMPT": "Tu es Inscripote, l'assistant des inscriptions.",
        "RAG_SYSTEM_PROMPT_2": "",
    }
)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db import config_store  # noqa: E402

config_store.initialize_database()
config_store.save_profile_reranker(1, (True, None, None, None))

from core.rag import search as rag  # noqa: E402
from core.rag import index as rag_index  # noqa: E402

rag_index.bootstrap_if_needed("1", os.environ["RAG_DOCS_DIR"])
rag.get_agent("1")
augmented, _, _ = asyncio.run(
    rag.inject_context_with_docs(
        [{"role": "user", "content": "Comment m'inscrire ?"}], "1"
    )
)
print("MESSAGES:", [(m["role"], m["content"][:60]) for m in augmented])

paths = [p for p, _ in CALLS]
embeddings = [body for path, body in CALLS if path.endswith("/embeddings")]
assert embeddings[0]["input"] == "Validation"
assert all("dimensions" not in body for body in embeddings)
assert rag_index.table_embedding_settings("rag_profile_1").dimensions == 1024
assert any(p.endswith("/rerank") for p in paths), "reranker never called"
assert not any(p.endswith("/chat/completions") for p in paths), (
    "chat called by inject_context_with_docs: no generation expected"
)

# system prompt du profil injecte comme message system
sys_msgs = [m for m in augmented if m.get("role") == "system"]
assert any("Inscripote" in (m.get("content") or "") for m in sys_msgs), (
    f"system prompt absent: {sys_msgs}"
)
# recherche forcee: le contexte <references> doit etre injecte dans le dernier message user
user_msgs = [m for m in augmented if m.get("role") == "user"]
assert user_msgs, f"no user message: {augmented}"
last_user = user_msgs[-1].get("content") or ""
assert "<references>" in last_user and "portail" in last_user, (
    f"recherche non injectee dans le message user: {last_user[:300]}"
)

import lancedb  # noqa: E402

conn = lancedb.connect(rag_index.LANCEDB_PATH)
table = conn.open_table("rag_profile_1")
n_rows = table.count_rows()
print("TABLE ROWS:", n_rows)
assert n_rows > 0, "no rows indexed"

# table deja peuplee -> pas de re-indexation
n_emb_before = sum(1 for p, _ in CALLS if p.endswith("/embeddings"))
rag._profiles.clear()
rag.get_agent("1")
n_emb_after = sum(1 for p, _ in CALLS if p.endswith("/embeddings"))
assert n_emb_after == n_emb_before, (
    f"re-indexed an already full table ({n_emb_before} -> {n_emb_after})"
)

print("SMOKE OK")
