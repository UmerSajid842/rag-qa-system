import json
import subprocess
import time
from pathlib import Path

import requests

root = Path(__file__).parent
log_path = root / "api_test_server.log"
process = subprocess.Popen(
    [str(root / ".venv/bin/uvicorn"), "api:app", "--host", "127.0.0.1", "--port", "8002"],
    cwd=root,
    stdout=log_path.open("w", encoding="utf-8"),
    stderr=subprocess.STDOUT,
)
try:
    time.sleep(3)
    health = requests.get("http://127.0.0.1:8002/health", timeout=10)
    print("HEALTH", health.status_code, health.json())
    with (root / "sample_rag_document.pdf").open("rb") as handle:
        upload = requests.post(
            "http://127.0.0.1:8002/upload",
            files={"file": ("sample_rag_document.pdf", handle, "application/pdf")},
            timeout=30,
        )
    print("UPLOAD", upload.status_code, upload.json())
    query = requests.post(
        "http://127.0.0.1:8002/query",
        json={"question": "When did the Aurora project begin?", "top_k": 3},
        timeout=30,
    )
    print("QUERY", query.status_code, json.dumps(query.json(), indent=2))
finally:
    process.terminate()
    process.wait(timeout=10)
