"""Wait for dependencies and model availability, then replace this process with Streamlit."""

import json
import os
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

# This entry point is also runnable directly from Docker's /app directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.library import database


def read_json(url):
    with urlopen(url, timeout=10) as response:
        return json.load(response)


def main():
    ollama = os.environ.get("OLLAMA_BASE_URL", "http://ollama:11434").rstrip("/")
    embeddings = os.environ.get("EMBEDDING_URL", "http://embeddings:80/embed")
    health = embeddings.rsplit("/", 1)[0] + "/health"
    deadline = time.monotonic() + 900
    last_error = None
    while True:
        try:
            with database() as connection:
                connection.exec_driver_sql("SELECT 1")
            with urlopen(health, timeout=10) as response:
                if response.status != 200:
                    raise RuntimeError("Embeddings not ready")
            available = {m["name"] for m in read_json(ollama + "/api/tags")["models"]}
            break
        except Exception as error:
            # Avoid printing database connection details or credentials.
            message = type(error).__name__
            if message != last_error:
                print(f"Waiting for PostgreSQL, embeddings and Ollama ({message})...", flush=True)
                last_error = message
            if time.monotonic() > deadline:
                raise RuntimeError("Services unavailable after 15 minutes. Check Docker Desktop logs.") from error
            time.sleep(3)

    for model in ["qwen3:4b-instruct-2507-q4_K_M", "qwen3-vl:2b-instruct-q4_K_M"]:
        if model in available:
            print(f"Model ready: {model}", flush=True)
            continue
        print(f"First download: {model}. This can take several minutes.", flush=True)
        request = Request(
            ollama + "/api/pull",
            data=json.dumps({"model": model, "stream": False}).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urlopen(request, timeout=3600) as response:
            result = json.load(response)
        if result.get("status") != "success":
            raise RuntimeError(f"Could not prepare {model}: {result.get('error', 'download incomplete')}")

    print("Services and models ready. Starting MaintiDoc.", flush=True)
    os.execv(sys.executable, [
        sys.executable, "-m", "streamlit", "run", "app.py",
        "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true",
    ])


if __name__ == "__main__":
    main()
