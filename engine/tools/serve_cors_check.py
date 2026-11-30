#!/usr/bin/env python3
"""HTTP regression check for browser CORS, including authenticated preflight,
custom SDK headers, error replies, and both SSE header paths. Uses a tiny CPU
fixture; no real weights or GPU are needed.
  python3 engine/tools/serve_cors_check.py
"""
import argparse
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import time

ENGINE = Path(__file__).resolve().parents[1]


def check(exe, model, fast):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {**os.environ, "IE_PACE_FIRST_FAST": str(fast), "IE_STREAM_PACE": "1"}
    log_path = exe.parent / f"cors-pace-{fast}.log"
    with log_path.open("wb") as log:
        proc = subprocess.Popen([str(exe), str(model), "--backend", "cpu", "--ctx", "1024",
                                 "--port", str(port), "--draft", "0", "--api-key", "cors-test-key"],
                                cwd=ENGINE, env=env, stdout=log, stderr=subprocess.STDOUT)

        def request(method, path, body=None, *, auth=True, origin="https://frontend.example", headers=None):
            fields = {"Origin": origin, **(headers or {})}
            if auth:
                fields["Authorization"] = "Bearer cors-test-key"
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                conn.request(method, path, body=body, headers=fields)
                response = conn.getresponse()
                return response.status, dict(response.getheaders()), response.read()
            finally:
                conn.close()

        def cors(response, status):
            code, headers, _ = response
            assert code == status, response
            assert headers.get("Access-Control-Allow-Origin") == "*", response

        try:
            deadline = time.monotonic() + 20
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(log_path.read_text())
                try:
                    cors(request("GET", "/health", auth=False), 200)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError("server did not start")
                    time.sleep(0.1)
            for origin in ("http://localhost:3000", "https://unrelated.example", "null"):
                names = "authorization, content-type, x-stainless-lang, x-custom-header"
                response = request("OPTIONS", "/v1/chat/completions", auth=False, origin=origin,
                                   headers={"Access-Control-Request-Method": "POST",
                                            "Access-Control-Request-Headers": names})
                cors(response, 204)
                _, headers, body = response
                assert set(headers["Access-Control-Allow-Methods"].replace(" ", "").split(",")) >= {"GET", "POST", "OPTIONS"}
                assert headers["Access-Control-Allow-Headers"] == names, response
                assert body == b"", response
            cors(request("OPTIONS", "/v1/models", auth=False), 204)
            response = request("GET", "/v1/models")
            cors(response, 200)
            card = json.loads(response[2])["data"][0]
            # the llama-swap-shaped card; no --mmproj here, so text only
            assert card["architecture"] == {"input_modalities": ["text"], "modality": "text->text", "output_modalities": ["text"]}, card
            assert card["capabilities"] == {"function_calling": True, "vision": False}, card
            assert card["context_length"] == card["context_window"] == card["meta"]["n_ctx"] == 1024, card
            cors(request("GET", "/v1/models", auth=False), 401)
            cors(request("GET", "/missing"), 404)
            cors(request("POST", "/v1/chat/completions", b"{}", headers={"Content-Type": "application/json"}), 400)
            cors(request("OPTIONS", "/v1/models", auth=False,
                         headers={"Access-Control-Request-Headers": "bad;header"}), 400)
            cors(request("OPTIONS", "/v1/models", auth=False,
                         headers={"Access-Control-Request-Headers": "x" * 4096}), 413)
            for stream in (False, True):
                body = json.dumps({"messages": [{"role": "user", "content": "Hi"}], "stream": stream,
                                   "max_tokens": 1, "temperature": 0,
                                   "chat_template_kwargs": {"enable_thinking": False}}).encode()
                response = request("POST", "/v1/chat/completions", body, headers={"Content-Type": "application/json"})
                cors(response, 200)
                if stream:
                    assert response[1]["Content-Type"] == "text/event-stream", response
                    assert b"data: [DONE]" in response[2], response
                else:
                    assert "choices" in json.loads(response[2]), response
            print(f"CORS: arbitrary origins, preflight/custom headers, auth/errors, JSON/SSE pass (pace_first_fast={fast})", flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=ENGINE / "build-gfx1100" / "ie-serve")
    args = parser.parse_args()
    exe = args.exe.resolve()
    model = exe.parent / "tiny-cors.gguf"
    subprocess.run(["python3", str(ENGINE / "tools/make_tiny_inkling_gguf.py"), str(model)],
                   env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, check=True)
    for fast in (0, 1):
        check(exe, model, fast)


if __name__ == "__main__":
    main()
