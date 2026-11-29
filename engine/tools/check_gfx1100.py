#!/usr/bin/env python3
"""Validate gfx1100 inference and optionally smoke-test a local real GGUF.
Runs CPU/GPU comparisons on tiny fixtures, then an isolated temporary server.
Writes its measurements under build-gfx1100; never modifies model weights.
Usage: python3 engine/tools/check_gfx1100.py [--model /path/MODEL.gguf]
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.request

import numpy as np

ENGINE = Path(__file__).resolve().parents[1]
BUILD = ENGINE / "build-gfx1100"
ROCM = os.environ.get("ROCM_PATH") or ("/opt/rocm/core" if os.access("/opt/rocm/core/bin/amdclang", os.X_OK) else "/opt/rocm")
ENV = {**os.environ, "LD_LIBRARY_PATH": ROCM + "/lib",
       "IE_Q5K_NATIVE": "1", "IE_SALUKI_KERNELS": "0", "IE_INKLING_KERNELS": "0", "IE_MK": "0",
       "IE_GEMM_MIN": "2",
       "PYTHONDONTWRITEBYTECODE": "1"}


def run(args, tag, timeout=120, **env):
    result = subprocess.run([str(a) for a in args], cwd=ENGINE, env={**ENV, **env},
                            capture_output=True, timeout=timeout)
    (BUILD / (tag + ".stdout")).write_bytes(result.stdout)
    (BUILD / (tag + ".stderr")).write_bytes(result.stderr)
    if result.returncode:
        raise RuntimeError(f"{tag}: exit {result.returncode}: {result.stderr.decode(errors='replace')[-2000:]}")
    return result.stdout.decode(errors="replace")


def check_kernel_abi(model):
    # Select each fixture the same way a stale Q8 sibling is selected at startup.
    cases = [(BUILD / "wmma_gfx1100.hsaco", "has no kernel ABI version"),
             (BUILD / "kernel_abi_v0.hsaco", "has kernel ABI 0, host expects ")]
    with tempfile.TemporaryDirectory() as tmp:
        for fixture, diagnostic in cases:
            module = Path(tmp) / (fixture.stem + ".hsaco")
            sibling = module.with_name(fixture.stem + "_q8.hsaco")
            sibling.symlink_to(fixture)
            result = subprocess.run(
                [BUILD / "ie-run", model, "--backend", "gpu", "--hsaco", module,
                 "--tokens", "5", "--n", "1", "--ctx", "64", "--draft", "0"],
                cwd=ENGINE, env={**ENV, "IE_KV_Q8": "1", "IE_KV_Q4": "0", "IE_KV_Q5": "0"},
                capture_output=True, text=True, timeout=30)
            if result.returncode != 1 or f"{sibling} {diagnostic}" not in result.stderr:
                raise AssertionError(f"expected an ABI error for {sibling}, got {result.returncode}: {result.stderr}")


def tiny_checks():
    wmma_checks()
    print(run([BUILD / "spec_rej_test"], "spec-rej"), end="", flush=True)
    run(["python3", "tools/make_tiny_gguf.py", BUILD], "fixtures")
    check_kernel_abi(BUILD / "tiny-qwen2.gguf")
    run(["python3", "tools/make_tiny_qwen35_gguf.py", BUILD / "tiny-qwen35.gguf"], "hybrid-fixture")
    run(["python3", "tools/make_tiny_qwen35_gguf.py", BUILD / "tiny-qwen35-wide.gguf", "--wide"], "wide-fixture")
    results = []
    for name in ("qwen2", "llama-k", "qwen35", "qwen35-wide"):
        model = BUILD / f"tiny-{name}.gguf"
        logs = []
        for backend in ("cpu", "gpu"):
            dump = BUILD / f"{name}-{backend}.logits"
            # CPU stores FP32 KV; compare against the FP32 reference module.
            run([BUILD / "ie-run", model, "--backend", backend, "--hsaco", BUILD / "ie_kernels_f32.hsaco",
                 "--tokens", "5,200,17,42,299,256", "--n", "24", "--ctx", "256", "--draft", "0",
                 "--dump-logits", dump], f"{name}-{backend}")
            logs.append(np.loadtxt(dump))
        if logs[0].shape != logs[1].shape or not all(np.isfinite(x).all() for x in logs):
            raise AssertionError(f"{name}: invalid logits")
        if not np.array_equal(logs[0][:, :2], logs[1][:, :2]):
            raise AssertionError(f"{name}: CPU/GPU greedy tokens differ")
        a, b = logs[0][:, 2:], logs[1][:, 2:]
        relative = np.max(np.abs(a - b), axis=1) / np.maximum(np.max(np.abs(a), axis=1), 1e-12)
        cosine = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        row = {"model": name, "max_relative_logit_error": float(relative.max()),
               "median_relative_logit_error": float(np.median(relative)), "min_cosine": float(cosine.min()),
               "greedy_tokens_match": True}
        # At width 5120 the CPU's sequential RMS sum and GPU's tree sum can
        # move Q8 rounding-boundary values into adjacent bins. Check the
        # full-vector agreement and greedy decisions as well as max error.
        max_tol, median_tol = (0.02, 0.01) if name.endswith("-wide") else (0.005, 0.001)
        if relative.max() > max_tol or np.median(relative) > median_tol or cosine.min() < 0.9999:
            raise AssertionError(f"{name}: excessive logit error {row}")
        # Exercise real GEMM/FlashAttention and, on qwen35, chunked recurrent
        # state across a 129-token prompt. Compare greedy continuations to T=1.
        # These comparisons are of the int8 prompt path (IE_GEMM_A2=0), whose chunks are meant to be bitwise
        # equal to one-token runs; the fp16 A2 GEMMs (the default) are checked against it below with a tolerance.
        prompt = ",".join(str((i * 17 + 5) % 299) for i in range(129))
        outputs = []
        for chunk in (1, 8, 32, 128):
            text = run([BUILD / "ie-run", model, "--backend", "gpu", "--hsaco", BUILD / "ie_kernels.hsaco",
                        "--tokens", prompt, "--n", "8", "--ctx", "256", "--draft", "0",
                        "--chunk", str(chunk)], f"{name}-chunk-{chunk}", IE_GEMM_A2="0")
            outputs.append(next(line for line in text.splitlines() if line.startswith("ids:")))
        # The launcher's threshold: 2..16 tokens on the token-reuse kernels
        # (Q5_K: tr4 / tr8 / tr16). They are meant to be bitwise equal to
        # one-token GEMVs, so compare with IE_Q5K_TR=0 too.
        for chunk in (4, 8, 16, 128):
            for tr in ("1", "0"):
                text = run([BUILD / "ie-run", model, "--backend", "gpu", "--hsaco", BUILD / "ie_kernels.hsaco",
                            "--tokens", prompt, "--n", "8", "--ctx", "256", "--draft", "0",
                            "--chunk", str(chunk)], f"{name}-chunk-{chunk}-min17-tr{tr}",
                           IE_GEMM_MIN="17", IE_Q5K_TR=tr, IE_GEMM_A2="0")
                outputs.append(next(line for line in text.splitlines() if line.startswith("ids:")))
        row["prefill_chunks_match"] = len(set(outputs)) == 1
        if not row["prefill_chunks_match"]:
            raise AssertionError(f"{name}: chunked prefill tokens differ; see {BUILD}")
        # A2 (fp16 prompt GEMMs, the default) against the int8 path over the 129-token prompt in chunks of 128
        # (--ppl: chunked prefill; --dump-logits runs one token at a time). Not bitwise: KLD within a tolerance.
        ref = BUILD / f"{name}-a2-ref.kld"
        run([BUILD / "ie-run", model, "--backend", "gpu", "--hsaco", BUILD / "ie_kernels.hsaco", "--tokens", prompt,
             "--ctx", "256", "--draft", "0", "--chunk", "128", "--ppl", "--kld-save", ref], f"{name}-a2-0",
            IE_GEMM_MIN="17", IE_GEMM_A2="0")
        text = run([BUILD / "ie-run", model, "--backend", "gpu", "--hsaco", BUILD / "ie_kernels.hsaco", "--tokens", prompt,
                    "--ctx", "256", "--draft", "0", "--chunk", "128", "--ppl", "--kld", ref], f"{name}-a2-1",
                   IE_GEMM_MIN="17", IE_GEMM_A2="1")
        kl = next(line for line in text.splitlines() if line.startswith("kld:"))
        row["a2_kld_mean"] = float(kl.split("mean ")[1].split(",")[0])
        row["a2_kld_max"] = float(kl.split("max ")[1].split(",")[0])
        if row["a2_kld_mean"] > 1e-3 or row["a2_kld_max"] > 2e-2:
            raise AssertionError(f"{name}: A2 logits too far from the int8 path {row}")
        results.append(row)
        print(json.dumps(row), flush=True)
    return results


def wmma_checks(module=None):
    for mode in ([], ["--bridge"], ["--bf16"], ["--bf16-pair"], ["--chain"]):
        tag = "wmma-" + (mode[0][2:] if mode else "native")
        print(run([BUILD / "wmma_gfx1100_check", module or BUILD / "wmma_gfx1100.hsaco", *mode], tag), end="", flush=True)


def serve_check(model, args):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    log = BUILD / "real-model-serve.log"
    with log.open("wb") as output:
        server = subprocess.Popen(["sh", str(ENGINE / "serve-gfx1100.sh"), str(model), "--port", str(port),
                                   "--chunk", str(args.chunk), "--draft", str(args.draft)],
                                  cwd=ENGINE, env=ENV, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 600
            base = f"http://127.0.0.1:{port}"
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"server exit {server.returncode}; see {log}")
                try:
                    with urllib.request.urlopen(base + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(0.5)
            else:
                raise TimeoutError(f"server startup timed out; see {log}")
            results = []
            prompts = [("Reply with exactly: gfx1100 ready", 64, "gfx1100 ready"),
                       ("What is 17 multiplied by 23? Give only the number.", 64, "391"),
                       ("Hi", 32, None)]
            if args.benchmark:
                long_prompt = "The project code is BLUE-7911.\n" + (
                    "A database transaction groups reads and writes into one atomic operation. "
                    "Concurrent readers should observe a consistent snapshot.\n" * 80
                ) + "\nWhat is the project code? Reply with only the code."
                prompts += [("Write a complete Python implementation of an LRU cache with a doubly linked list, "
                             "type hints, and unit tests. Provide the code directly.", 256, None),
                            (long_prompt, 32, "BLUE-7911"), (long_prompt, 32, "BLUE-7911")]
            for index, (prompt, limit, expected) in enumerate(prompts):
                body = {"model": "Qwen3.8-27B", "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0, "max_tokens": limit, "chat_template_kwargs": {"enable_thinking": False}}
                request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                                 {"Content-Type": "application/json"})
                start = time.monotonic()
                with urllib.request.urlopen(request, timeout=180) as response:
                    data = json.load(response)
                row = {"prompt": prompt, "elapsed_s": time.monotonic() - start, "response": data}
                results.append(row)
                choice = data["choices"][0]["message"]
                print(json.dumps({"request": index, "prompt_chars": len(prompt), "content": choice.get("content", "")[:160],
                                  "elapsed_s": row["elapsed_s"], "usage": data.get("usage")}), flush=True)
                if not choice.get("content"):
                    raise AssertionError("real model returned no content")
                if expected and expected not in choice["content"]:
                    raise AssertionError(f"unexpected response: {choice['content']!r}, expected {expected!r}")
            if args.benchmark and results[-1]["response"]["usage"]["prompt_tokens_details"]["cached_tokens"] == 0:
                raise AssertionError("repeated long prompt did not hit the prefix cache")
            return results
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--diagnose", choices=("qwen2", "llama-k", "qwen35", "qwen35-wide"))
    parser.add_argument("--serve-only", action="store_true", help="Run only the real-model HTTP smoke test")
    parser.add_argument("--benchmark", action="store_true", help="Add sustained code decode, long prefill, and prefix-cache checks")
    parser.add_argument("--draft", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--gemm-min", type=int, help="Override the small-GEMM threshold for a profile comparison")
    parser.add_argument("--wmma-only", action="store_true")
    parser.add_argument("--wmma-module", type=Path)
    args = parser.parse_args()
    if args.gemm_min is not None:
        ENV["IE_GEMM_MIN"] = str(args.gemm_min)
    if args.wmma_only:
        wmma_checks(args.wmma_module.resolve() if args.wmma_module else None)
        return
    if args.diagnose:
        ENV["IE_DUMP_OPS"] = "1"
        ENV["IE_DUMP_GPU_OPS"] = "1"
        for backend in ("cpu", "gpu"):
            run([BUILD / "ie-run", BUILD / f"tiny-{args.diagnose}.gguf", "--backend", backend,
                 "--hsaco", BUILD / "ie_kernels.hsaco", "--tokens", "5", "--n", "1", "--ctx", "256",
                 "--draft", "0", "--dump-logits", BUILD / f"diagnose-{backend}.logits"], f"diagnose-{backend}")
        return
    if args.serve_only and not args.model:
        parser.error("--serve-only requires --model")
    result = {"profile": {"gpu_arch": "gfx1100", "context": 8192, "chunk": args.chunk,
                          "draft": args.draft, "gemm_min": int(ENV.get("IE_GEMM_MIN", "2"))}}
    if not args.serve_only:
        result["tiny"] = tiny_checks()
    if args.model:
        result["real"] = serve_check(args.model.resolve(), args)
    name = (f"serve-draft{args.draft}-chunk{args.chunk}-gemm{ENV['IE_GEMM_MIN']}.json" if args.serve_only else "validation.json")
    (BUILD / name).write_text(json.dumps(result, indent=2) + "\n")
    print("validation passed", flush=True)


if __name__ == "__main__":
    main()
