"""
run_inference.py — BLUEX-v2 Inference Runner

Loads questions from the HuggingFace dataset (Tropic-AI/BLUEX-v2) and runs
inference across one or more LLMs, storing structured results in results.json.

Usage:
    python inference/run_inference.py
    python inference/run_inference.py --models sabia-4 sabiazinho-4
    python inference/run_inference.py --question-ids unicamp_2024_d2_fisica_q03

Requires a .env file (see .env.example) with:
    OPENROUTER_API_KEY  — for all non-Maritaca models
    MARITACA_API_KEY    — for sabia-4 and sabiazinho-4
"""

import argparse
import json
import os
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, Semaphore
import time

import requests
import openai
from datasets import load_dataset
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
HF_REPO_ID = "Tropic-AI/BLUEX-v2"
RESULTS_FILE = Path(__file__).resolve().parent.parent / "results" / "inference_results.json"

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MARITACA_API_KEY = os.getenv("MARITACA_API_KEY")

OPENROUTER_MODELS = [
    "qwen/qwen3.5-27b",
    "google/gemini-3.1-flash-lite-preview",
    "google/gemini-3.1-pro-preview",
    "google/gemma-4-26b-a4b-it",
    "qwen/qwen3.5-122b-a10b",
    "qwen/qwen3.5-35b-a3b",
    "qwen/qwen3.5-9b",
    "qwen/qwen-2.5-7b-instruct",
    "meta-llama/llama-4-scout",
    "meta-llama/llama-3.1-8b-instruct",
    "mistralai/mistral-small-2603",
    "openai/gpt-5.4",
    "openai/gpt-5-mini",
    "meta-llama/llama-3.2-11b-vision-instruct",
    "qwen/qwen3-30b-a3b-instruct-2507",
    "cohere/command-r7b-12-2024",
    "qwen/qwen3-8b",
    "qwen/qwen3-14b",
    "microsoft/phi-4",
]
MARITACA_MODELS = ["sabiazinho-4", "sabia-4"]
ALL_MODELS = OPENROUTER_MODELS + MARITACA_MODELS

# ---------------------------------------------------------------------------
# Image placeholder resolution
# ---------------------------------------------------------------------------
_IMAGE_RE = re.compile(r"\[IMAGE\s+(\d+)\]")


def _resolve_captions(text: str, caption_by_index: dict) -> str:
    """Replace [IMAGE N] placeholders with their context-aware captions."""
    if not isinstance(text, str):
        return ""

    def _sub(m):
        cap = caption_by_index.get(int(m.group(1)), "").strip()
        return f"[Descricao da imagem: {cap}]" if cap else f"[Descricao da imagem indisponivel para IMAGE {m.group(1)}]"

    return _IMAGE_RE.sub(_sub, text)


def _has_image_placeholder(text: str) -> bool:
    return bool(_IMAGE_RE.search(text)) if isinstance(text, str) else False


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------
def build_prompt(question_text: str, prev_context: str, label: str, sq_text: str) -> str:
    ctx_block = (
        "SUBQUESTOES ANTERIORES (conteúdo e respostas para contexto):\n"
        f"{prev_context}\n\n"
        if prev_context.strip()
        else ""
    )
    return (
        "Você é um candidato de alto desempenho respondendo uma questão discursiva de vestibular.\n"
        "Responda em português de forma completa, precisa e objetiva, utilizando o vocabulário técnico adequado ao tema.\n\n"
        "ENUNCIADO DA QUESTÃO:\n"
        f"{question_text}\n\n"
        f"{ctx_block}"
        "SUBQUESTÃO A RESPONDER:\n"
        f"Item {label}: {sq_text}\n\n"
        "Escreva sua resposta abaixo. Seja direto, completo e preciso.\n"
        "RESPOSTA:"
    )


# ---------------------------------------------------------------------------
# API calls
# ---------------------------------------------------------------------------
def _extract_maritaca_text(response) -> str:
    try:
        return response.output[0].content[0].text.strip()
    except Exception:
        pass
    if hasattr(response, "output_text") and response.output_text:
        return str(response.output_text).strip()
    return ""


def call_openrouter(model: str, prompt: str) -> str:
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/TropicAI-Research/BLUEX-V2",
            "X-Title": "BLUEX-v2 Inference",
        },
        json={"model": model, "messages": [{"role": "user", "content": prompt}]},
        timeout=180,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def call_maritaca(model: str, prompt: str) -> str:
    client = openai.OpenAI(api_key=MARITACA_API_KEY, base_url="https://chat.maritaca.ai/api")
    response = client.responses.create(
        model=model, input=[{"role": "user", "content": prompt}]
    )
    return _extract_maritaca_text(response)


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)):
        return True
    code = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if code in {429, 500, 502, 503, 504}:
        return True
    msg = str(exc).lower()
    return any(kw in msg for kw in ("timeout", "connection", "temporar", "rate limit"))


def infer(
    model: str,
    prompt: str,
    max_retries: int = 3,
    initial_backoff: float = 1.0,
    max_backoff: float = 20.0,
    jitter: float = 0.25,
) -> dict:
    call = call_openrouter if model in OPENROUTER_MODELS else call_maritaca
    ts = datetime.now(timezone.utc).isoformat()
    for attempt in range(max(1, max_retries + 1)):
        try:
            text = call(model, prompt)
            return {"response": text, "model": model, "timestamp": ts, "error": None, "attempts": attempt + 1}
        except Exception as e:
            if not _is_retryable(e) or attempt == max_retries:
                return {"response": None, "model": model, "timestamp": ts, "error": str(e), "attempts": attempt + 1}
            backoff = min(max_backoff, initial_backoff * (2 ** attempt)) + random.uniform(0, jitter)
            print(f"  [{model}] transient error; retry in {backoff:.1f}s (attempt {attempt + 1}/{max_retries + 1})")
            time.sleep(backoff)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------
def load_questions_from_hf(question_ids: list | None = None) -> list[dict]:
    """
    Load HF dataset and reconstruct one dict per (question, subquestion) with
    resolved image captions, grouped and ordered for sequential context building.

    Returns a list of question-group dicts:
        {
            "question_id": str,
            "university": str,
            "year": int,
            "subject": str,
            "question_text": str,          # raw (may have [IMAGE N])
            "caption_by_index": dict,      # {0: "caption text", ...}
            "subquestions": [              # ordered a → b → c
                {
                    "label": str,
                    "text": str,           # raw
                    "expected_answer": str,
                    "marking_criteria": list[str],
                }
            ],
        }
    """
    print(f"Loading dataset from HuggingFace: {HF_REPO_ID} ...")
    ds = load_dataset(HF_REPO_ID, split="train")

    # Group rows by question_id preserving insertion order
    groups: dict[str, dict] = {}
    for row in ds:
        qid = row["question_id"]
        if question_ids and qid not in question_ids:
            continue
        if qid not in groups:
            captions = row.get("caption_images") or []
            groups[qid] = {
                "question_id": qid,
                "university": row.get("university", ""),
                "year": int(row.get("year") or 0),
                "subject": row.get("subject", ""),
                "question_text": row.get("question_text", ""),
                "caption_by_index": {i: c for i, c in enumerate(captions) if isinstance(c, str)},
                "subquestions": [],
            }
        groups[qid]["subquestions"].append({
            "label": row.get("subquestion_label", ""),
            "text": row.get("subquestion_text", ""),
            "expected_answer": row.get("expected_answer", ""),
            "marking_criteria": list(row.get("marking_criteria") or []),
        })

    # Sort subquestions within each group by label (a → b → c)
    for g in groups.values():
        g["subquestions"].sort(key=lambda sq: sq["label"])

    questions = list(groups.values())
    print(f"  {len(questions)} questions loaded ({sum(len(g['subquestions']) for g in questions)} subquestions)")
    return questions


# ---------------------------------------------------------------------------
# Results persistence
# ---------------------------------------------------------------------------
def load_results() -> list:
    if RESULTS_FILE.exists():
        return json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    return []


def save_results(results: list) -> None:
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def process(
    question_ids: list | None = None,
    models: list | None = None,
    overwrite: bool = False,
    max_concurrent: int = 8,
    max_openrouter_concurrency: int = 4,
    max_maritaca_concurrency: int = 2,
    max_retries: int = 3,
    sleep_seconds: float = 0.0,
) -> None:
    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY not set in .env")
    if not MARITACA_API_KEY:
        raise ValueError("MARITACA_API_KEY not set in .env")

    models = models or ALL_MODELS
    questions = load_questions_from_hf(question_ids)
    results = load_results()

    # Build index: (question_id, label) → entry index
    entry_index: dict[tuple, int] = {
        (e["question_id"], e["subquestion_label"]): i
        for i, e in enumerate(results)
    }

    or_sem = Semaphore(max(1, max_openrouter_concurrency))
    ma_sem = Semaphore(max(1, max_maritaca_concurrency))
    lock = Lock()

    pending: list[tuple] = []  # (entry_idx, model, label, prompt)

    for q in questions:
        qid = q["question_id"]
        cap = q["caption_by_index"]
        q_text = _resolve_captions(q["question_text"], cap)
        print(f"\n=== {qid} ===")

        prev_lines: list[str] = []

        for sq in q["subquestions"]:
            label = sq["label"]
            sq_text = _resolve_captions(sq["text"], cap)
            expected = _resolve_captions(sq["expected_answer"], cap)

            # Skip subquestions where the expected answer itself requires an image response
            if _has_image_placeholder(sq["expected_answer"]) and not expected.strip():
                print(f"  [{label}] skipping — expected answer contains unresolvable image")
                continue

            prev_ctx = "\n\n".join(prev_lines)
            prompt = build_prompt(q_text, prev_ctx, label, sq_text)

            # Upsert entry
            key = (qid, label)
            if key not in entry_index:
                entry = {
                    "question_id": qid,
                    "subquestion_label": label,
                    "university": q["university"],
                    "year": q["year"],
                    "subject": q["subject"],
                    "question_text_resolved": q_text,
                    "subquestion_text_resolved": sq_text,
                    "expected_answer_resolved": expected,
                    "marking_criteria": sq["marking_criteria"],
                    "inference_prompt": prompt,
                    "responses": {},
                }
                results.append(entry)
                entry_index[key] = len(results) - 1
                save_results(results)

            idx = entry_index[key]

            for model in models:
                existing = results[idx]["responses"].get(model)
                if existing and existing.get("error") is None and not overwrite:
                    print(f"  [{label}] [{model}] already done, skipping")
                    continue
                pending.append((idx, model, label, prompt))

            # Build sequential context for the next subquestion
            prev_lines.append(f"Item {label}: {sq_text}")
            prev_lines.append(f"Resposta dada para o item {label}: {expected}" if expected else f"Resposta dada para o item {label}: (não disponível)")

    if not pending:
        print("\nNothing to infer. All entries complete.")
        return

    print(f"\nRunning {len(pending)} inference task(s) with {min(max_concurrent, len(pending))} workers...")

    def _run(task):
        idx, model, label, prompt = task
        sem = or_sem if model in OPENROUTER_MODELS else ma_sem
        with sem:
            result = infer(model, prompt, max_retries=max_retries)
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
        return idx, model, label, result

    with ThreadPoolExecutor(max_workers=min(max_concurrent, len(pending))) as pool:
        futures = {pool.submit(_run, task): task for task in pending}
        for future in as_completed(futures):
            idx, model, label, result = future.result()
            with lock:
                results[idx]["responses"][model] = result
                if result["error"]:
                    print(f"  [{label}] [{model}] ERROR: {result['error']}")
                else:
                    preview = (result["response"] or "")[:80].replace("\n", " ")
                    print(f"  [{label}] [{model}] -> {preview}...")
                save_results(results)

    print(f"\nDone. Results saved to: {RESULTS_FILE}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="BLUEX-v2 inference runner (loads from HuggingFace)")
    parser.add_argument("--question-ids", nargs="+", metavar="ID",
                        help="Specific question IDs to process (default: all)")
    parser.add_argument("--models", nargs="+", metavar="MODEL",
                        help=f"Models to run (default: all {len(ALL_MODELS)} models)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-run inference even for already-completed entries")
    parser.add_argument("--max-concurrent", type=int, default=8,
                        help="Max parallel model calls (default: 8)")
    parser.add_argument("--max-openrouter-concurrency", type=int, default=4,
                        help="Max simultaneous OpenRouter calls (default: 4)")
    parser.add_argument("--max-maritaca-concurrency", type=int, default=2,
                        help="Max simultaneous Maritaca calls (default: 2)")
    parser.add_argument("--max-retries", type=int, default=3,
                        help="Max retries per request on transient errors (default: 3)")
    parser.add_argument("--sleep-seconds", type=float, default=0.0,
                        help="Delay between calls per worker (default: 0)")
    args = parser.parse_args()

    if args.models:
        invalid = [m for m in args.models if m not in ALL_MODELS]
        if invalid:
            print(f"[!] Unknown model(s): {invalid}\nAvailable: {ALL_MODELS}")
            return

    process(
        question_ids=args.question_ids,
        models=args.models,
        overwrite=args.overwrite,
        max_concurrent=max(1, args.max_concurrent),
        max_openrouter_concurrency=max(1, args.max_openrouter_concurrency),
        max_maritaca_concurrency=max(1, args.max_maritaca_concurrency),
        max_retries=max(0, args.max_retries),
        sleep_seconds=max(0.0, args.sleep_seconds),
    )


if __name__ == "__main__":
    main()
