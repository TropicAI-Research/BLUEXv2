"""
generate_marking_criteria.py — LLM rubric generation for BLUEX-v2 subquestions

For each subquestion with an official expected answer, uses Sabiá-4 to decompose
the answer into a list of discrete, independently checkable binary criteria.
These criteria are the scoring unit used by the LLM judge at evaluation time.

Generated criteria are written back into the question JSON files under
`marking_criteria.criterias`. The HuggingFace dataset (Tropic-AI/BLUEX-v2)
already contains pre-computed criteria — use this script only if you want to
re-generate or generate criteria for new questions.

Usage:
    python dataset_pipeline/generate_marking_criteria.py \\
        --questions-dir path/to/questions

    # Test mode (process at most 20 subquestions)
    python dataset_pipeline/generate_marking_criteria.py \\
        --questions-dir path/to/questions \\
        --max-subquestions 20

    # Re-generate existing criteria
    python dataset_pipeline/generate_marking_criteria.py \\
        --questions-dir path/to/questions \\
        --overwrite

Requires MARITACA_API_KEY in .env.
"""

import argparse
import concurrent.futures
import glob
import json
import logging
import os
import random
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import openai
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
MARITACA_API_KEY = os.getenv("MARITACA_API_KEY")
if not MARITACA_API_KEY:
    raise ValueError("MARITACA_API_KEY not found in .env")

MODEL_NAME = "sabia-4"
logger = logging.getLogger("generate_marking_criteria")

client = openai.OpenAI(api_key=MARITACA_API_KEY, base_url="https://chat.maritaca.ai/api")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def strip_code_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1]
        if s.endswith("```"):
            s = s.rsplit("\n", 1)[0]
    return s.strip()


def extract_text(response) -> str:
    try:
        return response.output[0].content[0].text.strip()
    except Exception:
        pass
    if hasattr(response, "output_text") and response.output_text:
        return str(response.output_text).strip()
    return ""


def parse_json(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    return decoder.raw_decode(text.lstrip())[0]


def compute_retry_delay(base: float, attempt: int, factor: float, max_delay: float, jitter: float) -> float:
    delay = min(base * (factor ** attempt), max_delay)
    return max(0.0, delay + (random.uniform(0, jitter) if jitter > 0 else 0))


def safe_write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", delete=False,
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
        ) as tf:
            json.dump(data, tf, ensure_ascii=False, indent=2)
            tf.flush()
            os.fsync(tf.fileno())
            tmp = Path(tf.name)
        os.replace(tmp, path)
    finally:
        if tmp and tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Rubric generation prompt
# ---------------------------------------------------------------------------
def build_prompt(
    question_text: str,
    all_subquestions_text: str,
    target_label: str,
    target_text: str,
    expected_answer: str,
) -> str:
    return (
        "Você é um corretor sênior. Gere a RÚBRICA MAIS ENXUTA possível em JSON.\n\n"
        f"CONTEXTO:\n{question_text}\n\n"
        f"SUBQUESTÕES:\n{all_subquestions_text}\n\n"
        f"SUBQUESTÃO-ALVO ({target_label}): {target_text}\n\n"
        f"GABARITO:\n{expected_answer}\n\n"
        "META: a menor rúbrica que ainda permita correção justa.\n\n"
        "TESTE PARA CADA ITEM (auto-verificação):\n"
        "(a) Tem conteúdo concreto (valor, nome, fórmula, conceito) — não só ação?\n"
        "(b) Um corretor que não viu o gabarito consegue julgar?\n"
        "(c) É distinto dos outros itens (não é repetição)?\n"
        "Se a resposta for NÃO em qualquer ponto, REESCREVA ou REMOVA.\n\n"
        "DEFAULT: 2 a 4 itens. Apenas suba para 5 se o gabarito tem 5 fatos distintos.\n\n"
        "PROIBIÇÕES:\n"
        "- Advérbios vazios ('corretamente', 'adequadamente') sem conteúdo concreto.\n"
        "- Itens-resumo ('resposta correta', 'resultado final' sem valor).\n"
        "- Inventar valores/passos que o gabarito não tem.\n"
        "- Repetir o mesmo fato em itens diferentes.\n\n"
        "Para questões com alternativas válidas ('cite UMA de N opções'),\n"
        "use UM item listando as opções com 'ou'.\n\n"
        "Saída JSON pura, sem markdown:\n"
        '{"criterias": ["...", "..."]}'
    )


def generate_criteria(
    question_text: str,
    all_subquestions_text: str,
    target_label: str,
    target_text: str,
    expected_answer: str,
    retries: int = 2,
    retry_sleep: float = 1.0,
    retry_factor: float = 2.0,
    max_retry_sleep: float = 12.0,
    retry_jitter: float = 0.3,
) -> dict:
    prompt = build_prompt(question_text, all_subquestions_text, target_label, target_text, expected_answer)
    last_error = None

    for attempt in range(retries + 1):
        try:
            response = client.responses.create(
                model=MODEL_NAME,
                input=[{"role": "user", "content": prompt}],
            )
            raw = strip_code_fences(extract_text(response))
            parsed = parse_json(raw)
            if not isinstance(parsed, dict):
                raise ValueError("Response is not a JSON object")
            criteria = [str(c).strip() for c in parsed.get("criterias", []) if str(c).strip()]
            if not criteria:
                raise ValueError("Empty criteria list")

            usage = getattr(response, "usage", None)
            return {
                "success": True,
                "criterias": criteria,
                "error": None,
                "attempts": attempt + 1,
                "tokens": {
                    "prompt": int(getattr(usage, "input_tokens", 0) or 0),
                    "completion": int(getattr(usage, "output_tokens", 0) or 0),
                },
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt < retries:
                delay = compute_retry_delay(retry_sleep, attempt, retry_factor, max_retry_sleep, retry_jitter)
                logger.warning("Retry %s/%s for item %s: %s — waiting %.1fs", attempt + 1, retries, target_label, last_error, delay)
                time.sleep(delay)

    return {
        "success": False,
        "criterias": [],
        "error": last_error,
        "attempts": retries + 1,
        "tokens": {"prompt": 0, "completion": 0},
    }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def collect_candidates(questions_dir: Path, overwrite: bool) -> tuple[list[dict], dict[str, list]]:
    files = sorted(glob.glob(str(questions_dir / "*.json")))
    questions_by_file: dict[str, list] = {}
    candidates = []

    for file_path in files:
        with open(file_path, "r", encoding="utf-8") as f:
            questions_by_file[file_path] = json.load(f)

        for q_idx, q in enumerate(questions_by_file[file_path]):
            q_text = str(q.get("question_text", "")).strip()
            sub_questions = q.get("sub_questions", [])
            all_sq_text = "\n".join(
                f"Item {sq.get('label', '')}: {sq.get('text', '')}" for sq in sub_questions
            )

            for sq_idx, sq in enumerate(sub_questions):
                label = str(sq.get("label", "")).strip()
                expected = str(sq.get("expected_answer", "")).strip()
                if not expected:
                    continue

                existing = sq.get("marking_criteria")
                has_existing = (
                    isinstance(existing, dict)
                    and isinstance(existing.get("criterias"), list)
                    and len(existing.get("criterias", [])) > 0
                )
                if has_existing and not overwrite:
                    continue

                candidates.append({
                    "file_path": file_path,
                    "q_idx": q_idx,
                    "sq_idx": sq_idx,
                    "question_id": str(q.get("id", f"q_{q_idx}")).strip(),
                    "label": label,
                    "question_text": q_text,
                    "all_subquestions_text": all_sq_text,
                    "sq_text": str(sq.get("text", "")).strip(),
                    "expected_answer": expected,
                })

    return candidates, questions_by_file


def process(
    questions_dir: Path,
    max_subquestions: int | None = None,
    overwrite: bool = False,
    workers: int = 1,
    sleep_seconds: float = 0.5,
    retries: int = 2,
    checkpoint_every: int = 20,
) -> None:
    candidates, questions_by_file = collect_candidates(questions_dir, overwrite)

    if not candidates:
        logger.info("No eligible subquestions to process.")
        return

    if max_subquestions:
        candidates = candidates[:max_subquestions]

    logger.info("Processing %s subquestion(s)...", len(candidates))

    success_count = error_count = processed = checkpoint_pending = 0
    dirty_files: set[str] = set()

    def handle(result: dict) -> None:
        nonlocal success_count, error_count, processed, checkpoint_pending
        fp, q_idx, sq_idx, label = result["file_path"], result["q_idx"], result["sq_idx"], result["label"]
        processed += 1

        if result["success"]:
            questions_by_file[fp][q_idx]["sub_questions"][sq_idx]["marking_criteria"] = {
                "criterias": result["criterias"],
                "model": MODEL_NAME,
            }
            dirty_files.add(fp)
            success_count += 1
            logger.info("[OK] %s item %s — %s criteria", result["question_id"], label, len(result["criterias"]))
        else:
            error_count += 1
            logger.error("[ERR] %s item %s — %s", result["question_id"], label, result["error"])

        checkpoint_pending += 1
        if checkpoint_every > 0 and checkpoint_pending >= checkpoint_every and dirty_files:
            for f in list(dirty_files):
                safe_write_json(Path(f), questions_by_file[f])
            dirty_files.clear()
            checkpoint_pending = 0
            logger.info("[*] Checkpoint saved (%s processed so far)", processed)

    def run_task(target: dict) -> dict:
        try:
            result = generate_criteria(
                question_text=target["question_text"],
                all_subquestions_text=target["all_subquestions_text"],
                target_label=target["label"],
                target_text=target["sq_text"],
                expected_answer=target["expected_answer"],
                retries=retries,
            )
        finally:
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)
        return {**target, **result}

    if workers <= 1:
        for target in candidates:
            handle(run_task(target))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for future in concurrent.futures.as_completed([pool.submit(run_task, t) for t in candidates]):
                try:
                    handle(future.result())
                except Exception as e:
                    logger.exception("Unexpected error: %s", e)

    # Final flush
    for f in dirty_files:
        safe_write_json(Path(f), questions_by_file[f])

    logger.info("Done. Success=%s, Errors=%s", success_count, error_count)


def main():
    parser = argparse.ArgumentParser(description="Generate binary rubric criteria for BLUEX-v2 subquestions using Sabiá-4")
    parser.add_argument("--questions-dir", type=str, required=True,
                        help="Directory containing question JSON files")
    parser.add_argument("--max-subquestions", type=int, default=None,
                        help="Process at most N subquestions (useful for testing)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-generate criteria even if already present")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel threads (default: 1)")
    parser.add_argument("--sleep-seconds", type=float, default=0.5,
                        help="Delay between API calls (default: 0.5)")
    parser.add_argument("--retries", type=int, default=2,
                        help="Max retries per API call on transient errors (default: 2)")
    parser.add_argument("--checkpoint-every", type=int, default=20,
                        help="Save JSON files every N processed subquestions (default: 20)")
    parser.add_argument("--log-level", type=str, default="INFO",
                        help="Logging level: DEBUG, INFO, WARNING, ERROR")
    args = parser.parse_args()

    setup_logging(args.log_level)
    process(
        questions_dir=Path(args.questions_dir),
        max_subquestions=args.max_subquestions,
        overwrite=args.overwrite,
        workers=max(1, args.workers),
        sleep_seconds=max(0.0, args.sleep_seconds),
        retries=max(0, args.retries),
        checkpoint_every=max(1, args.checkpoint_every),
    )


if __name__ == "__main__":
    main()
