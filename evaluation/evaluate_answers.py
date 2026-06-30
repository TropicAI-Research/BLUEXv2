"""
evaluate_answers.py — BLUEX-v2 LLM-as-a-Judge Evaluator

Reads the inference results produced by inference/run_inference.py and grades
each model response against the rubric criteria using Sabiá-4 as the judge.

Usage:
    python evaluation/evaluate_answers.py --input-file results/inference_results.json
    python evaluation/evaluate_answers.py \\
        --input-file results/inference_results.json \\
        --output-file results/judgment.json \\
        --workers 4

Requires a .env file (see .env.example) with:
    MARITACA_API_KEY  — used to call Sabiá-4 as the LLM judge
"""

import argparse
import json
import os
import random
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import openai
from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

load_dotenv(REPO_ROOT / ".env")

JUDGE_MODEL = "sabia-4"
_THREAD_LOCAL = threading.local()


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------
def compute_retry_delay(base: float, attempt: int, factor: float, max_delay: float, jitter: float) -> float:
    delay = min(base * (factor ** attempt), max_delay)
    return max(0.0, delay + (random.uniform(0, jitter) if jitter > 0 else 0))


def strip_code_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1]
        if s.endswith("```"):
            s = s.rsplit("\n", 1)[0]
    return s.strip()


def extract_maritaca_text(response) -> str:
    try:
        return response.output[0].content[0].text.strip()
    except Exception:
        pass
    if hasattr(response, "output_text") and response.output_text:
        return str(response.output_text).strip()
    return ""


def parse_first_json(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    return decoder.raw_decode(text.lstrip())[0]


def to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "sim", "1"}:
            return True
        if lowered in {"false", "no", "nao", "não", "0"}:
            return False
    return False


# ---------------------------------------------------------------------------
# Judge prompt
# ---------------------------------------------------------------------------
def build_judge_prompt(
    question_text: str,
    subquestion_label: str,
    subquestion_text: str,
    expected_answer: str,
    criteria_list: list[str],
    model_name: str,
    student_answer: str,
) -> str:
    criteria_lines = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(criteria_list))
    return (
        "Você é corretor sênior de provas discursivas (UNICAMP/USP). Avalie cada critério da rúbrica\n"
        "decidindo se a resposta do aluno cumpre o critério, com base no GABARITO como referência.\n\n"
        "REGRA DE OURO: a rúbrica codifica IDEIAS, não palavras-chave. Sua missão é checar se a IDEIA\n"
        "está na resposta — não se as palavras estão. Sempre que o aluno expressa o conteúdo do critério\n"
        "com palavras diferentes, marque is_met=true.\n\n"
        "PRINCÍPIO 1 — PARÁFRASE E SINONÍMIA SÃO ACEITAS.\n"
        "Mesma ideia + palavras diferentes = is_met=true. Não exija termos técnicos do gabarito.\n\n"
        "PRINCÍPIO 2 — INSTÂNCIAS, EXEMPLOS, PROPRIEDADES E CATEGORIAS SÃO INTERCAMBIÁVEIS\n"
        "QUANDO REPRESENTAM O MESMO CONTEÚDO.\n\n"
        "PRINCÍPIO 3 — CONTEÚDO IMPLÍCITO LOGICAMENTE INEQUÍVOCO CONTA.\n"
        "Se o termo usado pelo aluno CONTÉM ou IMPLICA POR DEFINIÇÃO o conteúdo do critério, é true.\n\n"
        "PRINCÍPIO 4 — VALORES NUMÉRICOS E UNIDADES EQUIVALENTES.\n"
        "Mesmo valor em outra unidade ou notação = is_met=true (ex.: 0,5 m = 50 cm = 500 mm).\n"
        "Aproximações razoáveis devem ser aceitas quando preservam o raciocínio correto.\n\n"
        "PRINCÍPIO 5 — JULGUE A IDEIA, NÃO A FORMA.\n"
        "Reordenar, parafrasear ou trocar exemplos equivalentes não desqualifica a resposta.\n\n"
        "Marque is_met=false APENAS quando:\n"
        "  • A resposta OMITE completamente o ponto pedido;\n"
        "  • A resposta afirma o OPOSTO ou erra um valor numérico essencial;\n"
        "  • A resposta substitui o conceito por algo SEMANTICAMENTE DIFERENTE.\n\n"
        "TESTE FINAL: pergunte-se 'um corretor humano experiente daria o ponto?'.\n"
        "Se houver espaço razoável para sim, marque is_met=true.\n\n"
        f"CONTEXTO DA QUESTÃO:\n{question_text}\n\n"
        f"SUBQUESTÃO (Item {subquestion_label}): {subquestion_text}\n\n"
        f"GABARITO (referência conceitual):\n{expected_answer}\n\n"
        f"CRITÉRIOS DA RÚBRICA:\n{criteria_lines}\n\n"
        f"RESPOSTA DO ALUNO:\n{student_answer}\n"
    )


# ---------------------------------------------------------------------------
# Sabiá-4 evaluation call
# ---------------------------------------------------------------------------
EVALUATION_SCHEMA = {
    "type": "object",
    "properties": {
        "criteria_checks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "criterion": {"type": "string"},
                    "is_met": {"type": "boolean"},
                    "justification": {"type": "string"},
                },
                "required": ["criterion", "is_met", "justification"],
                "additionalProperties": False,
            },
        },
        "overall_comment": {"type": "string"},
    },
    "required": ["criteria_checks", "overall_comment"],
    "additionalProperties": False,
}


def get_thread_client(api_key: str):
    client = getattr(_THREAD_LOCAL, "client", None)
    if client is None:
        client = openai.OpenAI(api_key=api_key, base_url="https://chat.maritaca.ai/api")
        _THREAD_LOCAL.client = client
    return client


def evaluate_with_sabia(
    client,
    question_text: str,
    subquestion_label: str,
    subquestion_text: str,
    expected_answer: str,
    criteria_list: list[str],
    model_name: str,
    student_answer: str,
    retries: int = 3,
    retry_sleep: float = 1.5,
    retry_factor: float = 2.0,
    max_retry_sleep: float = 12.0,
    retry_jitter: float = 0.3,
) -> dict:
    prompt = build_judge_prompt(
        question_text=question_text,
        subquestion_label=subquestion_label,
        subquestion_text=subquestion_text,
        expected_answer=expected_answer,
        criteria_list=criteria_list,
        model_name=model_name,
        student_answer=student_answer,
    )

    last_error = None
    for attempt in range(retries + 1):
        try:
            response = client.responses.create(
                model=JUDGE_MODEL,
                instructions=(
                    "Você é um especialista em correção de provas discursivas de vestibular (UNICAMP/USP). "
                    "Avalie cada critério da rúbrica de forma binária (true/false). "
                    "Retorne somente JSON válido."
                ),
                input=prompt,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "evaluation_result",
                        "schema": EVALUATION_SCHEMA,
                    }
                },
            )

            raw = strip_code_fences(extract_maritaca_text(response))
            parsed = parse_first_json(raw)

            if not isinstance(parsed, dict) or "criteria_checks" not in parsed:
                raise ValueError("Invalid judge response structure")

            checks = parsed.get("criteria_checks", [])
            by_criterion = {}
            for item in checks:
                if isinstance(item, dict) and item.get("criterion"):
                    c = str(item["criterion"]).strip()
                    by_criterion[c] = {
                        "criterion": c,
                        "is_met": to_bool(item.get("is_met", False)),
                        "justification": str(item.get("justification", "")).strip(),
                    }

            normalized = []
            for c in criteria_list:
                if c in by_criterion:
                    normalized.append(by_criterion[c])
                else:
                    normalized.append({"criterion": c, "is_met": False, "justification": "Critério não retornado pelo avaliador."})

            usage = getattr(response, "usage", None)
            return {
                "criteria_checks": normalized,
                "overall_comment": str(parsed.get("overall_comment", "")).strip(),
                "error": None,
                "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
                "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
            }

        except Exception as exc:
            last_error = str(exc)
            if attempt < retries:
                delay = compute_retry_delay(retry_sleep, attempt, retry_factor, max_retry_sleep, retry_jitter)
                print(f"  Judge retry {attempt + 1}/{retries}: {last_error} — waiting {delay:.1f}s")
                time.sleep(delay)

    return {
        "criteria_checks": [{"criterion": c, "is_met": False, "justification": "Falha na avaliação."} for c in criteria_list],
        "overall_comment": "",
        "error": last_error or "Unknown error",
        "input_tokens": 0,
        "output_tokens": 0,
    }


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def safe_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", delete=False,
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
        ) as tf:
            json.dump(payload, tf, ensure_ascii=False, indent=2)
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
# Evaluation pipeline
# ---------------------------------------------------------------------------
def evaluate_file(
    input_file: Path,
    output_file: Path,
    workers: int = 1,
    sleep_seconds: float = 0.3,
    overwrite: bool = False,
    retry_error_reviews: bool = True,
    checkpoint_every: int = 20,
    retries: int = 3,
    retry_sleep: float = 1.5,
    retry_factor: float = 2.0,
    max_retry_sleep: float = 12.0,
    retry_jitter: float = 0.3,
) -> None:
    maritaca_api_key = os.getenv("MARITACA_API_KEY")
    if not maritaca_api_key:
        raise ValueError("MARITACA_API_KEY not found in .env")

    data: list = json.loads(input_file.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Input file must contain a JSON list of subquestion entries")

    reviews: dict = {}
    skipped = retried_errors = 0
    total_evals = total_input_errors = eval_errors = 0
    total_in_tok = total_out_tok = 0
    checkpoint_pending = checkpoint_flushes = 0
    tokens_lock = threading.Lock()
    started_at = datetime.now(timezone.utc)
    started_perf = time.perf_counter()

    if not overwrite and output_file.exists():
        try:
            prev = json.loads(output_file.read_text(encoding="utf-8"))
            if isinstance(prev.get("reviews"), dict):
                reviews = dict(prev["reviews"])
                print(f"Resuming from {len(reviews)} existing review(s).")
        except Exception as e:
            print(f"Could not load existing output: {e}")

    def build_snapshot(finished_at: datetime, exec_secs: float) -> dict:
        return {
            "evaluator_model": JUDGE_MODEL,
            "updated_at": finished_at.isoformat(),
            "metadata": {
                "generated_at": finished_at.isoformat(),
                "started_at": started_at.isoformat(),
                "finished_at": finished_at.isoformat(),
                "execution_seconds": exec_secs,
                "input_file": str(input_file),
                "total_subquestions": len(data),
                "total_evaluations": total_evals,
                "total_input_errors": total_input_errors,
                "evaluation_errors": eval_errors,
                "tokens_input": total_in_tok,
                "tokens_output": total_out_tok,
                "workers": workers,
                "checkpoint_flushes": checkpoint_flushes,
            },
            "reviews": reviews,
        }

    def checkpoint(force: bool = False) -> None:
        nonlocal checkpoint_pending, checkpoint_flushes
        if checkpoint_every <= 0 or (not force and checkpoint_pending < checkpoint_every):
            return
        now = datetime.now(timezone.utc)
        safe_write_json(output_file, build_snapshot(now, round(time.perf_counter() - started_perf, 3)))
        checkpoint_flushes += 1
        checkpoint_pending = 0
        print(f"[*] Checkpoint saved → {output_file}")

    evaluation_tasks = []

    for item in data:
        if not isinstance(item, dict):
            continue

        question_id = str(item.get("question_id", "")).strip()
        label = str(item.get("subquestion_label", "")).strip()
        q_text = str(item.get("question_text_resolved") or item.get("question_text") or "").strip()
        sq_text = str(item.get("subquestion_text_resolved") or item.get("subquestion_text") or "").strip()
        expected = str(item.get("expected_answer_resolved") or item.get("expected_answer") or "").strip()

        # Accept marking_criteria as list or as {"criterias": [...]} dict
        mc = item.get("marking_criteria", [])
        if isinstance(mc, dict):
            mc = mc.get("criterias", [])
        criteria_list = [str(c).strip() for c in (mc or []) if str(c).strip()]

        responses = item.get("responses", {})
        if not isinstance(responses, dict):
            responses = {}

        for model_name, resp_data in responses.items():
            review_id = f"{question_id}::{label}::{model_name}"

            if not overwrite and review_id in reviews:
                existing_err = str((reviews[review_id] or {}).get("evaluation_error") or "").strip()
                if retry_error_reviews and existing_err:
                    retried_errors += 1
                else:
                    skipped += 1
                    continue

            if not isinstance(resp_data, dict):
                continue

            resp_text = resp_data.get("response")
            resp_err = resp_data.get("error")

            if resp_err or not isinstance(resp_text, str) or not resp_text.strip():
                now = datetime.now(timezone.utc).isoformat()
                total_input_errors += 1
                reviews[review_id] = {
                    "review_id": review_id,
                    "received_response": resp_text or "",
                    "judgments": {str(i): "no" for i in range(len(criteria_list))},
                    "justifications": {str(i): "Empty or errored model response." for i in range(len(criteria_list))},
                    "overall_comment": "",
                    "evaluation_error": str(resp_err) if resp_err else "Empty response",
                    "updated_at": now,
                    "created_at": now,
                }
                checkpoint_pending += 1
                checkpoint()
                continue

            evaluation_tasks.append({
                "review_id": review_id,
                "question_text": q_text,
                "subquestion_label": label,
                "subquestion_text": sq_text,
                "expected_answer": expected,
                "criteria_list": criteria_list,
                "model_name": model_name,
                "student_answer": resp_text,
            })

    def consume(review_id, review_payload, has_error, in_tok=0, out_tok=0):
        nonlocal total_evals, eval_errors, checkpoint_pending, total_in_tok, total_out_tok
        reviews[review_id] = review_payload
        total_evals += 1
        if has_error:
            eval_errors += 1
        with tokens_lock:
            total_in_tok += in_tok
            total_out_tok += out_tok
        checkpoint_pending += 1
        checkpoint()

    def run_task(task):
        client = get_thread_client(maritaca_api_key)
        try:
            ev = evaluate_with_sabia(
                client=client,
                question_text=task["question_text"],
                subquestion_label=task["subquestion_label"],
                subquestion_text=task["subquestion_text"],
                expected_answer=task["expected_answer"],
                criteria_list=task["criteria_list"],
                model_name=task["model_name"],
                student_answer=task["student_answer"],
                retries=retries,
                retry_sleep=retry_sleep,
                retry_factor=retry_factor,
                max_retry_sleep=max_retry_sleep,
                retry_jitter=retry_jitter,
            )
        finally:
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

        judgments = {str(i): ("yes" if c["is_met"] else "no") for i, c in enumerate(ev["criteria_checks"])}
        justifications = {str(i): c["justification"] for i, c in enumerate(ev["criteria_checks"])}
        now = datetime.now(timezone.utc).isoformat()
        review = {
            "review_id": task["review_id"],
            "received_response": task["student_answer"],
            "judgments": judgments,
            "justifications": justifications,
            "overall_comment": ev["overall_comment"],
            "evaluation_error": ev["error"],
            "updated_at": now,
            "created_at": now,
        }
        return task["review_id"], review, bool(ev["error"]), ev["input_tokens"], ev["output_tokens"]

    print(f"Skipped {skipped} already-evaluated entries. Running {len(evaluation_tasks)} evaluation(s)...")

    if workers <= 1:
        for task in evaluation_tasks:
            consume(*run_task(task))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for future in as_completed([pool.submit(run_task, t) for t in evaluation_tasks]):
                consume(*future.result())

    checkpoint(force=True)
    finished_at = datetime.now(timezone.utc)
    exec_secs = round(time.perf_counter() - started_perf, 3)
    safe_write_json(output_file, build_snapshot(finished_at, exec_secs))

    print(f"\n{'='*50}")
    print(f"  Evaluations run   : {total_evals}")
    print(f"  Evaluation errors : {eval_errors}")
    print(f"  Input errors      : {total_input_errors}")
    print(f"  Tokens (in/out)   : {total_in_tok:,} / {total_out_tok:,}")
    print(f"  Execution time    : {exec_secs:.1f}s")
    print(f"  Output file       : {output_file}")
    print(f"{'='*50}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="BLUEX-v2 LLM-as-a-judge evaluator using Sabiá-4")
    parser.add_argument("--input-file", type=str,
                        default=str(REPO_ROOT / "results" / "inference_results.json"),
                        help="Inference results JSON produced by run_inference.py")
    parser.add_argument("--output-file", type=str,
                        default=str(REPO_ROOT / "results" / "judgment.json"),
                        help="Output file for judgment results")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel evaluation workers (default: 1)")
    parser.add_argument("--sleep-seconds", type=float, default=0.3,
                        help="Delay between API calls to reduce rate-limit risk (default: 0.3)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-evaluate all entries, discarding any existing results")
    parser.add_argument("--no-retry-errors", dest="retry_error_reviews", action="store_false",
                        help="Do not retry entries that previously errored")
    parser.set_defaults(retry_error_reviews=True)
    parser.add_argument("--checkpoint-every", type=int, default=20,
                        help="Save checkpoint every N completed evaluations (default: 20)")
    parser.add_argument("--retries", type=int, default=3,
                        help="Max retries per judge call on transient errors (default: 3)")
    args = parser.parse_args()

    evaluate_file(
        input_file=Path(args.input_file),
        output_file=Path(args.output_file),
        workers=max(1, args.workers),
        sleep_seconds=args.sleep_seconds,
        overwrite=args.overwrite,
        retry_error_reviews=args.retry_error_reviews,
        checkpoint_every=max(0, args.checkpoint_every),
        retries=args.retries,
    )


if __name__ == "__main__":
    main()
