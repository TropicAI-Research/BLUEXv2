# BLUEX-v2: Benchmarking LLMs on Open-Ended Questions from Brazilian University Entrance Exams

[![arXiv](https://img.shields.io/badge/arXiv-2606.22723-b31b1b.svg)](https://arxiv.org/abs/2606.22723)
[![HuggingFace Dataset](https://img.shields.io/badge/🤗%20Dataset-Tropic--AI%2FBLUEX--v2-blue)](https://huggingface.co/datasets/Tropic-AI/BLUEX-v2)

BLUEX-v2 is a benchmark for evaluating Large Language Models on open-ended, discursive questions from the second-phase entrance exams of Brazil's two leading universities: **UNICAMP (Comvest)** and **USP (Fuvest)**, covering exam years **2022–2025**.

- **395 questions / 919 subquestions** across 9 subjects
- **21 models evaluated** via an LLM-as-a-judge protocol (Sabiá-4 judge)
- **6 cognitive capability tags** per question (PRK, TU, IU, MR, BK, ML)
- 55.7% of questions contain images (represented as context-aware captions)

This repository contains the benchmark results and the code to reproduce inference and evaluation from the HuggingFace dataset.

---

## Citation

If you use BLUEX-v2 in your research, please cite:

```bibtex
@misc{santos2026bluexv2benchmarkingllms,
  title={BLUEX v2: Benchmarking LLMs on Open-Ended Questions from Brazilian University Entrance Exams},
  author={João Guilherme Alves Santos and Giovana Kerche Bonás and Thiago Laitz and Thales Sales Almeida and Helio Pedrini},
  year={2026},
  eprint={2606.22723},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2606.22723}
}
```

---

## Results

### Overall Model Ranking (top-5 / bottom-5)

| Rank | Model | Score (0–10) | Error % |
|------|-------|:------------:|:-------:|
| 1 | google/gemini-3.1-pro-preview | **9.10** | 0.68 |
| 2 | openai/gpt-5.4 | 8.92 | 0.00 |
| 3 | openai/gpt-5-mini | 8.90 | 0.00 |
| 4 | qwen/qwen3.5-122b-a10b | 8.83 | 0.23 |
| 5 | google/gemini-3.1-flash-lite-preview | 8.83 | 0.00 |
| … | … | … | … |
| 17 | microsoft/phi-4 | 7.09 | 0.00 |
| 18 | qwen/qwen-2.5-7b-instruct | 6.93 | 0.00 |
| 19 | cohere/command-r7b-12-2024 | 5.41 | 0.45 |
| 20 | meta-llama/llama-3.1-8b-instruct | 4.35 | 0.00 |
| 21 | meta-llama/llama-3.2-11b-vision-instruct | **4.18** | 0.00 |

Full ranking: [`results/model_scores.json`](results/model_scores.json)

### Subject Difficulty (macro-average over 21 models)

| Subject | Avg Score |
|---------|:---------:|
| Mathematics | 7.29 |
| Physics | 7.42 |
| Chemistry | 7.70 |
| Portuguese | 7.96 |
| Geography | 8.14 |
| Sociology | 8.22 |
| Biology | 8.22 |
| History | 8.32 |
| Philosophy | 8.52 |

### Capability Analysis

| Capability | Avg Score | Cross-Model Std |
|-----------|:---------:|:---------------:|
| MR — Mathematical Reasoning | 7.52 | 1.92 |
| IU — Image Understanding | 7.79 | 1.45 |
| PRK — Prior Knowledge | 8.04 | 1.40 |
| TU — Text Understanding | 8.14 | 1.22 |
| BK — Brazilian Knowledge | 8.30 | — |
| ML — Multilingual | 8.42 | — |

**Image penalty:** questions with images score 0.54 points lower on average (7.69 vs 8.23).

See [`results/`](results/) for the full data and [`results/figures/`](results/figures/) for the paper figures.

### Judge Validation (Human Agreement Study)

The LLM judge (Sabiá-4) was validated against two independent human reviewers (R1, R2) on 200 criterion-level annotation pairs (5 models × 11 subquestions × ~3.6 criteria each).

| Pair | Type | Raw Agreement (%) | Cohen's κ |
|------|------|:-----------------:|:---------:|
| R1 vs R2 | Human–Human | 94.5 | 0.820 |
| R1 vs Sabiá-4 | LLM–Human | 89.5 | 0.690 |
| R2 vs Sabiá-4 | LLM–Human | 87.0 | 0.640 |

Sabiá-4 reaches κ = 0.69 (substantial agreement per Landis & Koch), with a slight leniency bias (false positives more common than false negatives) — a preferable direction for a ranking benchmark.

---

## Setup

```bash
git clone https://github.com/TropicAI-Research/BLUEX-V2
cd BLUEX-V2
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file from the template:

```bash
cp .env.example .env
# Edit .env and fill in your API keys
```

---

## Running Inference

The inference script loads questions directly from the HuggingFace dataset.

```bash
# Run all 21 models on the full benchmark (880 subquestions)
python inference/run_inference.py

# Run specific models only
python inference/run_inference.py --models sabia-4 sabiazinho-4 openai/gpt-5-mini

# Run a single question (useful for testing)
python inference/run_inference.py --question-ids unicamp_2024_d2_fisica_q03

# Control concurrency
python inference/run_inference.py \
    --max-concurrent 8 \
    --max-openrouter-concurrency 4 \
    --max-maritaca-concurrency 2
```

Results are saved incrementally to `results/inference_results.json`. The script is **resumable** — re-running skips already-completed entries.

### API Keys Required

| Provider | Key | Models |
|----------|-----|--------|
| [OpenRouter](https://openrouter.ai/keys) | `OPENROUTER_API_KEY` | All models except Sabiá |
| [Maritaca](https://plataforma.maritaca.ai/chaves-de-api) | `MARITACA_API_KEY` | `sabia-4`, `sabiazinho-4` |

---

## Running Evaluation (LLM-as-a-Judge)

After inference, grade responses using Sabiá-4 as the judge:

```bash
python evaluation/evaluate_answers.py \
    --input-file results/inference_results.json \
    --output-file results/judgment.json \
    --workers 4 \
    --checkpoint-every 20
```

The judge scores each response against binary rubric criteria. Results are saved to `results/judgment.json` and the script is **resumable**.

### Scoring

Each subquestion has N binary criteria. Score = (criteria met / total criteria) × 10. The final model score is the macro-average across all 880 evaluated subquestions, with errors counted as 0.

---

## Dataset

The dataset is hosted on HuggingFace:

```python
from datasets import load_dataset
ds = load_dataset("Tropic-AI/BLUEX-v2", split="train")
print(ds[0])
```

Each row is one subquestion (919 rows total) with the full parent question context, capability tags, rubric criteria, and embedded images.

---

## Dataset Pipeline (for transparency)

The scripts in `dataset_pipeline/` reproduce the data construction steps used to build the HuggingFace dataset. You do **not** need to run these to use the benchmark — the HuggingFace dataset already contains the pre-computed captions and rubric criteria.

### Step 1 — Image Captioning (`generate_captions.py`)

Generates context-aware Portuguese descriptions of each question image using **Gemini** (via OpenRouter). The model receives the image together with the full question and subquestion texts, producing captions that describe visual content in relation to the exam question.

```bash
python dataset_pipeline/generate_captions.py \
    --questions-dir path/to/questions \
    --images-dir path/to/images
```

Requires `OPENROUTER_API_KEY`.

### Step 2 — Rubric Generation (`generate_marking_criteria.py`)

Uses **Sabiá-4** (via Maritaca) to decompose each official expected answer into a list of 2–4 discrete, binary-checkable criteria. These criteria become the scoring unit for the LLM judge.

```bash
python dataset_pipeline/generate_marking_criteria.py \
    --questions-dir path/to/questions \
    --workers 1 --sleep-seconds 0.5
```

Requires `MARITACA_API_KEY`.

---

## License

The benchmark code and results are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Exam questions are sourced from publicly available Comvest and Fuvest materials.
