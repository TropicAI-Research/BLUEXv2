"""
generate_captions.py — Context-aware image captioning for BLUEX-v2 questions

For each image associated with a question, generates a technical Portuguese
description using Gemini (via OpenRouter), providing the full question and
subquestion texts as context so the caption is grounded in the exam domain.

Captions are written back into the question JSON files under `caption_images`.
The HuggingFace dataset (Tropic-AI/BLUEX-v2) already contains pre-computed
captions — use this script only if you want to re-generate or caption new data.

Usage:
    # Caption all images (up to --max-images limit)
    python dataset_pipeline/generate_captions.py \\
        --questions-dir path/to/questions \\
        --images-dir path/to/images

    # Caption images for a single question only
    python dataset_pipeline/generate_captions.py \\
        --questions-dir path/to/questions \\
        --images-dir path/to/images \\
        --question-id unicamp_2024_d2_fisica_q03

Requires OPENROUTER_API_KEY in .env.
"""

import argparse
import base64
import glob
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in .env")

CAPTION_MODEL = "google/gemini-3-flash-preview"


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def generate_caption(image_path: str, question_context: str) -> str:
    """Call OpenRouter with the image + question context to get a caption."""
    if not os.path.exists(image_path):
        print(f"  [!] Image not found: {image_path}")
        return "Warning: image file not found."

    base64_image = encode_image(image_path)
    mime = "image/png" if image_path.lower().endswith(".png") else "image/jpeg"

    prompt = (
        "Você é um especialista em transcrição técnica e acessibilidade acadêmica. "
        "A imagem a ser descrita faz parte de uma questão de um exame acadêmico. "
        "Para sua referência, o texto abaixo contém o enunciado completo da questão e suas eventuais subquestões, "
        "fornecendo o domínio técnico e o vocabulário necessário para uma descrição precisa:\n\n"
        "--- CONTEXTO DA QUESTÃO (Enunciado e Subquestões) ---\n"
        f'"{question_context}"\n'
        "--- FIM DO CONTEXTO ---\n\n"
        "Sua tarefa é gerar uma descrição factual, técnica e rigorosa da imagem, seguindo estas diretrizes:\n"
        "1. USO DO CONTEXTO: Utilize as informações do enunciado e subquestões exclusivamente para identificar "
        "terminologias pertinentes, nomes de componentes, variáveis em gráficos ou conceitos científicos representados "
        "visualmente. A descrição deve ser tecnicamente compatível com o assunto da questão.\n"
        "2. DESCRIÇÃO VS. INTERPRETAÇÃO: Foque em descrever 'o quê' está visível (formas, dados, disposição espacial, "
        "rótulos). Evite fornecer a interpretação do fenômeno ou conclusões lógicas que o aluno deveria deduzir.\n"
        "3. DETALHAMENTO: Descreva eixos, legendas, escalas e a morfologia de diagramas ou ilustrações com precisão.\n\n"
        "RESTRIÇÕES ABSOLUTAS:\n"
        "- O contexto deve ser INVISÍVEL na descrição: Não utilize frases como 'segundo o enunciado'.\n"
        "- PROIBIDO fornecer a resposta: Não inclua o gabarito, resoluções ou pistas que resolvam a questão.\n"
        "- FOCO NA IMAGEM: Não descreva alternativas ou comandos da questão, a menos que estejam desenhados na figura.\n\n"
        "Sua resposta deve ser um parágrafo técnico, em português, focado exclusivamente na informação visual capturada."
    )

    try:
        resp = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/TropicAI-Research/BLUEX-V2",
                "X-Title": "BLUEX-v2 Captioning",
            },
            json={
                "model": CAPTION_MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64_image}"}},
                        ],
                    }
                ],
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"  [!] Caption generation failed for {image_path}: {e}")
        return "Caption generation failed."


def process(questions_dir: Path, images_dir: Path, max_images: int | None, question_id: str | None) -> None:
    files = sorted(glob.glob(str(questions_dir / "*.json")))
    if not files:
        print(f"No JSON files found in {questions_dir}")
        return

    print(f"Found {len(files)} question file(s).")
    images_done = 0
    question_found = False

    for file_path in files:
        if max_images and images_done >= max_images and not question_id:
            print(f"[!] Reached --max-images limit ({max_images}). Stopping.")
            break

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        modified = False

        for q in data:
            if max_images and images_done >= max_images and not question_id:
                break
            if question_id and q.get("id") != question_id:
                continue
            if question_id and q.get("id") == question_id:
                question_found = True

            # Build question context (stem + all subquestion texts)
            context_lines = [str(q.get("question_text", ""))]
            for sq in q.get("sub_questions", []):
                context_lines.append(f"Subquestão {sq.get('label', '')}) {sq.get('text', '')}")
            full_context = "\n".join(context_lines)

            # Question-level images
            assoc = q.get("associated_images") or []
            existing_caps = q.get("caption_images") or []
            if assoc and len(existing_caps) != len(assoc):
                q["caption_images"] = list(existing_caps)
                for img_name in assoc[len(existing_caps):]:
                    if max_images and images_done >= max_images and not question_id:
                        break
                    img_path = str(images_dir / img_name)
                    print(f"  Captioning {img_name} ...")
                    q["caption_images"].append(generate_caption(img_path, full_context))
                    images_done += 1
                    time.sleep(1)
                modified = True
            elif assoc:
                print(f"  Skipping {q.get('id')} images (already captioned)")

            # Subquestion-level images
            for sq in q.get("sub_questions", []):
                sq_assoc = sq.get("associated_images") or []
                sq_caps = sq.get("caption_images") or []
                if sq_assoc and len(sq_caps) != len(sq_assoc):
                    sq["caption_images"] = list(sq_caps)
                    for img_name in sq_assoc[len(sq_caps):]:
                        if max_images and images_done >= max_images and not question_id:
                            break
                        img_path = str(images_dir / img_name)
                        print(f"  Captioning {img_name} (subquestion) ...")
                        sq["caption_images"].append(generate_caption(img_path, full_context))
                        images_done += 1
                        time.sleep(1)
                    modified = True

        if modified:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"  --> Saved {file_path}")

        if question_id and question_found:
            break

    if question_id and not question_found:
        print(f"[!] Question '{question_id}' not found.")

    print(f"\nDone. {images_done} image(s) captioned.")


def main():
    parser = argparse.ArgumentParser(description="Generate context-aware image captions for BLUEX-v2 questions")
    parser.add_argument("--questions-dir", type=str, required=True,
                        help="Directory containing question JSON files")
    parser.add_argument("--images-dir", type=str, required=True,
                        help="Root directory for image files (paths in associated_images are relative to this)")
    parser.add_argument("--question-id", type=str, default=None,
                        help="Process a single question by ID (ignores --max-images)")
    parser.add_argument("--max-images", type=int, default=None,
                        help="Maximum number of images to caption in this run (default: no limit)")
    args = parser.parse_args()

    process(
        questions_dir=Path(args.questions_dir),
        images_dir=Path(args.images_dir),
        max_images=args.max_images,
        question_id=args.question_id,
    )


if __name__ == "__main__":
    main()
