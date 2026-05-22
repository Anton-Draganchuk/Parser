import argparse
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


IMAGE_RE = re.compile(r"!\[.*?\]\((.*?)\)")


def normalize(text: str) -> str:
    if text is None:
        return ""
    text = text.replace("\u00ad", "")
    text = text.replace("￾", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_md(path: Path) -> str:
    return normalize(path.read_text(encoding="utf-8"))


def short_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:8]


def safe_id(text: str, max_len: int = 180) -> str:
    text = re.sub(r"[^0-9A-Za-zА-Яа-яЁё]+", "_", text)
    text = re.sub(r"_+", "_", text)
    text = text.strip("_")
    if len(text) > max_len:
        return f"{text[:max_len]}_{short_hash(text)}"
    return text


def detect_year(text: str):
    match = re.search(r"(19|20)\d{2}", text or "")
    return int(match.group(0)) if match else None


def make_book_sample(md_text: str, max_chars: int = 50000) -> str:
    n = len(md_text)
    part = max_chars // 4

    return (
        "\n\n--- BOOK START ---\n\n" + md_text[:part] +
        "\n\n--- BOOK 1/3 ---\n\n" + md_text[n // 3:n // 3 + part] +
        "\n\n--- BOOK 2/3 ---\n\n" + md_text[2 * n // 3:2 * n // 3 + part] +
        "\n\n--- BOOK END ---\n\n" + md_text[-part:]
    )


def load_qwen(model_name: str, gpu_id: int):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    print(f"Loading model: {model_name}")
    print(f"Using physical GPU: {gpu_id}")
    print("Inside this process it will be visible as cuda:0")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )

    model.eval()

    return tokenizer, model


def extract_json(text: str) -> dict:
    text = text.strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1:
        raise ValueError(f"LLM did not return JSON:\n{text}")

    return json.loads(text[start:end + 1])


def ask_llm_for_rules(md_text: str, tokenizer, model, max_sample_chars: int) -> dict:
    sample = make_book_sample(md_text, max_chars=max_sample_chars)

    prompt = f"""
Ты анализируешь markdown-файл математической книги после MinerU.

Твоя задача — НЕ решать задачи.
Твоя задача — понять оформление книги и вернуть правила парсинга.

Нужно определить:
1. где находятся условия задач;
2. где находятся ответы;
3. где находятся указания;
4. где находятся полные решения;
5. как начинается новая задача;
6. какие заголовки задают контекст: год, тур, класс, вариант, серия, глава;
7. как сопоставлять условие, ответ и решение одной задачи.

Верни ТОЛЬКО валидный JSON.

Формат ответа:

{{
  "problem_sections": ["..."],
  "answer_sections": ["..."],
  "hint_sections": ["..."],
  "solution_sections": ["..."],

  "problem_start_regex": "...",
  "answer_start_regex": "...",
  "solution_start_regex": "...",

  "context_regexes": ["...", "..."],

  "language": "ru",
  "source_type": "olympiad_book",
  "notes": "..."
}}

Правила:
- regex должен быть совместим с Python re;
- problem_start_regex, answer_start_regex, solution_start_regex должны иметь одну capture group с номером задачи;
- если раздела нет, верни пустой список;
- если regex невозможен, верни null;
- не добавляй комментарии вне JSON;
- ориентируйся только на оформление в примере;
- не используй заранее известные названия разделов, найди их сам по sample.

Markdown sample:

{sample}
"""

    messages = [
        {
            "role": "system",
            "content": "Ты точный ассистент для анализа структуры документов и генерации JSON-правил парсинга."
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    try:
        input_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
    except TypeError:
        input_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

    inputs = tokenizer(
        [input_text],
        return_tensors="pt",
        truncation=True,
        max_length=30000
    ).to(model.device)

    print(f"LLM input tokens: {inputs.input_ids.shape[-1]}")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=2048,
            do_sample=False
        )

    generated = outputs[0][inputs.input_ids.shape[-1]:]
    response = tokenizer.decode(generated, skip_special_tokens=True)

    return extract_json(response)


def slice_sections(md_text: str, rules: dict) -> dict:
    all_titles = []

    for kind in [
        "problem_sections",
        "answer_sections",
        "hint_sections",
        "solution_sections"
    ]:
        for title in rules.get(kind, []) or []:
            all_titles.append((kind, title))

    matches = []

    for kind, title in all_titles:
        pattern = re.compile(rf"(?im)^#*\s*{re.escape(title)}\s*$")
        for match in pattern.finditer(md_text):
            matches.append({
                "kind": kind,
                "title": title,
                "start": match.start(),
                "end": match.end()
            })

    matches.sort(key=lambda x: x["start"])

    result = {}

    for i, match in enumerate(matches):
        body_start = match["end"]
        body_end = matches[i + 1]["start"] if i + 1 < len(matches) else len(md_text)
        result[match["kind"]] = normalize(md_text[body_start:body_end])

    return result


def split_items(text: str | None, start_regex: str | None):
    if not text or not start_regex:
        return []

    regex = re.compile(start_regex, re.MULTILINE)
    matches = list(regex.finditer(text))

    items = []

    for i, match in enumerate(matches):
        label = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        content = normalize(text[start:end])

        if len(content) < 5:
            continue

        items.append({
            "label": label,
            "content": content,
            "position": match.start()
        })

    return items


def get_context(text: str, position: int, context_regexes: list[str]) -> str:
    before = text[:position]
    parts = []

    for regex_text in context_regexes or []:
        try:
            matches = list(re.finditer(regex_text, before, re.MULTILINE))
            if matches:
                parts.append(matches[-1].group(1).strip())
        except Exception:
            continue

    return normalize(" | ".join(dict.fromkeys(parts)))


def make_key(context: str, label: str) -> str:
    return normalize(f"{context}::{label}")


def collect_images(statement: str, source_name: str, md_dir: Path, images_root: Path):
    image_paths = IMAGE_RE.findall(statement)

    if not image_paths:
        return []

    target_dir = images_root / source_name
    target_dir.mkdir(parents=True, exist_ok=True)

    saved = []

    for image_path in image_paths:
        src = Path(image_path)

        if not src.is_absolute():
            src = md_dir / src

        if not src.exists():
            continue

        dst = target_dir / src.name

        if not dst.exists():
            shutil.copy2(src, dst)

        saved.append(str(dst))

    return saved


def build_dataset(md_path: Path, output: Path, images_root: Path, rules: dict, overwrite: bool):
    print("Loading markdown...")
    md_text = load_md(md_path)
    source_name = md_path.stem

    print("Slicing sections...")
    sections = slice_sections(md_text, rules)

    problems_text = sections.get("problem_sections")
    answers_text = sections.get("answer_sections")
    solutions_text = sections.get("solution_sections")

    if not problems_text:
        raise RuntimeError("Не найден раздел с условиями. Проверь rules json.")

    print("Splitting items...")
    problems = split_items(problems_text, rules.get("problem_start_regex"))
    answers = split_items(answers_text, rules.get("answer_start_regex"))
    solutions = split_items(solutions_text, rules.get("solution_start_regex"))

    context_regexes = rules.get("context_regexes", [])

    answers_map = {}
    for item in answers:
        context = get_context(answers_text, item["position"], context_regexes)
        answers_map[make_key(context, item["label"])] = item["content"]

    solutions_map = {}
    for item in solutions:
        context = get_context(solutions_text, item["position"], context_regexes)
        solutions_map[make_key(context, item["label"])] = item["content"]

    rows = []

    for item in tqdm(problems, desc="Building dataset"):
        context = get_context(problems_text, item["position"], context_regexes)
        key = make_key(context, item["label"])

        statement = item["content"]
        final_answer = answers_map.get(key)
        solution = solutions_map.get(key)

        diagrams = collect_images(
            statement=statement,
            source_name=source_name,
            md_dir=md_path.parent,
            images_root=images_root
        )

        row = {
            "id": f"{source_name}_{safe_id(key)}",
            "source": md_path.name,
            "year": detect_year(context) or detect_year(source_name),
            "category": None,
            "problem_number": item["label"],
            "language": rules.get("language", "ru"),
            "difficulty": "olympiad",
            "has_diagram": bool(diagrams),
            "diagram_path": diagrams if diagrams else None,
            "problem_statement": statement,
            "official_solution": solution,
            "final_answer": final_answer,
            "answer_type": "proof"
        }

        rows.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)

    mode = "w" if overwrite else "a"

    with output.open(mode, encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    matched_answers = sum(1 for row in rows if row["final_answer"])
    matched_solutions = sum(1 for row in rows if row["official_solution"])
    with_diagrams = sum(1 for row in rows if row["has_diagram"])

    print("\n=== DATASET STATS ===")
    print(f"Problems found: {len(rows)}")
    print(f"Answers found in source: {len(answers)}")
    print(f"Solutions found in source: {len(solutions)}")
    print(f"Answers matched: {matched_answers}")
    print(f"Solutions matched: {matched_solutions}")
    print(f"Problems with diagrams: {with_diagrams}")
    print(f"Saved to: {output}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--md", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--images-root", required=True)

    parser.add_argument("--model", default="Qwen/Qwen3-32B")
    parser.add_argument("--gpu", type=int, required=True)

    parser.add_argument("--rules-out", default=None)
    parser.add_argument("--rules-in", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-sample-chars", type=int, default=50000)

    args = parser.parse_args()

    start_total = time.time()

    md_path = Path(args.md)
    output_path = Path(args.output)
    images_root = Path(args.images_root)

    md_text = load_md(md_path)

    if args.rules_in:
        print(f"Loading existing rules from: {args.rules_in}")
        rules = json.loads(Path(args.rules_in).read_text(encoding="utf-8"))
    else:
        print("Analyzing book structure with Qwen...")
        start = time.time()

        tokenizer, model = load_qwen(args.model, args.gpu)
        rules = ask_llm_for_rules(
            md_text=md_text,
            tokenizer=tokenizer,
            model=model,
            max_sample_chars=args.max_sample_chars
        )

        print(f"Structure analysis done in {time.time() - start:.1f}s")

    print("\n=== PARSING RULES ===")
    print(json.dumps(rules, ensure_ascii=False, indent=2))

    if args.rules_out:
        rules_out = Path(args.rules_out)
        rules_out.parent.mkdir(parents=True, exist_ok=True)
        rules_out.write_text(
            json.dumps(rules, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        print(f"Rules saved to: {rules_out}")

    build_dataset(
        md_path=md_path,
        output=output_path,
        images_root=images_root,
        rules=rules,
        overwrite=args.overwrite
    )

    print(f"\nTotal time: {time.time() - start_total:.1f}s")


if __name__ == "__main__":
    main()