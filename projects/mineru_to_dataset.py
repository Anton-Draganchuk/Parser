import argparse
import json
import re
import shutil
from pathlib import Path


CATEGORY_MAP = {
    "algebra": "algebra",
    "geometry": "geometry",
    "number theory": "number_theory",
    "combinatorics": "combinatorics",
}


PROBLEM_RE = re.compile(
    r"(?m)^([A-Z])(\d+)\.\s+"
)


CATEGORY_RE = re.compile(
    r"(?m)^#\s+(.+?)\s*$"
)


IMAGE_RE = re.compile(
    r"!\[.*?\]\((.*?)\)"
)


def normalize_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def get_source_name(md_path: Path) -> str:
    return md_path.stem


def detect_year(source_name: str) -> int | None:
    match = re.search(r"(19|20)\d{2}", source_name)
    return int(match.group(0)) if match else None


def extract_categories(md_text: str):
    matches = list(CATEGORY_RE.finditer(md_text))
    sections = []

    for i, match in enumerate(matches):
        raw_category = match.group(1).strip()
        category_key = raw_category.lower()

        category = CATEGORY_MAP.get(category_key)

        if category is None:
            continue

        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md_text)

        sections.append(
            {
                "raw_category": raw_category,
                "category": category,
                "text": md_text[start:end].strip(),
            }
        )

    return sections


def split_problems(section_text: str):
    matches = list(PROBLEM_RE.finditer(section_text))
    problems = []

    for i, match in enumerate(matches):
        letter = match.group(1)
        number = match.group(2)
        problem_number = f"{letter}{number}"

        content_start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(section_text)

        content = section_text[content_start:end].strip()

        problems.append(
            {
                "problem_number": problem_number,
                "content": normalize_text(content),
            }
        )

    return problems


def remove_country_from_statement(text: str) -> str:
    """
    Удаляет строку вида:
    (Ukraine)
    (Malaysia)
    (Netherlands)

    Страна не сохраняется в датасет.
    """

    text = re.sub(
        r"\n\s*\(([A-Za-zА-Яа-яЁё\s\-]+)\)\s*(?=\n|$)",
        "\n",
        text,
    )

    return normalize_text(text)


def extract_final_answer(solution: str | None):
    if not solution:
        return None

    patterns = [
        r"(?im)^\s*Answer\s*:\s*(.+?)(?=\n\s*Solution|\n\s*Proof|\Z)",
        r"(?im)^\s*Ответ\s*:\s*(.+?)(?=\n\s*Решение|\n\s*Доказательство|\Z)",
        r"(?im)^\s*The answer is\s*(.+?)(?:\.|\n|$)",
    ]

    for pattern in patterns:
        match = re.search(pattern, solution, flags=re.DOTALL)
        if match:
            return normalize_text(match.group(1))

    return None


def split_statement_solution(text: str):
    """
    Делит блок задачи на:
    - problem_statement
    - official_solution
    - final_answer

    Поддерживает формат:
    A1. <condition>
    (Ukraine)

    Answer: ...
    Solution 1. ...
    Solution 2. ...
    """

    text = normalize_text(text)

    split_patterns = [
        r"(?im)^\s*Answer\s*:",
        r"(?im)^\s*Solution\s*\d*\s*\.",
        r"(?im)^\s*Solution\s*\d*\s*:",
        r"(?im)^\s*Official Solution\s*\.?",
        r"(?im)^\s*Proof\s*\.?",
        r"(?im)^\s*Решение\s*\.?",
        r"(?im)^\s*Ответ\s*:",
        r"(?im)^\s*Доказательство\s*\.?",
    ]

    first_match = None

    for pattern in split_patterns:
        match = re.search(pattern, text)
        if match and (first_match is None or match.start() < first_match.start()):
            first_match = match

    if first_match:
        statement = text[:first_match.start()]
        solution = text[first_match.start():]
    else:
        statement = text
        solution = None

    statement = remove_country_from_statement(statement)
    solution = normalize_text(solution) if solution else None
    final_answer = extract_final_answer(solution)

    return statement, solution, final_answer


def collect_diagrams(text: str, source_name: str, mineru_dir: Path, images_root: Path):
    image_paths = IMAGE_RE.findall(text)

    if not image_paths:
        return []

    target_dir = images_root / source_name
    target_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []

    for img_path in image_paths:
        raw_path = Path(img_path)

        if raw_path.is_absolute():
            src_path = raw_path
        else:
            src_path = mineru_dir / raw_path

        if not src_path.exists():
            continue

        target_path = target_dir / src_path.name

        if not target_path.exists():
            shutil.copy2(src_path, target_path)

        saved_paths.append(str(target_path))

    return saved_paths


def build_dataset(md_path: Path, output_jsonl: Path, images_root: Path):
    md_text = md_path.read_text(encoding="utf-8")

    source_name = get_source_name(md_path)
    year = detect_year(source_name)
    mineru_dir = md_path.parent

    sections = extract_categories(md_text)

    samples = []

    for section in sections:
        category = section["category"]
        problems = split_problems(section["text"])

        for problem in problems:
            problem_number = problem["problem_number"]
            raw_content = problem["content"]

            statement, solution, final_answer = split_statement_solution(raw_content)

            diagrams = collect_diagrams(
                statement,
                source_name=source_name,
                mineru_dir=mineru_dir,
                images_root=images_root,
            )

            sample = {
                "id": f"{source_name}_{problem_number}",
                "source": md_path.name,
                "year": year,
                "category": category,
                "problem_number": problem_number,
                "language": "en",
                "difficulty": "olympiad",
                "has_diagram": len(diagrams) > 0,
                "diagram_path": diagrams if diagrams else None,
                "problem_statement": statement,
                "official_solution": solution,
                "final_answer": final_answer,
                "answer_type": "proof",
            }

            samples.append(sample)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with output_jsonl.open("a", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"Saved {len(samples)} problems to {output_jsonl}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--md",
        required=True,
        help="Path to MinerU markdown file",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Path to output dataset.jsonl",
    )

    parser.add_argument(
        "--images-root",
        required=True,
        help="Path to dataset/images directory",
    )

    args = parser.parse_args()

    build_dataset(
        md_path=Path(args.md),
        output_jsonl=Path(args.output),
        images_root=Path(args.images_root),
    )


if __name__ == "__main__":
    main()