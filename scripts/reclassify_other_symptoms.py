import argparse
import re
from pathlib import Path


def classify_other(content: str) -> str | None:
    insufficient_pattern = re.compile(
        r"(insufficient|no\s+concrete|need\s+more\s+details|needs\s+more\s+details|"
        r"provide\s+more\s+details|provide\s+concrete|provide\s+explicit|unclear|"
        r"lacks\s+concrete|classification_error|no\s+specific\s+symptom|"
        r"no\s+concrete\s+symptom|please\s+provide|not\s+enough\s+details)",
        flags=re.IGNORECASE,
    )

    docs_pattern = re.compile(
        r"(\bdocs?\b|documentation|readme|mkdocs|markdown|sidebar|tutorial|"
        r"link|links|url|urls|typo|spelling|toc)",
        flags=re.IGNORECASE,
    )

    mi_pattern = re.compile(
        r"(maintenance|infra|\bci\b|docker|dependency|launcher|logging|environment|"
        r"workflow|pipeline|test\s*config)",
        flags=re.IGNORECASE,
    )

    if docs_pattern.search(content):
        return "Maintenance&Infrastructure [docs]"
    if mi_pattern.search(content):
        return "Maintenance&Infrastructure"
    if insufficient_pattern.search(content):
        return "Insufficient Information"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Reclassify symptom values starting with 'other:'")
    parser.add_argument("--input", required=True, help="Path to JSON file")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"File not found: {input_path}")

    with input_path.open("r", encoding="utf-8-sig") as f:
        lines = f.readlines()

    symptom_line_re = re.compile(r'^(\s*"symptom"\s*:\s*)"other:\s*(.*?)"(\s*,\s*)?$')

    stats = {
        "other_before": 0,
        "mapped_maintenance_infra": 0,
        "mapped_maintenance_infra_docs": 0,
        "mapped_insufficient": 0,
        "untouched_other": 0,
    }

    for idx, line in enumerate(lines):
        m = symptom_line_re.match(line.rstrip("\r\n"))
        if not m:
            continue

        stats["other_before"] += 1
        prefix, content, suffix = m.group(1), m.group(2), (m.group(3) or "")
        new_symptom = classify_other(content.strip())

        if new_symptom is None:
            stats["untouched_other"] += 1
            continue

        if new_symptom == "Insufficient Information":
            stats["mapped_insufficient"] += 1
        elif new_symptom == "Maintenance&Infrastructure [docs]":
            stats["mapped_maintenance_infra_docs"] += 1
        else:
            stats["mapped_maintenance_infra"] += 1

        newline = "\n"
        if line.endswith("\r\n"):
            newline = "\r\n"
        lines[idx] = f'{prefix}"{new_symptom}"{suffix}{newline}'

    with input_path.open("w", encoding="utf-8") as f:
        f.writelines(lines)

    full_text = "".join(lines)
    stats["other_after"] = len(re.findall(r'"symptom"\s*:\s*"other:', full_text, flags=re.IGNORECASE))
    stats["final_maintenance_infra"] = len(re.findall(r'"symptom"\s*:\s*"Maintenance&Infrastructure"', full_text))
    stats["final_maintenance_infra_docs"] = len(re.findall(r'"symptom"\s*:\s*"Maintenance&Infrastructure \[docs\]"', full_text))
    stats["final_insufficient"] = len(re.findall(r'"symptom"\s*:\s*"Insufficient Information"', full_text))

    for k, v in stats.items():
        print(f"{k}={v}")


if __name__ == "__main__":
    main()
