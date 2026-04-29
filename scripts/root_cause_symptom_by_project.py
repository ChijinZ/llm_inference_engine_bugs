#!/usr/bin/env python3
"""
Per-project root-cause (location layer proxy) distribution and its relationship with symptom.

This is the "split by project" counterpart of scripts/root_cause_symptom_analysis.py.

Inputs:
- data/final_bug_results_with_root_cause_completed_symptom.json

Outputs:
- reports/root_cause_symptom_by_project.md

Scope / filters:
- status == fixed AND pr_status == Merged
- symptom != Feature Request
- has non-empty root_causes

Weighting:
- each bug contributes total weight 1 split equally across its root causes.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent.parent


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_div(n: float, d: float) -> float:
    return n / d if d else 0.0


def to_markdown_table(rows: List[Dict[str, Any]], columns: List[str]) -> str:
    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.4f}".rstrip("0").rstrip(".")
        return str(v)

    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = "\n".join("| " + " | ".join(fmt(r.get(c, "")) for c in columns) + " |" for r in rows)
    return "\n".join([header, sep, body])


LAYER_ORDER = [
    "Scheduler/Runtime",
    "Operators/Backend",
    "Hardware Adaptation",
    "Config/Entrypoint",
    "Compiler/Optimization",
    "Build/Release",
    "Tests/Bench",
    "Docs",
    "Other",
]


def extract_owner_repo(url: str) -> str:
    try:
        parsed = urlparse(url)
        if parsed.hostname not in {"github.com", "www.github.com"}:
            return "unknown/unknown"
        parts = parsed.path.strip("/").split("/")
        if len(parts) >= 2:
            return f"{parts[0]}/{parts[1]}"
    except Exception:
        pass
    return "unknown/unknown"


PROJECT_DISPLAY = {
    "ggml-org/llama.cpp": "llama.cpp",
    "ggerganov/llama.cpp": "llama.cpp",
    "vllm-project/vllm": "vllm",
    "microsoft/DeepSpeed": "DeepSpeed",
    "deepspeedai/DeepSpeed": "DeepSpeed",
    "mlc-ai/mlc-llm": "mlc-llm",
    "NVIDIA/TensorRT-LLM": "TensorRT-LLM",
    "huggingface/text-generation-inference": "TGI",
}


def normalize_project(owner_repo: str) -> str:
    if owner_repo in PROJECT_DISPLAY:
        return PROJECT_DISPLAY[owner_repo]
    for k, v in PROJECT_DISPLAY.items():
        if owner_repo.lower() == k.lower():
            return v
    return owner_repo


def layer_from_path(file_path: str, function: str = "") -> str:
    p = (file_path or "").lstrip("./")
    low = p.lower()
    fname = Path(p).name.lower()
    fn = (function or "").lower()

    if low.startswith("docs/") or fname in {"readme.md", "readme.rst", "contributing.md"} or fname.endswith(".md"):
        return "Docs"

    if low.startswith("tests/") or low.startswith("test/") or "/tests/" in low or "/test/" in low:
        return "Tests/Bench"
    if fname.startswith("test_") or fname.endswith("_test.py") or fname.endswith("_test.cc") or fname.endswith("_test.cpp"):
        return "Tests/Bench"
    if "benchmark" in low or low.startswith("bench") or "/bench" in low:
        return "Tests/Bench"

    if low.startswith(".github/") or "/.github/" in low:
        return "Build/Release"
    if fname in {"cmakelists.txt", "makefile", "dockerfile", "setup.py", "pyproject.toml"}:
        return "Build/Release"
    if fname.endswith(".nix") or fname in {"flake.nix"}:
        return "Build/Release"

    if "entrypoints" in low or "api_server" in low or "/server" in low or "openai" in low:
        return "Config/Entrypoint"
    if "config" in low and low.endswith((".py", ".yaml", ".yml", ".json", ".toml")):
        return "Config/Entrypoint"
    if "arg" in low and low.endswith(".py"):
        return "Config/Entrypoint"

    hardware_kw = ["cuda", "cudnn", "hip", "rocm", "vulkan", "metal", "tensorrt", "xpu", "hpu", "neuron", "opencl"]
    if any(k in low for k in hardware_kw) or any(k in fn for k in hardware_kw):
        return "Hardware Adaptation"

    compiler_kw = ["triton", "cutlass", "tvm", "xla", "compiler", "jit", "kernel", "codegen", "fusion", "inductor"]
    if any(k in low for k in compiler_kw) or any(k in fn for k in compiler_kw):
        return "Compiler/Optimization"

    runtime_kw = ["scheduler", "engine", "runtime", "worker", "executor", "parallel", "shard", "pipeline", "ray"]
    if any(k in low for k in runtime_kw) or any(k in fn for k in runtime_kw):
        return "Scheduler/Runtime"

    if low.startswith("ggml/") or low.startswith("src/") or "/csrc/" in low:
        return "Operators/Backend"
    if low.endswith((".cu", ".cuh", ".c", ".cc", ".cpp", ".h", ".hpp", ".m", ".mm")):
        return "Operators/Backend"

    if low.endswith(".py"):
        return "Scheduler/Runtime"

    return "Other"


def chi2_and_cramers_v(table: List[List[float]]) -> Tuple[float, float]:
    r = len(table)
    c = len(table[0]) if r else 0
    total = sum(sum(row) for row in table)
    if r < 2 or c < 2 or total <= 0:
        return 0.0, 0.0
    row_sums = [sum(row) for row in table]
    col_sums = [sum(table[i][j] for i in range(r)) for j in range(c)]
    chi2 = 0.0
    for i in range(r):
        for j in range(c):
            expected = row_sums[i] * col_sums[j] / total if total else 0.0
            if expected > 0:
                chi2 += (table[i][j] - expected) ** 2 / expected
    k = min(r - 1, c - 1)
    v = math.sqrt(chi2 / (total * k)) if k > 0 else 0.0
    return chi2, v


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze root-cause vs symptom by project")
    parser.add_argument(
        "--input-file",
        default=str(ROOT / "data" / "final_bug_results_with_root_cause_completed_symptom.json"),
        help="Path to symptom-labeled bug dataset JSON",
    )
    parser.add_argument(
        "--output-file",
        default=str(ROOT / "reports" / "root_cause_symptom_by_project.md"),
        help="Path to output markdown report",
    )
    args = parser.parse_args()

    in_path = Path(args.input_file)
    data: Dict[str, Any] = read_json(in_path)

    # project -> layer weight
    proj_layer = defaultdict(Counter)
    proj_symptom = defaultdict(Counter)           # project -> symptom bug count
    proj_layer_by_symptom = defaultdict(lambda: defaultdict(Counter))  # project -> symptom -> layer -> weight
    proj_included = Counter()

    total_records = 0
    included = 0

    for url, bug in data.items():
        total_records += 1
        if not (bug.get("status") == "fixed" and bug.get("pr_status") == "Merged"):
            continue
        if bug.get("is_bug_related") is not True:
            continue
        symptom = bug.get("symptom")
        if not symptom or symptom == "Feature Request":
            continue
        root_causes = bug.get("root_causes") or []
        if not isinstance(root_causes, list) or len(root_causes) == 0:
            continue

        proj = normalize_project(extract_owner_repo(url))
        proj_included[proj] += 1
        included += 1
        proj_symptom[proj][symptom] += 1

        w_each = 1.0 / len(root_causes)
        for rc in root_causes:
            if not isinstance(rc, dict):
                continue
            fp = rc.get("file", "") or ""
            fn = rc.get("function", "") or ""
            layer = layer_from_path(fp, fn)
            proj_layer[proj][layer] += w_each
            proj_layer_by_symptom[proj][symptom][layer] += w_each

    ensure_dir(ROOT / "reports")
    out_path = Path(args.output_file)
    ensure_dir(out_path.parent)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report: List[str] = []
    report.append("# 按项目划分的根因层次分布及其与外显表现的联系")
    report.append("")
    report.append(f"- 生成时间：{now}")
    report.append(f"- 输入：`data/final_bug_results_with_root_cause_completed_symptom.json`")
    report.append("")
    report.append("口径：fixed+merged 且具备 symptom+root_causes，并排除 Feature Request；每个 bug 对 root_causes 均分计权。")
    report.append("")
    report.append(f"- 总记录数：**{total_records:,}**；纳入统计：**{included:,}**")
    report.append("")

    # Project summary table
    proj_rows = []
    for proj, n in proj_included.most_common():
        proj_rows.append({"project": proj, "included_bugs": n, "top_layer": proj_layer[proj].most_common(1)[0][0]})
    report.append("## 0) 项目概览")
    report.append("")
    report.append(to_markdown_table(proj_rows, ["project", "included_bugs", "top_layer"]))
    report.append("")

    # Per project sections
    for proj, n in proj_included.most_common():
        report.append(f"## {proj}")
        report.append("")
        report.append(f"- 纳入统计 bug 数：**{n:,}**")
        report.append("")

        # Layer distribution
        lw = proj_layer[proj]
        total_w = sum(lw.values()) or 1.0
        rows = []
        for layer in LAYER_ORDER:
            if layer in lw:
                rows.append({"layer": layer, "weighted_share": lw[layer] / total_w, "weighted_sum": float(lw[layer])})
        for layer, w in lw.items():
            if layer not in LAYER_ORDER:
                rows.append({"layer": layer, "weighted_share": w / total_w, "weighted_sum": float(w)})
        rows.sort(key=lambda r: r["weighted_sum"], reverse=True)

        report.append("### 1) 根因层次分布（该项目）")
        report.append("")
        report.append(to_markdown_table(rows, ["layer", "weighted_share", "weighted_sum"]))
        report.append("")

        # Association strength + top lift patterns (within project)
        symptoms = [s for s, _ in proj_symptom[proj].most_common()]
        layers = [r["layer"] for r in rows]
        table = []
        for s in symptoms:
            table.append([float(proj_layer_by_symptom[proj][s].get(layer, 0.0)) for layer in layers])
        chi2, v = chi2_and_cramers_v(table)
        report.append("### 2) 根因层次与 symptom 的关联强度（该项目）")
        report.append("")
        report.append(f"- Cramer's V：**{v:.3f}**（chi-square={chi2:.1f}）")
        report.append("")

        base = {layer: safe_div(lw[layer], total_w) for layer in layers}
        lift_rows = []
        for s in symptoms:
            s_total_w = sum(proj_layer_by_symptom[proj][s].values()) or 0.0
            if s_total_w <= 0:
                continue
            for layer in layers:
                p_ls = safe_div(proj_layer_by_symptom[proj][s].get(layer, 0.0), s_total_w)
                p_l = base.get(layer, 0.0)
                lift = safe_div(p_ls, p_l) if p_l > 0 else 0.0
                lift_rows.append(
                    {
                        "symptom": s,
                        "layer": layer,
                        "lift": lift,
                        "symptom_bug_count": int(proj_symptom[proj][s]),
                    }
                )
        lift_rows.sort(key=lambda r: r["lift"], reverse=True)
        top = [r for r in lift_rows if r["symptom_bug_count"] >= 30 and r["lift"] >= 1.25][:12]
        report.append("### 3) 该项目内最强的层次偏好（lift>=1.25，symptom样本>=30，Top 12）")
        report.append("")
        if top:
            report.append(to_markdown_table(top, ["symptom", "layer", "lift", "symptom_bug_count"]))
        else:
            report.append("（该项目内未找到满足阈值的显著偏好；可降低阈值。）")
        report.append("")

    out_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


