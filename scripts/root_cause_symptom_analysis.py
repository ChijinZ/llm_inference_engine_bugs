#!/usr/bin/env python3
"""
Root-cause *location* distribution and its relationship with symptom labels.

Why "location"?
- This repo's `root_causes` are extracted as (file, function) from PR diffs.
- We therefore build an *engineering proxy taxonomy* based on file paths and
  keywords to approximate layers like: operator/backend, scheduler/runtime,
  compiler/optimization, hardware adapter, config/entrypoints, build/release, tests, docs.

Inputs:
- data/final_bug_results_with_root_cause_completed_symptom.json

Outputs:
- reports/root_cause_symptom_analysis.md

Metrics:
- Root-layer distribution (bug-weighted; each bug contributes 1 split across its root causes)
- Contingency table: layer x symptom
- Association: lift = P(layer|symptom)/P(layer)
- Cramer's V (effect size) for overall association

No external deps (no scipy); we report effect size and lifts (no p-values).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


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
    "Operators/Backend",
    "Hardware Adaptation",
    "Scheduler/Runtime",
    "Compiler/Optimization",
    "Config/Entrypoint",
    "Build/Release",
    "Tests/Bench",
    "Docs",
    "Other",
]


def layer_from_path(file_path: str, function: str = "") -> str:
    p = (file_path or "").lstrip("./")
    low = p.lower()
    fname = Path(p).name.lower()
    fn = (function or "").lower()

    # Docs first
    if low.startswith("docs/") or fname in {"readme.md", "readme.rst", "contributing.md"} or fname.endswith(".md"):
        return "Docs"

    # Tests / benchmarks
    if low.startswith("tests/") or low.startswith("test/") or "/tests/" in low or "/test/" in low:
        return "Tests/Bench"
    if fname.startswith("test_") or fname.endswith("_test.py") or fname.endswith("_test.cc") or fname.endswith("_test.cpp"):
        return "Tests/Bench"
    if "benchmark" in low or low.startswith("bench") or "/bench" in low:
        return "Tests/Bench"

    # Build / release / packaging
    if low.startswith(".github/") or "/.github/" in low:
        return "Build/Release"
    if fname in {"cmakelists.txt", "makefile", "dockerfile", "setup.py", "pyproject.toml"}:
        return "Build/Release"
    if fname.endswith(".nix") or fname in {"flake.nix"}:
        return "Build/Release"

    # Config / entrypoints / server
    if "entrypoints" in low or "api_server" in low or "/server" in low or "openai" in low:
        return "Config/Entrypoint"
    if "config" in low and low.endswith((".py", ".yaml", ".yml", ".json", ".toml")):
        return "Config/Entrypoint"
    if "arg" in low and low.endswith(".py"):
        return "Config/Entrypoint"

    # Hardware adaptation (backend-specific + device APIs)
    hardware_kw = ["cuda", "cudnn", "hip", "rocm", "vulkan", "metal", "tensorrt", "xpu", "hpu", "neuron", "opencl"]
    if any(k in low for k in hardware_kw) or any(k in fn for k in hardware_kw):
        return "Hardware Adaptation"

    # Compiler / optimization stack
    compiler_kw = ["triton", "cutlass", "tvm", "xla", "compiler", "jit", "kernel", "codegen", "fusion", "inductor"]
    if any(k in low for k in compiler_kw) or any(k in fn for k in compiler_kw):
        return "Compiler/Optimization"

    # Scheduler / runtime (request scheduling, engine loop, distributed runtime)
    runtime_kw = ["scheduler", "engine", "runtime", "worker", "executor", "parallel", "shard", "pipeline", "ray"]
    if any(k in low for k in runtime_kw) or any(k in fn for k in runtime_kw):
        return "Scheduler/Runtime"

    # Operators / backend core compute code
    if low.startswith("ggml/") or low.startswith("src/") or "/csrc/" in low:
        return "Operators/Backend"
    if low.endswith((".cu", ".cuh", ".c", ".cc", ".cpp", ".h", ".hpp", ".m", ".mm")):
        return "Operators/Backend"

    # Python core modules that are still part of runtime/engine might have been caught above.
    if low.endswith(".py"):
        return "Scheduler/Runtime"

    return "Other"


def chi2_and_cramers_v(table: List[List[float]]) -> Tuple[float, float]:
    """
    table: r x c non-negative counts (can be fractional).
    Returns (chi2, cramers_v).
    """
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
    # Cramer's V
    k = min(r - 1, c - 1)
    v = math.sqrt(chi2 / (total * k)) if k > 0 else 0.0
    return chi2, v


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze root-cause vs symptom relationships")
    parser.add_argument(
        "--input-file",
        default=str(ROOT / "data" / "final_bug_results_with_root_cause_completed_symptom.json"),
        help="Path to symptom-labeled bug dataset JSON",
    )
    parser.add_argument(
        "--output-file",
        default=str(ROOT / "reports" / "root_cause_symptom_analysis.md"),
        help="Path to output markdown report",
    )
    args = parser.parse_args()

    in_path = Path(args.input_file)
    data: Dict[str, Any] = read_json(in_path)

    # Collect per-bug layer weights (split by number of root causes)
    layer_weight = Counter()
    symptom_total = Counter()
    layer_by_symptom = defaultdict(Counter)  # symptom -> layer -> weight

    total_records = 0
    included_records = 0
    skipped_no_root = 0
    skipped_no_symptom = 0
    skipped_feature_request = 0
    skipped_not_bug_related = 0
    skipped_not_fixed_merged = 0

    for url, bug in data.items():
        total_records += 1

        # Focus on "defects with actionable localization": fixed + merged PRs.
        # This matches where root_cause extraction is most reliable in this repo.
        if not (bug.get("status") == "fixed" and bug.get("pr_status") == "Merged"):
            skipped_not_fixed_merged += 1
            continue

        # Align with the repo's "bug-related" filtering used in chart criteria.
        # Without this, we'd include entries that are fixed+merged but not classified as bug-related.
        if bug.get("is_bug_related") is not True:
            skipped_not_bug_related += 1
            continue

        symptom = bug.get("symptom")
        if not symptom:
            skipped_no_symptom += 1
            continue
        if symptom == "Feature Request":
            skipped_feature_request += 1
            continue

        root_causes = bug.get("root_causes") or []
        if not isinstance(root_causes, list) or len(root_causes) == 0:
            skipped_no_root += 1
            continue

        included_records += 1
        symptom_total[symptom] += 1

        # Each bug contributes 1.0 split across its root causes (max 3 usually)
        w_each = 1.0 / len(root_causes)
        for rc in root_causes:
            if not isinstance(rc, dict):
                continue
            fp = rc.get("file", "") or ""
            fn = rc.get("function", "") or ""
            layer = layer_from_path(fp, fn)
            layer_weight[layer] += w_each
            layer_by_symptom[symptom][layer] += w_each

    total_weight = sum(layer_weight.values()) or 1.0
    layer_dist_rows = []
    for layer in LAYER_ORDER:
        if layer in layer_weight:
            layer_dist_rows.append(
                {
                    "layer": layer,
                    "weighted_bug_share": layer_weight[layer] / total_weight,
                    "weighted_bug_sum": float(layer_weight[layer]),
                }
            )
    # append any unseen layers (shouldn't happen)
    for layer, w in layer_weight.items():
        if layer not in LAYER_ORDER:
            layer_dist_rows.append(
                {"layer": layer, "weighted_bug_share": w / total_weight, "weighted_bug_sum": float(w)}
            )
    layer_dist_rows.sort(key=lambda r: r["weighted_bug_sum"], reverse=True)

    # Build contingency table (symptom x layer) for association
    symptoms = [s for s, _ in symptom_total.most_common()]
    layers = [r["layer"] for r in layer_dist_rows]
    table = []
    for s in symptoms:
        row = []
        for layer in layers:
            row.append(float(layer_by_symptom[s].get(layer, 0.0)))
        table.append(row)
    chi2, v = chi2_and_cramers_v(table)

    # Lift: for each symptom, top associated layers by lift
    # P(layer|symptom) / P(layer)
    layer_base = {layer: safe_div(layer_weight[layer], total_weight) for layer in layers}
    lift_rows = []
    for s in symptoms:
        s_total_w = sum(layer_by_symptom[s].values()) or 0.0  # should be ~ number of bugs with that symptom
        if s_total_w <= 0:
            continue
        for layer in layers:
            p_ls = safe_div(layer_by_symptom[s].get(layer, 0.0), s_total_w)
            p_l = layer_base.get(layer, 0.0)
            lift = safe_div(p_ls, p_l) if p_l > 0 else 0.0
            lift_rows.append(
                {
                    "symptom": s,
                    "layer": layer,
                    "lift": lift,
                    "p_layer_given_symptom": p_ls,
                    "p_layer_base": p_l,
                    "symptom_bug_count": int(symptom_total[s]),
                }
            )
    lift_rows.sort(key=lambda r: r["lift"], reverse=True)

    # Keep only meaningful: symptom count >= 50 and lift >= 1.25, top 30
    top_assoc = [r for r in lift_rows if r["symptom_bug_count"] >= 50 and r["lift"] >= 1.25][:30]

    # Also, for each layer, what symptoms dominate?
    layer_symptom_rows = []
    for layer in layers:
        total_l = sum(layer_by_symptom[s].get(layer, 0.0) for s in symptoms) or 1.0
        top_syms = sorted(
            ((s, layer_by_symptom[s].get(layer, 0.0)) for s in symptoms),
            key=lambda t: t[1],
            reverse=True,
        )[:5]
        layer_symptom_rows.append(
            {
                "layer": layer,
                "top_symptoms": "; ".join([f"{s}({w:.0f})" for s, w in top_syms if w > 0]),
                "layer_weight_sum": float(sum(layer_by_symptom[s].get(layer, 0.0) for s in symptoms)),
            }
        )
    layer_symptom_rows.sort(key=lambda r: r["layer_weight_sum"], reverse=True)

    # Write report
    ensure_dir(ROOT / "reports")
    out_path = Path(args.output_file)
    ensure_dir(out_path.parent)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report: List[str] = []
    report.append("# 缺陷根因分布规律及其与外显表现的联系（基于实验数据）")
    report.append("")
    report.append(f"- 生成时间：{now}")
    report.append(f"- 输入：`data/final_bug_results_with_root_cause_completed_symptom.json`")
    report.append("")
    report.append("## 分析口径与动机")
    report.append("")
    report.append("推理引擎实现跨越算子/后端、调度运行时、编译优化、硬件适配、配置入口与构建发布等多个层次。")
    report.append("本仓库的 `root_causes` 以 (file, function) 形式给出，因此我们用**路径/关键词规则**将其映射到工程层次（代理taxonomy），以便回答：")
    report.append("- 根因位置分布是否存在规律？不同层次占比如何？")
    report.append("- 根因位置与外显表现（symptom）之间是否存在联系？哪些层次更“偏向”某类 symptom？")
    report.append("")
    report.append("## 1) 根因位置（层次）分布规律")
    report.append("")
    report.append(f"- 总记录数：**{total_records:,}**")
    report.append(f"- 参与统计（fixed+merged 且具备 symptom+root_causes，并排除 Feature Request）：**{included_records:,}**")
    report.append(
        f"- 跳过：非 fixed+merged **{skipped_not_fixed_merged:,}**；非 bug-related **{skipped_not_bug_related:,}**；"
        f"缺失 symptom **{skipped_no_symptom:,}**；Feature Request **{skipped_feature_request:,}**；缺失 root_causes **{skipped_no_root:,}**"
    )
    report.append("")
    report.append("说明：每个 bug 对其 root_causes 做均分（例如 2 个 root cause，则每个记 0.5），保证每个 bug 总权重为 1。")
    report.append("")
    report.append(to_markdown_table(layer_dist_rows, ["layer", "weighted_bug_share", "weighted_bug_sum"]))
    report.append("")
    report.append("## 2) 根因位置与外显表现（symptom）的联系")
    report.append("")
    report.append("我们构建了 `层次 × symptom` 的列联表，并计算 Cramer's V 作为整体关联强度（0=无关联，1=强关联）。")
    report.append(f"- chi-square：{chi2:.2f}")
    report.append(f"- Cramer's V：**{v:.3f}**")
    report.append("")
    report.append("### 2.1 最强的“层次偏好”关联（lift >= 1.25，symptom 样本 >= 50）")
    report.append("")
    report.append(r"lift 定义为 \(\\text{lift}=P(\\text{layer}\\mid \\text{symptom}) / P(\\text{layer})\\)。lift>1 表示该 symptom 更偏向该层次。")
    report.append("")
    if top_assoc:
        report.append(to_markdown_table(top_assoc, ["symptom", "layer", "lift", "p_layer_given_symptom", "p_layer_base", "symptom_bug_count"]))
    else:
        report.append("（未找到满足阈值的显著关联；可以降低阈值或增加样本口径。）")
    report.append("")
    report.append("### 2.2 各层次最常见的 symptom（Top 5）")
    report.append("")
    report.append(to_markdown_table(layer_symptom_rows, ["layer", "layer_weight_sum", "top_symptoms"]))
    report.append("")
    report.append("## 3) 解释与脆弱环节（如何使用这些结论）")
    report.append("")
    report.append("- 若某一层次在总体分布中占比高：说明该层次是**全局脆弱面**，适合优先投入回归、代码审查、以及可观测性建设。")
    report.append("- 若某层次对某 symptom 的 lift 显著>1：说明该 symptom 的定位可以优先从该层次入手（例如性能异常优先看调度/运行时与硬件适配路径）。")
    report.append("- 该分析基于路径规则的代理taxonomy，适合宏观规律与优先级，不等同于人工语义根因分类；如需更精细可将规则替换为“模块ownership表”。")

    out_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


