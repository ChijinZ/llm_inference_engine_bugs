#!/usr/bin/env python3
"""
File-centric findings mined from this project's experimental dataset.

Focus:
- Global hotspot files (weighted by alpha=0.8)
- Hotspot concentration (Pareto shares, Gini)
- Heuristic file-category breakdown (build/config/core/tests/docs/ci/...)
- Cross-project shared hotspots (same relative file paths across repos)
- Symptom -> file association (using per-issue file weights + symptom labels)

Inputs:
- data/bug_file_distribution_weighted_alpha0.8.json
- data/bug_file_distribution_weighted_alpha0.8_by_project.json
- data/bug_file_weights_per_issue_alpha0.8.json
- data/filtered_bugs_with_diffs.json   (for url -> symptom mapping; 8847 bugs)

Output:
- reports/file_hotspot_findings.md
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


ROOT = Path(__file__).resolve().parent.parent


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_div(n: float, d: float) -> float:
    return n / d if d else 0.0


def gini(values: List[float]) -> float:
    xs = [v for v in values if v >= 0]
    if not xs:
        return 0.0
    xs.sort()
    n = len(xs)
    s = sum(xs)
    if s == 0:
        return 0.0
    num = 0.0
    for i, x in enumerate(xs, 1):
        num += i * x
    return (2 * num) / (n * s) - (n + 1) / n


def cumulative_share(sorted_desc: List[float], k: int) -> float:
    total = sum(sorted_desc)
    if total <= 0:
        return 0.0
    return sum(sorted_desc[:k]) / total


def top_level_dir(path: str) -> str:
    path = (path or "")
    if path.startswith("./"):
        path = path[2:]
    if "/" not in path:
        return "(root)"
    return path.split("/", 1)[0] or "(root)"


def ext(path: str) -> str:
    p = Path(path)
    return p.suffix.lower() if p.suffix else "(no_ext)"


def categorize_file(path: str) -> str:
    p = (path or "")
    if p.startswith("./"):
        p = p[2:]
    p = p.lower()
    name = Path(p).name
    e = ext(p)

    # High-priority buckets first
    if p.startswith(".github/") or "workflows/" in p or "ci/" in p:
        return "ci_cd"
    if p.startswith("docs/") or name in {"readme.md", "readme.rst"} or e in {".md", ".rst"}:
        return "docs"
    if p.startswith("tests/") or p.startswith("test/") or "tests/" in p:
        return "tests"

    # Build / packaging / install
    if name in {"cmakelists.txt", "makefile", "meson.build", "pyproject.toml", "setup.py"}:
        return "build_packaging"
    if e in {".cmake", ".mk"} or "cmake/" in p or "build/" in p:
        return "build_packaging"

    # Examples / demos / benchmarks
    if p.startswith("examples/") or "benchmark" in p:
        return "examples_bench"

    # Tooling scripts
    if p.startswith("scripts/") or p.startswith("tools/") or p.endswith(".sh"):
        return "tooling"

    # Config / args / entrypoints (heuristic)
    if "config" in p or "arg" in p or "flags" in p or "entrypoints" in p:
        return "config_interface"

    # Language buckets
    if e in {".py"}:
        return "python_core"
    if e in {".c", ".cc", ".cpp", ".cxx", ".cu", ".h", ".hpp", ".hh", ".m", ".mm"}:
        return "cpp_cuda_core"

    return "other"


def to_markdown_table(rows: List[Dict[str, Any]], columns: List[str]) -> str:
    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.4f}".rstrip("0").rstrip(".")
        return str(v)

    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = "\n".join("| " + " | ".join(fmt(r.get(c, "")) for c in columns) + " |" for r in rows)
    return "\n".join([header, sep, body])


def main() -> int:
    global_dist = read_json(ROOT / "data" / "bug_file_distribution_weighted_alpha0.8.json")
    by_project = read_json(ROOT / "data" / "bug_file_distribution_weighted_alpha0.8_by_project.json")
    per_issue = read_json(ROOT / "data" / "bug_file_weights_per_issue_alpha0.8.json")
    with_diffs = read_json(ROOT / "data" / "filtered_bugs_with_diffs.json")

    files_global = global_dist.get("files", []) or []
    weights_global = [float(x.get("weighted_bug_sum", 0.0)) for x in files_global]
    weights_sorted = sorted(weights_global, reverse=True)
    total_weight = sum(weights_global) or 1.0

    # --- Global hotspot metrics ---
    hotspot_metrics = {
        "file_count": len(files_global),
        "top10_share": cumulative_share(weights_sorted, 10),
        "top50_share": cumulative_share(weights_sorted, 50),
        "top200_share": cumulative_share(weights_sorted, 200),
        "gini": gini(weights_sorted),
        "weight_total": total_weight,
    }

    top_files = [
        {
            "rank": i + 1,
            "file_path": x.get("file_path", ""),
            "category": categorize_file(x.get("file_path", "")),
            "weighted_bug_sum": float(x.get("weighted_bug_sum", 0.0)),
            "raw_bug_count": int(x.get("raw_bug_count", 0)),
        }
        for i, x in enumerate(files_global[:20])
    ]

    # --- Category distribution (global) ---
    cat_weight = Counter()
    ext_weight = Counter()
    for x in files_global:
        p = x.get("file_path", "")
        w = float(x.get("weighted_bug_sum", 0.0))
        cat_weight[categorize_file(p)] += w
        ext_weight[ext(p)] += w

    cat_rows = [
        {"category": k, "weight": float(v), "share": safe_div(v, total_weight)}
        for k, v in cat_weight.most_common()
    ]
    ext_rows = [
        {"ext": k, "weight": float(v), "share": safe_div(v, total_weight)}
        for k, v in ext_weight.most_common(12)
    ]

    # --- Per-project concentration & top dirs ---
    projects = by_project.get("projects", {}) or {}
    proj_conc_rows = []
    proj_top_dirs_rows = []
    for proj, pdata in projects.items():
        files = pdata.get("files", []) or []
        ws = [float(x.get("weighted_bug_sum", 0.0)) for x in files]
        ws_sorted = sorted(ws, reverse=True)
        proj_total_w = sum(ws) or 1.0
        proj_conc_rows.append(
            {
                "project": proj,
                "bugs_with_diff": pdata.get("bug_count_with_diff", ""),
                "file_count": len(files),
                "top10_share": cumulative_share(ws_sorted, 10),
                "top50_share": cumulative_share(ws_sorted, 50),
                "gini": gini(ws_sorted),
            }
        )

        dir_w = Counter()
        for x in files:
            p = x.get("file_path", "")
            w = float(x.get("weighted_bug_sum", 0.0))
            dir_w[top_level_dir(p)] += w
        for d, w in dir_w.most_common(6):
            proj_top_dirs_rows.append(
                {
                    "project": proj,
                    "top_dir": d,
                    "weight": float(w),
                    "share_in_project": safe_div(w, proj_total_w),
                }
            )

    proj_conc_rows.sort(key=lambda r: r["top10_share"], reverse=True)

    # --- Cross-project shared file paths ---
    shared_projects: Dict[str, set] = defaultdict(set)
    shared_weight_sum = Counter()
    for proj, pdata in projects.items():
        for x in (pdata.get("files", []) or []):
            p = x.get("file_path", "")
            w = float(x.get("weighted_bug_sum", 0.0))
            shared_projects[p].add(proj)
            shared_weight_sum[p] += w

    shared_rows = []
    for p, ps in shared_projects.items():
        if len(ps) >= 3:
            shared_rows.append(
                {
                    "file_path": p,
                    "project_count": len(ps),
                    "projects": ", ".join(sorted(ps)),
                    "combined_weight_sum": float(shared_weight_sum[p]),
                    "category": categorize_file(p),
                }
            )
    shared_rows.sort(key=lambda r: r["combined_weight_sum"], reverse=True)
    shared_rows = shared_rows[:25]

    # --- Symptom -> file association (use per-issue weights + url->symptom) ---
    url_to_symptom: Dict[str, str] = {}
    bugs_with_diff = (with_diffs.get("bugs", {}) or {})
    for url, bug in bugs_with_diff.items():
        sym = bug.get("symptom")
        if sym:
            url_to_symptom[url] = sym

    records = per_issue.get("records", []) or []
    symptom_counts = Counter(url_to_symptom.values())
    top_symptoms = [s for s, _ in symptom_counts.most_common(6)]

    sym_file_weight: Dict[str, Counter] = defaultdict(Counter)
    sym_cat_weight: Dict[str, Counter] = defaultdict(Counter)
    matched_records = 0
    for rec in records:
        url = rec.get("url", "")
        sym = url_to_symptom.get(url)
        if not sym:
            continue
        matched_records += 1
        for fw in (rec.get("file_weights", []) or []):
            fp = fw.get("file_path", "")
            w = float(fw.get("weight", 0.0))
            sym_file_weight[sym][fp] += w
            sym_cat_weight[sym][categorize_file(fp)] += w

    symptom_sections: List[str] = []
    for sym in top_symptoms:
        total_sym_w = sum(sym_file_weight[sym].values()) or 1.0
        top_files_sym = [
            {
                "file_path": p,
                "category": categorize_file(p),
                "weight_sum": float(w),
                "share": safe_div(w, total_sym_w),
            }
            for p, w in sym_file_weight[sym].most_common(10)
        ]
        top_cats_sym = [
            {
                "category": c,
                "weight_sum": float(w),
                "share": safe_div(w, sum(sym_cat_weight[sym].values()) or 1.0),
            }
            for c, w in sym_cat_weight[sym].most_common(6)
        ]
        symptom_sections.append(f"### {sym}")
        symptom_sections.append("")
        symptom_sections.append("Top 文件（按权重和）：")
        symptom_sections.append("")
        symptom_sections.append(to_markdown_table(top_files_sym, ["file_path", "category", "weight_sum", "share"]))
        symptom_sections.append("")
        symptom_sections.append("类别分布（按权重和）：")
        symptom_sections.append("")
        symptom_sections.append(to_markdown_table(top_cats_sym, ["category", "weight_sum", "share"]))
        symptom_sections.append("")

    # --- Write report ---
    ensure_dir(ROOT / "reports")
    out_path = ROOT / "reports" / "file_hotspot_findings.md"
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report: List[str] = []
    report.append("# 文件维度的发现（基于实验数据）")
    report.append("")
    report.append(f"- 生成时间：{now}")
    report.append("- 输入：`data/bug_file_distribution_weighted_alpha0.8*.json`、`data/bug_file_weights_per_issue_alpha0.8.json`、`data/filtered_bugs_with_diffs.json`")
    report.append("")
    report.append("## 1) 全局热点文件与集中度（alpha=0.8 加权）")
    report.append("")
    report.append(to_markdown_table([hotspot_metrics], ["file_count", "weight_total", "top10_share", "top50_share", "top200_share", "gini"]))
    report.append("")
    report.append("### 全局 Top 20 热点文件")
    report.append("")
    report.append(to_markdown_table(top_files, ["rank", "file_path", "category", "weighted_bug_sum", "raw_bug_count"]))
    report.append("")
    report.append("## 2) 全局文件类别与文件扩展名分布（按权重和）")
    report.append("")
    report.append(to_markdown_table(cat_rows, ["category", "weight", "share"]))
    report.append("")
    report.append("Top 扩展名：")
    report.append("")
    report.append(to_markdown_table(ext_rows, ["ext", "weight", "share"]))
    report.append("")
    report.append("## 3) 各项目热点“集中度”与 Top 目录（按权重和）")
    report.append("")
    report.append(to_markdown_table(proj_conc_rows, ["project", "bugs_with_diff", "file_count", "top10_share", "top50_share", "gini"]))
    report.append("")
    report.append("各项目 Top 目录（每项目取前 6）：")
    report.append("")
    report.append(to_markdown_table(proj_top_dirs_rows, ["project", "top_dir", "share_in_project", "weight"]))
    report.append("")
    report.append("## 4) 跨项目共享热点文件（同名相对路径，出现于 ≥3 个项目）")
    report.append("")
    report.append(to_markdown_table(shared_rows, ["file_path", "project_count", "projects", "combined_weight_sum", "category"]))
    report.append("")
    report.append("## 5) 症状 → 文件：哪些文件最“承载”某类问题？")
    report.append("")
    report.append(f"- 能匹配 symptom 的 per-issue 记录数：**{matched_records:,}/{len(records):,}**")
    report.append(f"- 统计的症状（按频次 Top6）：{', '.join(top_symptoms)}")
    report.append("")
    report.extend(symptom_sections)
    report.append("## 6) 解释边界")
    report.append("")
    report.append("- 文件类别是基于路径/扩展名的启发式规则，用于宏观结构洞察与测试优先级，不等价于语义根因 taxonomy。")
    report.append("- symptom 来自 LLM 分类，建议将“症状→热点文件”用于定位/回归测试选点，而不是单条 bug 的确定性归因。")

    out_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


