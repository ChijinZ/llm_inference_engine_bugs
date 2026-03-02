#!/usr/bin/env python3
"""
Paper-guided analysis for this repo's mined bug dataset.

Goal:
- Use the paper's RQ framing (Symptoms / Root-cause locations / Commonality)
  but analyze *this* project's data artifacts.

Inputs (expected to exist in repo root):
- data/filtered_bugs_status_chart.json
- data/filtered_bugs_with_diffs.json
- data/bug_file_distribution_weighted_alpha0.8_by_project.json

Outputs:
- reports/paper_guided_findings.md

Notes:
- This project labels "symptom" using a predefined LLM taxonomy (10+ categories),
  which differs from the paper's 6-category taxonomy.
- "Root causes" in this repo are (file, function) locations extracted from PR diffs,
  not the paper's 28-category semantic taxonomy.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent.parent


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def extract_owner_repo(url: str) -> str:
    """
    Extract "owner/repo" from GitHub URL. Returns "unknown/unknown" if failed.
    """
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


PROJECT_ALIAS = {
    # canonical -> display key used in existing aggregate files
    "ggml-org/llama.cpp": "llama.cpp",
    "ggerganov/llama.cpp": "llama.cpp",
    "ggml-org/llama.cpp/": "llama.cpp",
    "vllm-project/vllm": "vllm",
    "microsoft/DeepSpeed": "DeepSpeed",
    "deepspeedai/DeepSpeed": "DeepSpeed",
    "mlc-ai/mlc-llm": "mlc-llm",
    "NVIDIA/TensorRT-LLM": "TensorRT-LLM",
    "huggingface/text-generation-inference": "TGI",
}


def normalize_project(owner_repo: str) -> str:
    if owner_repo in PROJECT_ALIAS:
        return PROJECT_ALIAS[owner_repo]
    # fallback: try exact after normalizing case for known ones
    for k, v in PROJECT_ALIAS.items():
        if owner_repo.lower() == k.lower():
            return v
    return owner_repo


def file_ext(path: str) -> str:
    p = Path(path)
    # treat filenames like "CMakeLists.txt" => ".txt", but keep special ones too
    return p.suffix.lower() if p.suffix else "(no_ext)"


def top_level_dir(path: str) -> str:
    path = (path or "").lstrip("./")
    if "/" not in path:
        return "(root)"
    return path.split("/", 1)[0] or "(root)"


def safe_div(n: float, d: float) -> float:
    return n / d if d else 0.0


def pearsonr(xs: List[float], ys: List[float]) -> float:
    """
    Pearson correlation for two equal-length vectors.
    Returns 0.0 for degenerate cases.
    """
    if len(xs) != len(ys) or not xs:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    den = denx * deny
    return num / den if den else 0.0


def cumulative_share(values_sorted_desc: List[float], k: int) -> float:
    total = sum(values_sorted_desc)
    if total <= 0:
        return 0.0
    return sum(values_sorted_desc[:k]) / total


@dataclass(frozen=True)
class PairCorr:
    a: str
    b: str
    r: float


def build_corr_pairs(
    dist_by_project: Dict[str, Dict[str, float]]
) -> List[PairCorr]:
    """
    dist_by_project: project -> category -> value (e.g., proportions).
    Produces pairwise Pearson correlations over union category space.
    """
    projects = sorted(dist_by_project.keys())
    cats: List[str] = sorted({c for p in projects for c in dist_by_project[p].keys()})
    pairs: List[PairCorr] = []
    for i in range(len(projects)):
        for j in range(i + 1, len(projects)):
            pi, pj = projects[i], projects[j]
            xi = [dist_by_project[pi].get(c, 0.0) for c in cats]
            xj = [dist_by_project[pj].get(c, 0.0) for c in cats]
            pairs.append(PairCorr(pi, pj, pearsonr(xi, xj)))
    return sorted(pairs, key=lambda x: x.r, reverse=True)


def to_markdown_table(rows: List[Dict[str, Any]], columns: List[str]) -> str:
    def fmt(v: Any) -> str:
        if isinstance(v, float):
            # keep enough precision but avoid noisy tails
            return f"{v:.4f}".rstrip("0").rstrip(".")
        return str(v)

    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = "\n".join("| " + " | ".join(fmt(r.get(c, "")) for c in columns) + " |" for r in rows)
    return "\n".join([header, sep, body])


def main() -> int:
    data_status = read_json(ROOT / "data" / "filtered_bugs_status_chart.json")
    data_fixed = read_json(ROOT / "data" / "filtered_bugs_with_diffs.json")
    data_weighted = read_json(ROOT / "data" / "bug_file_distribution_weighted_alpha0.8_by_project.json")

    # ===== Dataset summary =====
    status_meta = data_status.get("metadata", {})
    status_stats = status_meta.get("statistics", {})
    total_records = status_meta.get("total_records", status_stats.get("total_bugs"))

    fixed_meta = data_fixed.get("metadata", {})
    fixed_total = fixed_meta.get("total_bugs", 0)

    # ===== RQ1: Symptoms (use fixed+merged subset; it's most comparable to "fixed bugs") =====
    bugs_fixed: Dict[str, Any] = data_fixed.get("bugs", {}) or {}

    symptom_global = Counter()
    symptom_by_project: Dict[str, Counter] = defaultdict(Counter)
    root_present_by_project = Counter()
    bug_count_by_project = Counter()

    for url, bug in bugs_fixed.items():
        proj = normalize_project(extract_owner_repo(url))
        bug_count_by_project[proj] += 1

        sym = bug.get("symptom") or "(missing)"
        symptom_global[sym] += 1
        symptom_by_project[proj][sym] += 1

        root_causes = bug.get("root_causes") or []
        if isinstance(root_causes, list) and len(root_causes) > 0:
            root_present_by_project[proj] += 1

    top_symptoms = symptom_global.most_common(10)

    # Symptom distributions per project (as proportions for correlation)
    symptom_prop_by_project: Dict[str, Dict[str, float]] = {}
    for proj, cnt in symptom_by_project.items():
        total = sum(cnt.values())
        symptom_prop_by_project[proj] = {k: safe_div(v, total) for k, v in cnt.items()}

    symptom_corr_pairs = build_corr_pairs(symptom_prop_by_project)

    # ===== RQ2: Root-cause locations (file hotspots; use weighted file distribution) =====
    weighted_meta = data_weighted.get("metadata", {}) or {}
    projects_weighted = data_weighted.get("projects", {}) or {}

    # file/ext/dir distributions per project (by weighted_bug_sum)
    ext_dist_by_project: Dict[str, Dict[str, float]] = {}
    dir_dist_by_project: Dict[str, Dict[str, float]] = {}
    concentration_rows: List[Dict[str, Any]] = []

    for proj_key, pdata in projects_weighted.items():
        files = pdata.get("files", []) or []
        weights = [float(x.get("weighted_bug_sum", 0.0)) for x in files]
        weights_sorted = sorted(weights, reverse=True)

        concentration_rows.append(
            {
                "project": proj_key,
                "bugs_with_diff": pdata.get("bug_count_with_diff", ""),
                "top10_share": cumulative_share(weights_sorted, 10),
                "top50_share": cumulative_share(weights_sorted, 50),
                "file_count": len(files),
            }
        )

        ext_counter = Counter()
        dir_counter = Counter()
        for x in files:
            fpath = x.get("file_path", "")
            w = float(x.get("weighted_bug_sum", 0.0))
            ext_counter[file_ext(fpath)] += w
            dir_counter[top_level_dir(fpath)] += w

        total_w = sum(ext_counter.values()) or 1.0
        ext_dist_by_project[proj_key] = {k: v / total_w for k, v in ext_counter.items()}

        total_w2 = sum(dir_counter.values()) or 1.0
        dir_dist_by_project[proj_key] = {k: v / total_w2 for k, v in dir_counter.items()}

    ext_corr_pairs = build_corr_pairs(ext_dist_by_project)
    dir_corr_pairs = build_corr_pairs(dir_dist_by_project)

    # top weighted files across all projects (from global weighted file list)
    # we can reconstruct from per-project by merging, but simplest: read global file distribution (small enough)
    global_weighted = read_json(ROOT / "data" / "bug_file_distribution_weighted_alpha0.8.json")
    global_files = global_weighted.get("files", []) or []
    global_top_files = [
        {
            "file_path": x.get("file_path", ""),
            "weighted_bug_sum": float(x.get("weighted_bug_sum", 0.0)),
            "raw_bug_count": int(x.get("raw_bug_count", 0)),
        }
        for x in global_files[:15]
    ]

    # ===== RQ3: Commonality =====
    # Summarize correlations (symptoms, file extensions, top-level dirs)
    def corr_summary(pairs: List[PairCorr]) -> Dict[str, Any]:
        if not pairs:
            return {"pair_count": 0}
        rs = [p.r for p in pairs]
        return {
            "pair_count": len(pairs),
            "r_min": min(rs),
            "r_median": sorted(rs)[len(rs) // 2],
            "r_mean": sum(rs) / len(rs),
            "r_max": max(rs),
            "top_pair": f"{pairs[0].a} vs {pairs[0].b} (r={pairs[0].r:.3f})",
            "bottom_pair": f"{pairs[-1].a} vs {pairs[-1].b} (r={pairs[-1].r:.3f})",
        }

    symptom_corr_summary = corr_summary(symptom_corr_pairs)
    ext_corr_summary = corr_summary(ext_corr_pairs)
    dir_corr_summary = corr_summary(dir_corr_pairs)

    # ===== Compose report =====
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ensure_dir(ROOT / "reports")
    out_path = ROOT / "reports" / "paper_guided_findings.md"

    # Build small tables
    top_symptom_rows = [
        {"symptom": k, "count": v, "share": safe_div(v, fixed_total)}
        for k, v in top_symptoms
    ]

    per_project_rows = []
    for proj, n in bug_count_by_project.most_common():
        per_project_rows.append(
            {
                "project": proj,
                "fixed_merged_bugs": n,
                "root_cause_present_rate": safe_div(root_present_by_project[proj], n),
            }
        )

    # Sort concentration rows by top10_share desc for readability
    concentration_rows_sorted = sorted(concentration_rows, key=lambda r: float(r["top10_share"]), reverse=True)

    # Pair tables (top-5 only)
    def top_pairs_rows(pairs: List[PairCorr], k: int = 5) -> List[Dict[str, Any]]:
        rows = []
        for p in pairs[:k]:
            rows.append({"pair": f"{p.a} vs {p.b}", "r": p.r})
        return rows

    report = []
    report.append("# 基于论文RQ框架的项目数据发现（自动统计）")
    report.append("")
    report.append(f"- 生成时间：{now}")
    report.append(f"- 数据来源：`data/filtered_bugs_status_chart.json`、`data/filtered_bugs_with_diffs.json`、`data/bug_file_distribution_weighted_alpha0.8*_by_project.json`")
    report.append("")
    report.append("## 数据集概览（本项目）")
    report.append("")
    report.append(f"- 全量 bug 相关记录（排除 Feature Request）：**{total_records:,}**")
    report.append(f"- 已修复且合并（并具备 diff 的子集）：**{fixed_total:,}**")
    report.append(f"- diff 覆盖率（在已修复且合并子集中）：**{weighted_meta.get('bugs_with_diff'):,}/{weighted_meta.get('total_bugs'):,}**")
    report.append(f"- root cause 文件可映射率：**{weighted_meta.get('bugs_root_mapped'):,}/{weighted_meta.get('bugs_root_present'):,}**（未映射 {weighted_meta.get('bugs_root_not_mapped'):,}）")
    report.append("")
    report.append("## RQ1：症状（Symptoms）")
    report.append("")
    report.append("说明：这里的 `symptom` 来自本项目的 LLM 分类（10+ 类），与论文的 6 类症状不完全一致。")
    report.append("")
    report.append("### 已修复且合并（8,847）子集的症状 Top 10")
    report.append("")
    report.append(to_markdown_table(top_symptom_rows, ["symptom", "count", "share"]))
    report.append("")
    report.append("### 各项目（已修复且合并子集）概览")
    report.append("")
    report.append(to_markdown_table(per_project_rows, ["project", "fixed_merged_bugs", "root_cause_present_rate"]))
    report.append("")
    report.append("## RQ2：根因（Root Causes）——以“根因位置/热点文件”作为代理")
    report.append("")
    report.append("说明：本项目的 `root_causes` 是从 PR diff 中抽取的 (file, function) 位置；因此这里分析的是“根因最常落在哪些文件/目录/文件类型”。")
    report.append("")
    report.append("### 全局热点文件（按 alpha=0.8 加权）Top 15")
    report.append("")
    report.append(to_markdown_table(global_top_files, ["file_path", "weighted_bug_sum", "raw_bug_count"]))
    report.append("")
    report.append("### 各项目热点集中度（按加权分布）")
    report.append("")
    report.append(to_markdown_table(concentration_rows_sorted, ["project", "bugs_with_diff", "file_count", "top10_share", "top50_share"]))
    report.append("")
    report.append("## RQ3：共性（Commonality）")
    report.append("")
    report.append("我们用 Pearson 相关系数衡量跨项目分布相似性（越高越相似）。")
    report.append("")
    report.append("### 症状分布相关（按项目；已修复且合并子集）")
    report.append("")
    report.append(f"- pair 数：{symptom_corr_summary.get('pair_count')}")
    report.append(f"- r（min/median/mean/max）：{symptom_corr_summary.get('r_min'):.3f} / {symptom_corr_summary.get('r_median'):.3f} / {symptom_corr_summary.get('r_mean'):.3f} / {symptom_corr_summary.get('r_max'):.3f}")
    report.append(f"- 最相似：{symptom_corr_summary.get('top_pair')}")
    report.append(f"- 最不相似：{symptom_corr_summary.get('bottom_pair')}")
    report.append("")
    report.append(to_markdown_table(top_pairs_rows(symptom_corr_pairs), ["pair", "r"]))
    report.append("")
    report.append("### 根因位置的“文件类型分布”相关（按项目；加权）")
    report.append("")
    report.append(f"- r（min/median/mean/max）：{ext_corr_summary.get('r_min'):.3f} / {ext_corr_summary.get('r_median'):.3f} / {ext_corr_summary.get('r_mean'):.3f} / {ext_corr_summary.get('r_max'):.3f}")
    report.append("")
    report.append(to_markdown_table(top_pairs_rows(ext_corr_pairs), ["pair", "r"]))
    report.append("")
    report.append("### 根因位置的“顶层目录分布”相关（按项目；加权）")
    report.append("")
    report.append(f"- r（min/median/mean/max）：{dir_corr_summary.get('r_min'):.3f} / {dir_corr_summary.get('r_median'):.3f} / {dir_corr_summary.get('r_mean'):.3f} / {dir_corr_summary.get('r_max'):.3f}")
    report.append("")
    report.append(to_markdown_table(top_pairs_rows(dir_corr_pairs), ["pair", "r"]))
    report.append("")
    report.append("## 局限性与解释边界")
    report.append("")
    report.append("- 本项目的 symptom/root_cause 定义与论文不同：论文是人工 open coding（症状 6 类 + 根因 28 类），这里是 LLM 自动分类 + 根因位置抽取。")
    report.append("- 当前相关性分析基于“已修复且合并”子集（更接近论文对修复 bug 的分析口径），但仍可能受各项目工作流/PR 粒度影响。")

    out_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    # Print a short console summary (useful when invoked directly)
    print(f"Wrote: {out_path}")
    print(f"Fixed+merged subset: {fixed_total:,} bugs")
    print("Top symptoms:", ", ".join([f"{k}({v})" for k, v in top_symptoms[:5]]))
    if symptom_corr_pairs:
        print(f"Symptom commonality (max r): {symptom_corr_pairs[0].a} vs {symptom_corr_pairs[0].b} r={symptom_corr_pairs[0].r:.3f}")
        print(f"Symptom commonality (min r): {symptom_corr_pairs[-1].a} vs {symptom_corr_pairs[-1].b} r={symptom_corr_pairs[-1].r:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


