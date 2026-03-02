#!/usr/bin/env python3
"""
Experimental-data-driven findings for this repo.

This script intentionally does NOT follow the paper's taxonomy. It focuses on:
- Status / fix structure
- Symptom difficulty (fix rate per symptom / per project)
- Time trends (requires analysis_cache_with_timestamp.json)
- Hotspot concentration (Pareto shares, Gini) from weighted file distribution
- Cross-project similarity (symptom distribution correlation)

Inputs (expected):
- data/filtered_bugs_status_chart.json
- data/filtered_bugs_chart_criteria.json   (fixed+merged subset with symptom labels)
- data/analysis_cache_with_timestamp.json   (optional but recommended; enables trends)
- data/bug_file_distribution_weighted_alpha0.8.json
- data/bug_file_distribution_weighted_alpha0.8_by_project.json (for per-project hotspot/concentration)

Outputs:
- reports/experimental_findings.md
"""

from __future__ import annotations

import json
import math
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


def safe_div(n: float, d: float) -> float:
    return n / d if d else 0.0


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


def to_markdown_table(rows: List[Dict[str, Any]], columns: List[str]) -> str:
    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.4f}".rstrip("0").rstrip(".")
        return str(v)

    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = "\n".join("| " + " | ".join(fmt(r.get(c, "")) for c in columns) + " |" for r in rows)
    return "\n".join([header, sep, body])


def pearsonr(xs: List[float], ys: List[float]) -> float:
    if len(xs) != len(ys) or not xs:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    den = denx * deny
    return num / den if den else 0.0


def gini(values: List[float]) -> float:
    """Gini coefficient for non-negative values."""
    xs = [v for v in values if v >= 0]
    if not xs:
        return 0.0
    xs.sort()
    n = len(xs)
    s = sum(xs)
    if s == 0:
        return 0.0
    # G = (2*sum(i*x_i))/(n*sum(x)) - (n+1)/n  with i starting at 1
    num = 0.0
    for i, x in enumerate(xs, 1):
        num += i * x
    return (2 * num) / (n * s) - (n + 1) / n


def cumulative_share(sorted_desc: List[float], k: int) -> float:
    total = sum(sorted_desc)
    if total <= 0:
        return 0.0
    return sum(sorted_desc[:k]) / total


def parse_iso_date(s: str) -> Optional[datetime]:
    # timestamps in analysis_cache_with_timestamp.json are like "2023-10-02T18:06:44Z"
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s)
    except Exception:
        return None


def month_key(dt: datetime) -> str:
    return f"{dt.year:04d}-{dt.month:02d}"


def quarter_key(dt: datetime) -> str:
    q = (dt.month - 1) // 3 + 1
    return f"{dt.year:04d}-Q{q}"


def file_ext(path: str) -> str:
    p = Path(path)
    return p.suffix.lower() if p.suffix else "(no_ext)"


def basename(path: str) -> str:
    return Path(path).name


def top_level_dir(path: str) -> str:
    s = (path or "").lstrip("./")
    if "/" not in s:
        return "(root)"
    return s.split("/", 1)[0] or "(root)"


def categorize_file(path: str) -> str:
    """
    Coarse, engineering-oriented buckets for hotspot interpretation.
    """
    p = (path or "").lstrip("./")
    low = p.lower()
    name = Path(p).name.lower()

    # CI / build / release infra
    if low.startswith(".github/") or "/.github/" in low:
        return "CI/CD"
    if name in {"cmakelists.txt", "makefile", "dockerfile"}:
        return "Build/Packaging"
    if name in {"setup.py", "pyproject.toml", "requirements.txt", "requirements-dev.txt", "environment.yml"}:
        return "Build/Packaging"
    if name.endswith(".nix") or name in {"flake.nix"}:
        return "Build/Packaging"

    # Docs
    if name in {"readme.md", "readme.rst", "contributing.md", "license"} or low.startswith("docs/"):
        return "Docs"

    # Tests / benchmarks
    if low.startswith("tests/") or low.startswith("test/") or "/tests/" in low or "/test/" in low:
        return "Tests/Bench"
    if name.startswith("test_") or name.endswith("_test.py") or name.endswith("_test.cc") or name.endswith("_test.cpp"):
        return "Tests/Bench"
    if low.startswith("bench") or "/bench" in low:
        return "Tests/Bench"

    # Config / entrypoints / CLI / server
    if "config" in low and low.endswith((".py", ".yaml", ".yml", ".json", ".toml")):
        return "Config/Entrypoint"
    if "arg" in low and low.endswith(".py"):
        return "Config/Entrypoint"
    if "entrypoints" in low or "api_server" in low or "server" in low:
        return "Config/Entrypoint"

    # Core compute / backend / kernels
    if low.startswith("ggml/") or "/ggml-" in low or "ggml-cuda" in low or "vulkan" in low or "metal" in low:
        return "Core/Backend"
    if low.startswith("src/") or "/src/" in low:
        return "Core/Backend"
    if low.endswith((".cu", ".cuh")):
        return "Core/Backend"
    if low.endswith((".c", ".cc", ".cpp", ".h", ".hpp", ".m", ".mm")):
        return "Core/Backend"

    # Python runtime / engine code (not config/entrypoint)
    if low.endswith(".py"):
        if "/runtime/" in low or "/engine" in low or "/model" in low:
            return "Runtime/Engine(Python)"
        return "Python(Other)"

    return "Other"


def list_top_k_paths_by_project(project_files: Dict[str, Any], k: int) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for proj, pdata in project_files.items():
        files = pdata.get("files", []) or []
        out[proj] = [str(x.get("file_path", "")) for x in files[:k] if x.get("file_path")]
    return out


def main() -> int:
    status_path = ROOT / "data" / "filtered_bugs_status_chart.json"
    fixed_path = ROOT / "data" / "filtered_bugs_chart_criteria.json"
    weighted_path = ROOT / "data" / "bug_file_distribution_weighted_alpha0.8.json"
    weighted_by_project_path = ROOT / "data" / "bug_file_distribution_weighted_alpha0.8_by_project.json"
    ts_path = ROOT / "data" / "analysis_cache_with_timestamp.json"

    status_data = read_json(status_path)
    fixed_data = read_json(fixed_path)
    weighted_data = read_json(weighted_path)
    weighted_by_project = read_json(weighted_by_project_path) if weighted_by_project_path.exists() else {}
    ts_data: Optional[Dict[str, Any]] = None
    if ts_path.exists():
        ts_data = read_json(ts_path)

    meta = status_data.get("metadata", {}) or {}
    stats = meta.get("statistics", {}) or {}
    total = int(stats.get("total_bugs", meta.get("total_records", 0)) or 0)
    by_status_cat = stats.get("by_status_category", {}) or {}

    bugs: Dict[str, Any] = status_data.get("bugs", {}) or {}
    fixed_bugs: Dict[str, Any] = fixed_data.get("bugs", {}) or {}
    fixed_total = int(fixed_data.get("metadata", {}).get("total_records", 0) or fixed_data.get("metadata", {}).get("statistics", {}).get("total_bugs", 0) or len(fixed_bugs))

    # ========== Status structure (overall + per project) ==========
    status_rows = []
    total_status = sum(by_status_cat.values()) or total or 1
    for k, v in by_status_cat.items():
        status_rows.append({"status_category": k, "count": int(v), "share": safe_div(int(v), total_status)})
    status_rows.sort(key=lambda r: r["count"], reverse=True)

    # Per project: status mix + fixed share
    by_proj_status: Dict[str, Counter] = defaultdict(Counter)
    by_proj_total = Counter()
    for url, bug in bugs.items():
        proj = normalize_project(extract_owner_repo(url))
        cat = bug.get("status_category") or "(missing)"
        by_proj_status[proj][cat] += 1
        by_proj_total[proj] += 1

    proj_status_rows = []
    for proj, n in by_proj_total.most_common():
        fixed = by_proj_status[proj].get("Confirmed and Fixed", 0)
        proj_status_rows.append(
            {
                "project": proj,
                "total": n,
                "fixed": fixed,
                "fixed_share": safe_div(fixed, n),
                "not_confirmed_share": safe_div(by_proj_status[proj].get("Not Confirmed", 0), n),
                "ongoing_share": safe_div(by_proj_status[proj].get("Confirmed and Ongoing Fixing", 0), n),
            }
        )

    # ========== Symptom analysis (ONLY on fixed+merged subset where symptom labels exist) ==========
    symptom_fixed_total = Counter()
    symptom_fixed_by_proj: Dict[str, Counter] = defaultdict(Counter)
    fixed_bug_count_by_proj = Counter()
    symptom_missing_in_fixed = 0

    for url, bug in fixed_bugs.items():
        proj = normalize_project(extract_owner_repo(url))
        fixed_bug_count_by_proj[proj] += 1
        sym = bug.get("symptom")
        if not sym:
            symptom_missing_in_fixed += 1
            continue
        symptom_fixed_total[sym] += 1
        symptom_fixed_by_proj[proj][sym] += 1

    symptom_coverage_total = safe_div(len(fixed_bugs), total)  # fixed subset is where symptoms are available by design
    symptom_coverage_in_fixed = safe_div((len(fixed_bugs) - symptom_missing_in_fixed), len(fixed_bugs) or 1)

    top_symptom_rows = [
        {"symptom": s, "count": c, "share_in_fixed": safe_div(c, len(fixed_bugs) or 1)}
        for s, c in symptom_fixed_total.most_common(12)
    ]

    # Cross-project similarity on fixed subset
    proj_sym_prop: Dict[str, Dict[str, float]] = {}
    for proj, cnt in symptom_fixed_by_proj.items():
        n = sum(cnt.values()) or 1
        proj_sym_prop[proj] = {k: v / n for k, v in cnt.items()}

    projects = sorted(proj_sym_prop.keys())
    all_syms = sorted({s for p in projects for s in proj_sym_prop[p].keys()})
    corr_pairs = []
    for i in range(len(projects)):
        for j in range(i + 1, len(projects)):
            a, b = projects[i], projects[j]
            xa = [proj_sym_prop[a].get(s, 0.0) for s in all_syms]
            xb = [proj_sym_prop[b].get(s, 0.0) for s in all_syms]
            corr_pairs.append((a, b, pearsonr(xa, xb)))
    corr_pairs.sort(key=lambda t: t[2], reverse=True)
    corr_top_rows = [{"pair": f"{a} vs {b}", "r": r} for a, b, r in corr_pairs[:8]]

    # ========== Time trends (optional): counts per quarter/month ==========
    # Join: url -> timestamp
    trends_enabled = ts_data is not None
    month_counts = Counter()
    quarter_counts = Counter()
    quarter_fixed = Counter()
    quarter_total = Counter()
    proj_quarter_total: Dict[str, Counter] = defaultdict(Counter)
    proj_quarter_fixed: Dict[str, Counter] = defaultdict(Counter)

    matched_ts = 0
    if trends_enabled:
        for url, bug in bugs.items():
            ts_entry = ts_data.get(url)
            if not ts_entry:
                continue
            dt = parse_iso_date(ts_entry.get("timestamp", ""))
            if not dt:
                continue
            matched_ts += 1
            m = month_key(dt)
            q = quarter_key(dt)
            month_counts[m] += 1
            quarter_counts[q] += 1

            proj = normalize_project(extract_owner_repo(url))
            quarter_total[q] += 1
            proj_quarter_total[proj][q] += 1
            if (bug.get("status_category") == "Confirmed and Fixed"):
                quarter_fixed[q] += 1
                proj_quarter_fixed[proj][q] += 1

        # Build a small recent window (last 12 quarters)
        quarters_sorted = sorted(quarter_counts.keys())
        recent_quarters = quarters_sorted[-12:] if len(quarters_sorted) > 12 else quarters_sorted
        trend_rows = []
        for q in recent_quarters:
            n = quarter_total[q]
            trend_rows.append(
                {
                    "quarter": q,
                    "count": n,
                    "fixed_share": safe_div(quarter_fixed[q], n),
                }
            )
    else:
        trend_rows = []

    # Per-project quarterly trend (last 8 quarters)
    proj_trend_rows_by_project: Dict[str, List[Dict[str, Any]]] = {}
    if trends_enabled:
        quarters_sorted = sorted(quarter_counts.keys())
        recent_q8 = quarters_sorted[-8:] if len(quarters_sorted) > 8 else quarters_sorted
        for proj in sorted(by_proj_total.keys()):
            rows = []
            for q in recent_q8:
                n = proj_quarter_total[proj].get(q, 0)
                rows.append(
                    {
                        "quarter": q,
                        "count": n,
                        "fixed_share": safe_div(proj_quarter_fixed[proj].get(q, 0), n),
                    }
                )
            proj_trend_rows_by_project[proj] = rows

    # ========== Hotspot concentration from weighted file distribution ==========
    files = weighted_data.get("files", []) or []
    weights = [float(x.get("weighted_bug_sum", 0.0)) for x in files if x.get("weighted_bug_sum") is not None]
    weights_sorted = sorted(weights, reverse=True)
    hotspot = {
        "file_count": len(weights_sorted),
        "top10_share": cumulative_share(weights_sorted, 10),
        "top50_share": cumulative_share(weights_sorted, 50),
        "top200_share": cumulative_share(weights_sorted, 200),
        "gini": gini(weights_sorted),
    }

    top_files_rows = [
        {
            "file_path": x.get("file_path", ""),
            "weighted_bug_sum": float(x.get("weighted_bug_sum", 0.0)),
            "raw_bug_count": int(x.get("raw_bug_count", 0)),
        }
        for x in files[:12]
    ]

    # Category / extension / top-level dir distributions (global, weighted)
    cat_w = Counter()
    ext_w = Counter()
    dir_w = Counter()
    for x in files:
        fpath = str(x.get("file_path", ""))
        w = float(x.get("weighted_bug_sum", 0.0))
        cat_w[categorize_file(fpath)] += w
        ext_w[file_ext(fpath)] += w
        dir_w[top_level_dir(fpath)] += w

    total_w = sum(cat_w.values()) or 1.0
    cat_rows = [
        {"category": k, "weighted_share": v / total_w, "weighted_sum": float(v)}
        for k, v in cat_w.most_common()
    ]

    total_ext = sum(ext_w.values()) or 1.0
    ext_rows = [{"ext": k, "weighted_share": v / total_ext} for k, v in ext_w.most_common(12)]

    total_dir = sum(dir_w.values()) or 1.0
    dir_rows = [{"top_dir": k, "weighted_share": v / total_dir} for k, v in dir_w.most_common(12)]

    # Per-project concentration + category shares
    proj_concentration_rows: List[Dict[str, Any]] = []
    proj_category_rows: List[Dict[str, Any]] = []
    projects_weighted = (weighted_by_project.get("projects", {}) or {}) if isinstance(weighted_by_project, dict) else {}
    for proj, pdata in projects_weighted.items():
        flist = pdata.get("files", []) or []
        wlist = [float(x.get("weighted_bug_sum", 0.0)) for x in flist]
        wdesc = sorted(wlist, reverse=True)
        proj_concentration_rows.append(
            {
                "project": normalize_project(proj),
                "bugs_with_diff": pdata.get("bug_count_with_diff", ""),
                "file_count": len(flist),
                "top10_share": cumulative_share(wdesc, 10),
                "top50_share": cumulative_share(wdesc, 50),
                "gini": gini(wdesc),
            }
        )

        # category shares within project
        c = Counter()
        for x in flist:
            fpath = str(x.get("file_path", ""))
            w = float(x.get("weighted_bug_sum", 0.0))
            c[categorize_file(fpath)] += w
        s = sum(c.values()) or 1.0
        for cat, v in c.most_common(8):
            proj_category_rows.append(
                {
                    "project": normalize_project(proj),
                    "category": cat,
                    "weighted_share": v / s,
                }
            )

    proj_concentration_rows.sort(key=lambda r: float(r["top10_share"]), reverse=True)

    # Cross-project hotspot filename patterns: basename in top-K per project
    topk = 80
    top_paths_by_proj = list_top_k_paths_by_project(projects_weighted, topk)
    base_to_projects: Dict[str, set] = defaultdict(set)
    for proj, paths in top_paths_by_proj.items():
        for p in paths:
            base_to_projects[basename(p)].add(normalize_project(proj))

    cross_hot = []
    for b, ps in base_to_projects.items():
        if len(ps) >= 3:
            cross_hot.append({"basename": b, "project_count": len(ps), "projects": ", ".join(sorted(ps))})
    cross_hot.sort(key=lambda r: (r["project_count"], r["basename"]), reverse=True)
    cross_hot = cross_hot[:25]

    # ========== Write report ==========
    ensure_dir(ROOT / "reports")
    out_path = ROOT / "reports" / "experimental_findings.md"
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report: List[str] = []
    report.append("# 基于实验数据的发现（不依赖论文taxonomy）")
    report.append("")
    report.append(f"- 生成时间：{now}")
    report.append(
        f"- 输入：`{status_path.as_posix()}` + `data/filtered_bugs_chart_criteria.json` + `data/bug_file_distribution_weighted_alpha0.8.json` + `data/bug_file_distribution_weighted_alpha0.8_by_project.json`"
        + (" + `data/analysis_cache_with_timestamp.json`" if trends_enabled else "")
    )
    report.append("")
    report.append("## 1) 数据与状态结构")
    report.append("")
    report.append(f"- 总记录数（排除 Feature Request）：**{total:,}**")
    report.append(f"- 已修复且合并子集（symptom 主要来源）：**{fixed_total:,}**")
    report.append("")
    report.append("### 全量状态分布")
    report.append("")
    report.append(to_markdown_table(status_rows, ["status_category", "count", "share"]))
    report.append("")
    report.append("### 分项目状态分布（含修复占比）")
    report.append("")
    report.append(to_markdown_table(proj_status_rows, ["project", "total", "fixed", "fixed_share", "not_confirmed_share", "ongoing_share"]))
    report.append("")
    report.append("## 2) 症状（Symptom）视角：已修复且合并子集")
    report.append("")
    report.append("说明：当前数据流水线的 `symptom` 标签主要针对“已修复且合并”子集生成，因此不直接用于全量的“难修/易修”比较。")
    report.append("")
    report.append(f"- symptom 覆盖（相对于全量）：**{len(fixed_bugs):,}/{total:,} = {symptom_coverage_total:.4f}**")
    report.append(f"- symptom 在 fixed 子集内的缺失率：**{symptom_missing_in_fixed:,}/{len(fixed_bugs):,} = {1.0 - symptom_coverage_in_fixed:.4f}**")
    report.append("")
    report.append("### Top 症状（按出现次数，fixed 子集内占比）")
    report.append("")
    report.append(to_markdown_table(top_symptom_rows, ["symptom", "count", "share_in_fixed"]))
    report.append("")
    report.append("## 3) 跨项目相似性")
    report.append("")
    report.append("### 症状分布相关（Pearson r，越高越相似）Top 8")
    report.append("")
    report.append(to_markdown_table(corr_top_rows, ["pair", "r"]))
    report.append("")
    report.append("## 4) 时间趋势（可选，基于 issue/PR 创建时间）")
    report.append("")
    if trends_enabled:
        report.append(f"- 能匹配到 timestamp 的记录数：**{matched_ts:,}/{total:,}**")
        report.append("")
        report.append("### 最近季度趋势（数量 & 修复占比）")
        report.append("")
        report.append(to_markdown_table(trend_rows, ["quarter", "count", "fixed_share"]))
        report.append("")
        report.append("### 分项目的最近季度趋势（数量 & 修复占比，最近 8 个季度）")
        report.append("")
        for proj in sorted(proj_trend_rows_by_project.keys()):
            report.append(f"#### {proj}")
            report.append("")
            report.append(to_markdown_table(proj_trend_rows_by_project[proj], ["quarter", "count", "fixed_share"]))
            report.append("")
    else:
        report.append("- `data/analysis_cache_with_timestamp.json` 不存在，跳过时间趋势。")
    report.append("")
    report.append("## 5) 文件相关：根因位置热点、类别结构与跨项目共性")
    report.append("")
    report.append("### 全局热点文件 Top 12（alpha=0.8 加权）")
    report.append("")
    report.append(to_markdown_table(top_files_rows, ["file_path", "weighted_bug_sum", "raw_bug_count"]))
    report.append("")
    report.append("### 热点集中度指标（全局，加权分布）")
    report.append("")
    report.append(to_markdown_table([hotspot], ["file_count", "top10_share", "top50_share", "top200_share", "gini"]))
    report.append("")
    report.append("### 文件类别结构（全局，加权占比）")
    report.append("")
    report.append(to_markdown_table(cat_rows[:10], ["category", "weighted_share", "weighted_sum"]))
    report.append("")
    report.append("### 文件扩展名（Top 12，加权占比）")
    report.append("")
    report.append(to_markdown_table(ext_rows, ["ext", "weighted_share"]))
    report.append("")
    report.append("### 顶层目录（Top 12，加权占比）")
    report.append("")
    report.append(to_markdown_table(dir_rows, ["top_dir", "weighted_share"]))
    report.append("")
    report.append("### 分项目热点集中度对比（加权）")
    report.append("")
    report.append(to_markdown_table(proj_concentration_rows, ["project", "bugs_with_diff", "file_count", "top10_share", "top50_share", "gini"]))
    report.append("")
    report.append("### 分项目：热点文件类别（Top 8 类别加权占比）")
    report.append("")
    report.append(to_markdown_table(proj_category_rows[:40], ["project", "category", "weighted_share"]))
    report.append("")
    report.append(f"### 跨项目热点文件名模式（每项目 Top{topk} 文件中，出现在 >=3 个项目）")
    report.append("")
    report.append(to_markdown_table(cross_hot, ["basename", "project_count", "projects"]))
    report.append("")
    report.append("## 6) 解释边界")
    report.append("")
    report.append("- `symptom` 来自 LLM 自动分类，可能存在类别噪声；建议把结论用于宏观趋势与优先级，而非单条 bug 的归因。")
    report.append("- 文件热点/集中度是基于 PR diff + root_cause 文件映射的代理指标，更适用于“定位/测试优先级”而非语义根因 taxonomy。")
    report.append("- `categorize_file()` 是基于路径规则的粗分类，用于工程解释；如果你有更贴近各项目架构的分区规则，我可以替换成更精确的分类器。")

    out_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


