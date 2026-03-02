#!/usr/bin/env python3
"""
基于“根因占 80%（多个根因均分 80%），剩余 20% 按非根因文件改动行数比例分摊”的规则，
在 8847 个 bug 上统计文件分布（用于托帕雷/冰山图等）。

输入：
- data/filtered_bugs_with_diffs.json                         (8847 个 bug，含 diff)
- data/final_bug_results_with_root_cause_completed_symptom.json (含 root_causes)

输出：
1) data/bug_file_distribution_weighted_alpha0.8.json
   - 全局文件：weighted_sum(权重和) + raw_bug_count(出现次数)
2) data/bug_file_distribution_weighted_alpha0.8_by_project.json
   - 按项目（owner/repo）分组统计同样的分布
3) data/bug_file_weights_per_issue_alpha0.8.json
   - 每条 bug 的文件列表及每个文件的权重（用于追溯/可视化边列表）
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


ALPHA = 0.8


def ensure_utf8_on_windows() -> None:
    if sys.platform == "win32":
        import codecs

        sys.stdout = codecs.getwriter("utf-8")(sys.stdout.buffer, "strict")
        sys.stderr = codecs.getwriter("utf-8")(sys.stderr.buffer, "strict")


def extract_repo(url: str) -> str:
    try:
        idx = url.index("github.com/")
        parts = url[idx + len("github.com/") :].split("/")
        if len(parts) >= 2:
            return f"{parts[0]}/{parts[1]}"
    except Exception:
        pass
    return "unknown/unknown"


def extract_issue_number(url: str) -> str:
    try:
        return url.rstrip("/").split("/")[-1]
    except Exception:
        return ""


def parse_diff_file_churn(diff_content: str) -> Dict[str, Dict[str, int]]:
    """
    解析 git diff，返回每个文件的改动量：
    {file_path: {"added": x, "removed": y, "churn": x+y}}

    说明：同一个文件在 diff 中只会出现一个 diff --git 块（通常如此）。
    """
    if not diff_content or diff_content == "no_diff_available":
        return {}

    # split by file diff header
    header_re = re.compile(r"^diff --git a/(.+?) b/(.+?)$", re.MULTILINE)
    matches = list(header_re.finditer(diff_content))
    if not matches:
        return {}

    result: Dict[str, Dict[str, int]] = {}
    for i, m in enumerate(matches):
        old_path = m.group(1)
        new_path = m.group(2)
        fpath = new_path or old_path
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(diff_content)
        block = diff_content[start:end]

        added = 0
        removed = 0
        for line in block.splitlines():
            # skip file headers +++/---
            if line.startswith("+++ ") or line.startswith("--- "):
                continue
            if line.startswith("+"):
                added += 1
            elif line.startswith("-"):
                removed += 1

        result[fpath] = {"added": added, "removed": removed, "churn": added + removed}

    return result


def normalize_path(p: str) -> str:
    p = (p or "").strip()
    if p.startswith("./"):
        p = p[2:]
    return p


def map_root_files_to_diff_files(root_files: List[str], diff_files: Set[str]) -> Set[str]:
    """
    将 root_causes 里的 file 路径尽量映射到 diff 中的文件路径。
    - 先尝试全路径匹配
    - 再尝试 basename 唯一匹配（避免重名误匹配）
    """
    diff_files_norm = {normalize_path(x) for x in diff_files}
    diff_basenames: Dict[str, List[str]] = defaultdict(list)
    for f in diff_files_norm:
        diff_basenames[Path(f).name].append(f)

    mapped: Set[str] = set()
    for rf in root_files:
        rfn = normalize_path(rf)
        if not rfn:
            continue
        if rfn in diff_files_norm:
            mapped.add(rfn)
            continue
        # try basename unique match
        base = Path(rfn).name
        candidates = diff_basenames.get(base, [])
        if len(candidates) == 1:
            mapped.add(candidates[0])

    return mapped


def compute_weights_for_bug(
    diff_file_churn: Dict[str, Dict[str, int]],
    root_files: List[str],
    alpha: float = ALPHA,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """
    对单个 bug 计算每个文件的权重，返回：
    - weights: {file_path: weight}
    - debug: 一些诊断信息（root 匹配情况等）
    """
    if not diff_file_churn:
        return {}, {"reason": "no_diff"}

    # 统一使用 normalize_path 的 key
    churn_by_file: Dict[str, int] = {normalize_path(k): v.get("churn", 0) for k, v in diff_file_churn.items()}
    files: Set[str] = set(churn_by_file.keys())

    root_mapped = map_root_files_to_diff_files(root_files, files)
    non_root = files - root_mapped

    weights: Dict[str, float] = {f: 0.0 for f in files}

    if root_mapped:
        root_share = alpha / len(root_mapped)
        for f in root_mapped:
            weights[f] += root_share

        # 剩余权重分给非根因文件（按 churn 比例）
        remainder = 1.0 - alpha
        if non_root:
            total_churn = sum(churn_by_file.get(f, 0) for f in non_root)
            if total_churn > 0:
                for f in non_root:
                    weights[f] += remainder * (churn_by_file.get(f, 0) / total_churn)
            else:
                # churn 全为 0：退化为均分 remainder
                equal = remainder / len(non_root)
                for f in non_root:
                    weights[f] += equal
        else:
            # 所有文件都被认为是 root：把 remainder 均分回 root（保证总和为 1）
            equal = remainder / len(root_mapped)
            for f in root_mapped:
                weights[f] += equal
    else:
        # 没有 root：按 churn 比例分摊 1
        total_churn = sum(churn_by_file.values())
        if total_churn > 0:
            for f in files:
                weights[f] = churn_by_file.get(f, 0) / total_churn
        else:
            equal = 1.0 / len(files)
            for f in files:
                weights[f] = equal

    # 数值稳定：归一化到严格和为 1（避免浮点累积误差）
    s = sum(weights.values())
    if s > 0:
        for f in list(weights.keys()):
            weights[f] = weights[f] / s

    debug = {
        "diff_file_count": len(files),
        "root_input_count": len([x for x in root_files if x]),
        "root_mapped_count": len(root_mapped),
        "root_mapped_files": sorted(root_mapped),
    }
    return weights, debug


def main() -> None:
    ensure_utf8_on_windows()

    bugs_with_diffs_path = Path("data/filtered_bugs_with_diffs.json")
    root_cause_path = Path("data/final_bug_results_with_root_cause_completed_symptom.json")

    print("加载 filtered_bugs_with_diffs.json ...")
    with bugs_with_diffs_path.open("r", encoding="utf-8") as f:
        bugs_data: Dict[str, Any] = json.load(f)
    bugs: Dict[str, Any] = bugs_data.get("bugs", {})
    print(f"bugs: {len(bugs):,}")

    print("加载 final_bug_results_with_root_cause_completed_symptom.json ...")
    with root_cause_path.open("r", encoding="utf-8") as f:
        root_data: Dict[str, Any] = json.load(f)

    # 全局统计
    weighted_sum_global: Counter[str] = Counter()
    raw_count_global: Counter[str] = Counter()  # 每个文件被多少个 bug 触及（多计口径中的去重计数）

    # 按项目统计
    weighted_sum_by_project: Dict[str, Counter[str]] = defaultdict(Counter)
    raw_count_by_project: Dict[str, Counter[str]] = defaultdict(Counter)

    # 诊断统计
    diag = {
        "total_bugs": len(bugs),
        "bugs_with_diff": 0,
        "bugs_no_diff": 0,
        "bugs_root_present": 0,
        "bugs_root_mapped": 0,
        "bugs_root_not_mapped": 0,
        "alpha": ALPHA,
    }

    # per-issue 输出（用于可视化/追溯）
    per_issue_records: List[Dict[str, Any]] = []

    for idx, (url, bug_info) in enumerate(bugs.items(), 1):
        if idx % 1000 == 0:
            print(f"  进度: {idx:,}/{len(bugs):,}")

        diff = bug_info.get("diff")
        if not diff or diff == "no_diff_available":
            diag["bugs_no_diff"] += 1
            continue
        diag["bugs_with_diff"] += 1

        diff_file_churn = parse_diff_file_churn(diff)
        if not diff_file_churn:
            diag["bugs_no_diff"] += 1
            continue

        # root causes from root_data (最多 3 个)
        root_causes = root_data.get(url, {}).get("root_causes", []) or []
        root_files = [rc.get("file", "") for rc in root_causes if isinstance(rc, dict)]
        if root_files:
            diag["bugs_root_present"] += 1

        weights, debug = compute_weights_for_bug(diff_file_churn, root_files, alpha=ALPHA)
        if debug.get("root_mapped_count", 0) > 0:
            diag["bugs_root_mapped"] += 1
        elif root_files:
            diag["bugs_root_not_mapped"] += 1

        repo = extract_repo(url)
        issue_number = extract_issue_number(url)

        # raw count：这个 bug 触及的所有文件（去重）
        touched_files = set(weights.keys())
        for fpath in touched_files:
            raw_count_global[fpath] += 1
            raw_count_by_project[repo][fpath] += 1

        # weighted sum
        for fpath, w in weights.items():
            weighted_sum_global[fpath] += w
            weighted_sum_by_project[repo][fpath] += w

        # per-issue 记录
        per_issue_records.append(
            {
                "url": url,
                "repo": repo,
                "issue_number": issue_number,
                "alpha": ALPHA,
                "diff_files": sorted(touched_files),
                "file_weights": [{"file_path": f, "weight": weights[f]} for f in sorted(weights.keys())],
                "root_files_input": [normalize_path(x) for x in root_files if x],
                "root_files_mapped": debug.get("root_mapped_files", []),
                "diff_file_count": debug.get("diff_file_count", 0),
            }
        )

    # 输出 1：全局文件分布（weighted + raw）
    global_out = {
        "metadata": {
            "alpha": ALPHA,
            "total_bugs": diag["total_bugs"],
            "bugs_with_diff": diag["bugs_with_diff"],
            "bugs_no_diff": diag["bugs_no_diff"],
            "bugs_root_present": diag["bugs_root_present"],
            "bugs_root_mapped": diag["bugs_root_mapped"],
            "bugs_root_not_mapped": diag["bugs_root_not_mapped"],
        },
        "files": [
            {
                "file_path": fpath,
                "weighted_bug_sum": float(weighted_sum_global[fpath]),
                "raw_bug_count": int(raw_count_global[fpath]),
            }
            for fpath, _ in weighted_sum_global.most_common()
        ],
    }
    out1 = Path("data/bug_file_distribution_weighted_alpha0.8.json")
    out1.write_text(json.dumps(global_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # 输出 2：按项目文件分布
    projects_out: Dict[str, Any] = {}
    for repo, counter in weighted_sum_by_project.items():
        files_sorted = counter.most_common()
        projects_out[repo] = {
            "bug_count_with_diff": int(sum(1 for r in per_issue_records if r["repo"] == repo)),
            "files": [
                {
                    "file_path": fpath,
                    "weighted_bug_sum": float(weighted_sum_by_project[repo][fpath]),
                    "raw_bug_count": int(raw_count_by_project[repo][fpath]),
                }
                for fpath, _ in files_sorted
            ],
        }

    out2 = Path("data/bug_file_distribution_weighted_alpha0.8_by_project.json")
    out2.write_text(
        json.dumps(
            {
                "metadata": global_out["metadata"],
                "project_count": len(projects_out),
                "projects": projects_out,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 输出 3：per-issue 权重明细
    out3 = Path("data/bug_file_weights_per_issue_alpha0.8.json")
    out3.write_text(
        json.dumps(
            {
                "metadata": global_out["metadata"],
                "records": per_issue_records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 控制台概要
    print("\n完成！输出文件：")
    print(f"  1) {out1}")
    print(f"  2) {out2}")
    print(f"  3) {out3}")

    # Top 10 预览（按 weighted_sum）
    print("\nTop 10 文件（按 weighted_bug_sum 递减）：")
    for entry in global_out["files"][:10]:
        print(f"  {entry['file_path']}  weight_sum={entry['weighted_bug_sum']:.2f}  raw={entry['raw_bug_count']}")

    # sanity: 权重总和应接近 bugs_with_diff
    total_weight = sum(weighted_sum_global.values())
    print(f"\n[Sanity] 全局权重和: {total_weight:.2f}（应约等于有diff的bug数 {diag['bugs_with_diff']}）")


if __name__ == "__main__":
    main()




