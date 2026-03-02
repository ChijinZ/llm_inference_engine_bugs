#!/usr/bin/env python3
"""
按项目维度统计 diff 涉及到的文件分布：
1）每个项目内部：文件被多少个 bug 修改（递减排序）
2）复用已有的 issue->文件映射（bug_files_per_issue.json 中已经带 repo 字段）
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Any, List


def ensure_utf8_on_windows() -> None:
    if sys.platform == "win32":
        import codecs

        sys.stdout = codecs.getwriter("utf-8")(sys.stdout.buffer, "strict")
        sys.stderr = codecs.getwriter("utf-8")(sys.stderr.buffer, "strict")


def analyze_by_project(
    bug_files_per_issue_path: str = "data/bug_files_per_issue.json",
) -> None:
    """基于 bug_files_per_issue.json，按项目统计文件分布。"""
    ensure_utf8_on_windows()

    path = Path(bug_files_per_issue_path)
    print(f"正在加载 {path} ...")
    with path.open("r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)

    records: List[Dict[str, Any]] = data.get("records", [])
    total_bugs = data.get("total_bugs", len(records))
    print(f"总记录数: {len(records):,}，总 bug 数(原始统计): {total_bugs:,}")

    # 每个项目内部：文件 -> bug 计数（同一 issue 修改同一文件多次只算 1 次）
    project_file_counts: Dict[str, Counter] = defaultdict(Counter)
    # 每个项目的 bug 数
    project_bug_counts: Counter = Counter()

    for idx, rec in enumerate(records):
        if (idx + 1) % 1000 == 0:
            print(f"  已处理: {idx + 1:,}/{len(records):,}")

        repo = rec.get("repo", "unknown/unknown")
        files = rec.get("files", []) or []

        # 统计项目的 bug 数
        project_bug_counts[repo] += 1

        # 统计“该项目下，每个文件被多少个 bug 遇到”
        unique_files = set(files)
        for fpath in unique_files:
            project_file_counts[repo][fpath] += 1

    print("\n统计完成，正在生成按项目的文件分布 ...")

    projects_output: Dict[str, Any] = {}
    for repo, file_counter in project_file_counts.items():
        sorted_files = sorted(
            file_counter.items(), key=lambda x: x[1], reverse=True
        )
        projects_output[repo] = {
            "bug_count": project_bug_counts[repo],
            "total_files": len(sorted_files),
            "files": [
                {"file_path": fpath, "bug_count": count}
                for fpath, count in sorted_files
            ],
        }

    out_path = Path("data/bug_file_distribution_by_project.json")
    out_path.write_text(
        json.dumps(
            {
                "total_bugs": total_bugs,
                "project_count": len(projects_output),
                "projects": projects_output,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 控制台上给出每个项目 Top 5 文件概览
    print(f"\n✅ 按项目的文件分布已保存到: {out_path}")
    print("\n各项目 Top 5 文件预览：")
    for repo, info in projects_output.items():
        print(f"\n[{repo}]  bug 数: {info['bug_count']}, 文件数: {info['total_files']}")
        for entry in info["files"][:5]:
            print(f"  {entry['file_path']}  -->  {entry['bug_count']} bugs")


if __name__ == "__main__":
    analyze_by_project()


