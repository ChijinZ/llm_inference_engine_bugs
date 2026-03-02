#!/usr/bin/env python3
"""
基于 bug_files_per_issue.json 生成按项目 & 按文件分组的结构：

{
  "total_bugs": ...,
  "project_count": ...,
  "projects": {
    "owner/repo": {
      "bug_count": <该项目的 bug 数>,
      "file_count": <该项目涉及的唯一文件数>,
      "files": [
        {
          "file_path": "vllm/config.py",
          "bug_count": 225,      # 有多少不同 issue/PR 触及该文件
          "records": [
            {
              "url": "...",
              "issue_number": "...",
              "file_count": <该 issue 的文件数量>,
              "files": [...同 bug_files_per_issue.json...]
            },
            ...
          ]
        },
        ...
      ]
    },
    ...
  }
}

特点：
- 先按项目分组
- 每个项目内，按文件被 bug 数量递减排序
- 同一文件下的 issue 记录集中在一起，方便可视化（aiberg / sankey 等）
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Any, List


def ensure_utf8_on_windows() -> None:
    if sys.platform == "win32":
        import codecs

        sys.stdout = codecs.getwriter("utf-8")(sys.stdout.buffer, "strict")
        sys.stderr = codecs.getwriter("utf-8")(sys.stderr.buffer, "strict")


def group_by_project_and_file(
    input_path: str = "data/bug_files_per_issue.json",
) -> None:
    """按项目 & 文件分组 issue->文件结构。"""
    ensure_utf8_on_windows()

    path = Path(input_path)
    print(f"正在加载 {path} ...")
    with path.open("r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)

    records: List[Dict[str, Any]] = data.get("records", [])
    total_bugs = data.get("total_bugs", len(records))
    print(f"总记录数: {len(records):,}，总 bug 数(原始统计): {total_bugs:,}")

    # projects[repo]["bugs"] = 该 repo 底下的所有记录列表
    projects_raw: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        if (idx + 1) % 1000 == 0:
            print(f"  已处理: {idx + 1:,}/{len(records):,}")
        repo = rec.get("repo", "unknown/unknown")
        projects_raw[repo].append(rec)

    # 进一步在每个项目内按文件分组
    projects_out: Dict[str, Any] = {}
    for repo, recs in projects_raw.items():
        # file -> list of records (issues) touching this file
        file_to_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for rec in recs:
            files = rec.get("files", []) or []
            unique_files = set(files)
            for fpath in unique_files:
                file_to_records[fpath].append(rec)

        # 构造输出结构，并按 bug_count 递减排序
        file_entries: List[Dict[str, Any]] = []
        for fpath, rec_list in file_to_records.items():
            file_entries.append(
                {
                    "file_path": fpath,
                    "bug_count": len(rec_list),
                    "records": rec_list,
                }
            )

        file_entries.sort(key=lambda x: x["bug_count"], reverse=True)

        projects_out[repo] = {
            "bug_count": len(recs),
            "file_count": len(file_entries),
            "files": file_entries,
        }

    out_path = Path("data/bug_files_grouped_by_project_and_file.json")
    out_path.write_text(
        json.dumps(
            {
                "total_bugs": total_bugs,
                "project_count": len(projects_out),
                "projects": projects_out,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\n✅ 已生成按项目 & 文件分组的结构: {out_path}")
    print("\n每个项目示例 Top 3 文件：")
    for repo, info in projects_out.items():
        print(f"\n[{repo}] bug 数: {info['bug_count']}, 文件数: {info['file_count']}")
        for entry in info["files"][:3]:
            print(f"  {entry['file_path']}  -->  {entry['bug_count']} bugs")


if __name__ == "__main__":
    group_by_project_and_file()






