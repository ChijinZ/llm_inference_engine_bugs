#!/usr/bin/env python3
"""
统计 8847 个 bug 的 diff 涉及到哪些文件，并输出：
1）按“同一文件被多少个 bug 修改”递减排序的统计结果（用于画 aiberg 图）
2）每个 issue / PR 对应的文件路径列表（文件名 + 路径）
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Any, List, Set


def ensure_utf8_on_windows() -> None:
    """在 Windows 下强制使用 UTF-8 输出，避免编码问题。"""
    if sys.platform == "win32":
        import codecs

        sys.stdout = codecs.getwriter("utf-8")(sys.stdout.buffer, "strict")
        sys.stderr = codecs.getwriter("utf-8")(sys.stderr.buffer, "strict")


def parse_diff_files(diff_content: str) -> List[str]:
    """
    从 git diff 文本中解析出被修改的文件路径（使用 b/ 路径）。

    返回去重后的文件路径列表。
    """
    if not diff_content or diff_content == "no_diff_available":
        return []

    file_pattern = r"^diff --git a/(.+?) b/(.+?)$"
    files = re.findall(file_pattern, diff_content, re.MULTILINE)

    result: Set[str] = set()
    for old_path, new_path in files:
        # 以新路径为主；处理重命名等情况
        path = new_path or old_path
        # 过滤掉明显非源码文件（可按需调整，这里先不过滤）
        result.add(path)

    return sorted(result)


def extract_issue_number(url: str) -> str:
    """
    从 GitHub URL 中提取 PR / issue 号（最后一段路径）。
    例如：https://github.com/vllm-project/vllm/pull/9285 -> "9285"
    """
    try:
        tail = url.rstrip("/").split("/")[-1]
        return tail
    except Exception:
        return ""


def extract_repo(url: str) -> str:
    """
    从 GitHub URL 中提取仓库名：owner/repo
    """
    try:
        idx = url.index("github.com/")
        parts = url[idx + len("github.com/") :].split("/")
        if len(parts) >= 2:
            return f"{parts[0]}/{parts[1]}"
    except Exception:
        pass
    return "unknown/unknown"


def analyze_bug_files(input_file: str) -> None:
    """主入口：统计文件分布和 issue -> 文件映射。"""
    ensure_utf8_on_windows()

    print("正在加载数据文件...")
    path = Path(input_file)
    with path.open("r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)

    bugs: Dict[str, Any] = data.get("bugs", {})
    print(f"总 bug 数: {len(bugs):,}")

    file_bug_count: Counter[str] = Counter()
    issues_files: List[Dict[str, Any]] = []

    processed = 0
    for url, bug_info in bugs.items():
        processed += 1
        if processed % 1000 == 0:
            print(f"  已处理: {processed:,}/{len(bugs):,}")

        diff = bug_info.get("diff")
        files = parse_diff_files(diff)
        if not files:
            continue

        # 1) 按“文件被多少个不同 bug 触及”计数（同一 bug 修改同一文件多次只算 1 次）
        for fpath in set(files):
            file_bug_count[fpath] += 1

        # 2) 记录 issue -> 文件列表
        issue_number = extract_issue_number(url)
        repo = extract_repo(url)
        issues_files.append(
            {
                "url": url,
                "repo": repo,
                "issue_number": issue_number,
                "file_count": len(files),
                "files": files,
            }
        )

    print("\n统计完成。正在生成结果 ...")

    # 输出 1：按文件 bug 数量排序
    sorted_files = sorted(
        file_bug_count.items(), key=lambda x: x[1], reverse=True
    )
    file_dist_output = {
        "total_bugs": len(bugs),
        "total_files": len(sorted_files),
        "files": [
            {"file_path": fpath, "bug_count": count}
            for fpath, count in sorted_files
        ],
    }

    out1 = Path("data/bug_file_distribution.json")
    out1.write_text(
        json.dumps(file_dist_output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 输出 2：每个 issue / PR 的文件列表
    issues_output = {
        "total_bugs": len(bugs),
        "records": issues_files,
    }
    out2 = Path("data/bug_files_per_issue.json")
    out2.write_text(
        json.dumps(issues_output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 控制台打印概要
    print(f"\n📁 唯一文件总数: {len(sorted_files):,}")
    print("📈 Top 10 bug 最多的文件:")
    for fpath, count in sorted_files[:10]:
        print(f"  {fpath}  -->  {count} bugs")

    print("\n✅ 结果文件：")
    print(f"  1) 按文件统计: {out1}")
    print(f"  2) issue->文件映射: {out2}")


if __name__ == "__main__":
    analyze_bug_files("data/filtered_bugs_with_diffs.json")


