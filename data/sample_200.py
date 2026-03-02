#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Randomly sample 200 entries from a large dict-style JSON dataset.

Input:
  ../data/final_bug_results_with_root_cause_completed_symptom.json

Output:
  ../data/final_bug_results_sample_200.json
"""

import json
import random
from pathlib import Path


def main():
    # 固定随机种子，保证可复现
    random.seed(42)

    # 脚本所在目录：/scripts
    script_dir = Path(__file__).resolve().parent

    # 数据文件路径：/data/xxx.json
    input_path = script_dir.parent / "data" / "final_bug_results_with_root_cause_completed_symptom.json"
    output_path = script_dir.parent / "data" / "final_bug_results_sample_200.json"

    # 读取数据（整体是一个 dict）
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise TypeError("Expected top-level JSON object to be a dict")

    if len(data) < 200:
        raise ValueError(f"Dataset only contains {len(data)} entries, less than 200")

    # 随机抽取 200 个 key
    sampled_keys = random.sample(list(data.keys()), 200)

    # 重新构造子数据集（保持原始结构）
    sampled_data = {k: data[k] for k in sampled_keys}

    # 写出样本数据
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(sampled_data, f, ensure_ascii=False, indent=2)

    print(f"✔ Sampled 200 entries")
    print(f"✔ Output saved to: {output_path}")


if __name__ == "__main__":
    main()
