#!/usr/bin/env python3
"""
对比当前统计结果与图表中显示的数字
"""

import json
from pathlib import Path
from collections import defaultdict
import re


def extract_project_name(url):
    """Extract simplified project name from GitHub URL."""
    match = re.search(r'github\.com/([^/]+/[^/]+)', url)
    if match:
        org_repo = match.group(1)
        if org_repo == "vllm-project/vllm":
            return "vllm"
        elif org_repo == "ggml-org/llama.cpp":
            return "llama.cpp"
        elif org_repo == "deepspeedai/DeepSpeed":
            return "DeepSpeed"
        elif org_repo == "NVIDIA/TensorRT-LLM":
            return "TensorRT-LLM"
        elif org_repo == "huggingface/text-generation-inference":
            return "TGI"
        elif org_repo == "mlc-ai/mlc-llm":
            return "mlc-llm"
        else:
            repo_name = org_repo.split('/')[-1]
            return repo_name
    return "Unknown"


def categorize_bug_status(bug_data):
    """Same categorization logic as bug_status_plot.py"""
    status = bug_data.get("status", "")
    pr_status = bug_data.get("pr_status", "")
    
    if status == "fixed" and pr_status == "Merged":
        return "Confirmed and Fixed"
    elif status == "not_confirmed":
        return "Not Confirmed"
    else:
        return "Confirmed and Ongoing Fixing"


def main():
    print("=" * 80)
    print("对比当前统计与图表显示的数字")
    print("=" * 80)
    
    # Chart numbers from image description
    chart_numbers = {
        "llama.cpp": 6399,
        "vllm": 8084,
        "DeepSpeed": 3945,
        "mlc-llm": 1503,
        "TensorRT-LLM": 3380,
        "TGI": 1671
    }
    
    # Load data
    data_file = Path("data/final_bug_results_with_root_cause_completed_symptom.json")
    if not data_file.exists():
        print(f"错误: 找不到文件 {data_file}")
        return
    
    print(f"\n加载数据文件: {data_file}")
    with open(data_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"总记录数: {len(data):,}")
    
    # Apply same filter as chart script
    bug_related_data = {
        k: v
        for k, v in data.items() if v.get("is_bug_related") == True
        and v.get("symptom") != "Feature Request"
    }
    
    print(f"过滤后记录数: {len(bug_related_data):,}")
    print(f"过滤条件: is_bug_related == True AND symptom != 'Feature Request'")
    
    # Group by project
    project_stats = defaultdict(lambda: {
        "Not Confirmed": 0,
        "Confirmed and Ongoing Fixing": 0,
        "Confirmed and Fixed": 0
    })
    
    for url, bug_data in bug_related_data.items():
        project_name = extract_project_name(url)
        category = categorize_bug_status(bug_data)
        project_stats[project_name][category] += 1
    
    # Compare
    print("\n" + "=" * 80)
    print("对比结果")
    print("=" * 80)
    
    project_order = ["llama.cpp", "vllm", "DeepSpeed", "mlc-llm", "TensorRT-LLM", "TGI"]
    
    for project in project_order:
        if project in project_stats:
            current_total = sum(project_stats[project].values())
            chart_total = chart_numbers.get(project, 0)
            
            print(f"\n{project}:")
            print(f"  图表显示: n={chart_total}")
            print(f"  当前统计: n={current_total}")
            
            if current_total == chart_total:
                print(f"  [一致]")
            else:
                diff = current_total - chart_total
                print(f"  [差异] 相差 {diff:+d} 条记录")
                if abs(diff) > 0:
                    print(f"  可能原因: 数据文件已更新，或过滤条件有变化")
            
            # Show breakdown
            stats = project_stats[project]
            print(f"  详细分布:")
            print(f"    未确认: {stats['Not Confirmed']} ({stats['Not Confirmed']/current_total*100:.1f}%)")
            print(f"    已确认且正在修复: {stats['Confirmed and Ongoing Fixing']} ({stats['Confirmed and Ongoing Fixing']/current_total*100:.1f}%)")
            print(f"    已确认且已修复: {stats['Confirmed and Fixed']} ({stats['Confirmed and Fixed']/current_total*100:.1f}%)")
    
    print("\n" + "=" * 80)
    print("可能的原因:")
    print("1. 数据文件在图表生成后可能被更新")
    print("2. 图表生成时使用的数据文件版本不同")
    print("3. 过滤条件可能有细微差异")
    print("=" * 80)


if __name__ == "__main__":
    main()
