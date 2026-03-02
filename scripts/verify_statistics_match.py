#!/usr/bin/env python3
"""
验证导出脚本和图表脚本的统计结果是否一致
"""

import json
import re
from pathlib import Path
from collections import defaultdict, Counter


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


def load_and_process_like_chart_script(file_path):
    """Process data exactly like bug_status_plot.py does"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Same filter as bug_status_plot.py
    bug_related_data = {
        k: v
        for k, v in data.items() if v.get("is_bug_related") == True
        and v.get("symptom") != "Feature Request"
    }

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

    return project_stats, len(bug_related_data)


def main():
    print("=" * 80)
    print("验证统计结果一致性")
    print("=" * 80)
    
    # Try both possible paths
    paths_to_try = [
        Path("data/final_bug_results_with_root_cause_completed_symptom.json"),
        Path("../data/final_bug_results_with_root_cause_completed_symptom.json"),
    ]
    
    data_file = None
    for path in paths_to_try:
        if path.exists():
            data_file = path
            break
    
    if not data_file:
        print("错误: 找不到数据文件")
        return
    
    print(f"\n使用数据文件: {data_file}")
    print(f"文件大小: {data_file.stat().st_size / 1024 / 1024:.2f} MB")
    
    # Process like chart script
    print("\n正在处理数据（使用图表脚本的逻辑）...")
    project_stats, total_count = load_and_process_like_chart_script(data_file)
    
    print(f"\n总记录数: {total_count:,}")
    print(f"\n按项目统计:")
    print("-" * 80)
    
    # Sort by total
    project_totals = {
        project: sum(stats.values())
        for project, stats in project_stats.items()
    }
    sorted_projects = sorted(project_totals.items(), key=lambda x: x[1], reverse=True)
    
    for project, total in sorted_projects:
        stats = project_stats[project]
        print(f"\n{project}:")
        print(f"  总计: {total:,}")
        print(f"  未确认: {stats['Not Confirmed']:,} ({stats['Not Confirmed']/total*100:.1f}%)")
        print(f"  已确认且正在修复: {stats['Confirmed and Ongoing Fixing']:,} ({stats['Confirmed and Ongoing Fixing']/total*100:.1f}%)")
        print(f"  已确认且已修复: {stats['Confirmed and Fixed']:,} ({stats['Confirmed and Fixed']/total*100:.1f}%)")
    
    # Compare with exported file if it exists
    exported_file = Path("data/filtered_bugs_status_chart.json")
    if exported_file.exists():
        print("\n" + "=" * 80)
        print("对比导出文件中的统计信息")
        print("=" * 80)
        
        with open(exported_file, 'r', encoding='utf-8') as f:
            exported_data = json.load(f)
        
        exported_stats = exported_data['metadata']['statistics']
        exported_projects = exported_stats['by_project']
        
        print(f"\n导出文件总记录数: {exported_stats['total_bugs']:,}")
        print(f"当前处理总记录数: {total_count:,}")
        
        if exported_stats['total_bugs'] == total_count:
            print("[OK] 总记录数一致")
        else:
            print(f"[DIFF] 总记录数不一致！差异: {abs(exported_stats['total_bugs'] - total_count)}")
        
        print("\n按项目对比:")
        for project in sorted_projects:
            project_name = project[0]
            if project_name in exported_projects:
                exported_project = exported_projects[project_name]
                current_stats = project_stats[project_name]
                
                print(f"\n{project_name}:")
                print(f"  导出文件总计: {exported_project['total']:,}")
                print(f"  当前处理总计: {sum(current_stats.values()):,}")
                
                if exported_project['total'] == sum(current_stats.values()):
                    print("  [OK] 总数一致")
                else:
                    print(f"  [DIFF] 总数不一致！")
                
                # Compare each category
                for category in ['Not Confirmed', 'Confirmed and Ongoing Fixing', 'Confirmed and Fixed']:
                    exported_count = exported_project.get(category, 0)
                    current_count = current_stats.get(category, 0)
                    if exported_count == current_count:
                        print(f"  [OK] {category}: {current_count:,}")
                    else:
                        print(f"  [DIFF] {category}: 导出={exported_count:,}, 当前={current_count:,}, 差异={abs(exported_count - current_count)}")
            else:
                print(f"\n{project_name}: 在导出文件中未找到")
    
    print("\n" + "=" * 80)
    print("验证完成")
    print("=" * 80)


if __name__ == "__main__":
    main()
