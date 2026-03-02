#!/usr/bin/env python3
"""
导出Bug状态数据脚本
将满足bug状态图表统计条件的数据保存到新的JSON文件中

过滤条件：
- is_bug_related == True
- symptom != "Feature Request"

状态分类：
- "Confirmed and Fixed": status == "fixed" and pr_status == "Merged"
- "Not Confirmed": status == "not_confirmed"
- "Confirmed and Ongoing Fixing": 其他所有情况
"""

import json
import re
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime


def extract_project_name(url):
    """Extract simplified project name from GitHub URL."""
    match = re.search(r'github\.com/([^/]+/[^/]+)', url)
    if match:
        org_repo = match.group(1)
        # Simplify project names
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
    """
    Categorize bug status based on the same rules as bug_status_plot.py:
    1. Confirmed and Fixed: status == "fixed" and pr_status == "Merged"
    2. Not Confirmed: status == "not_confirmed" 
    3. Confirmed and Ongoing Fixing: everything else
    """
    status = bug_data.get("status", "")
    pr_status = bug_data.get("pr_status", "")
    
    if status == "fixed" and pr_status == "Merged":
        return "Confirmed and Fixed"
    elif status == "not_confirmed":
        return "Not Confirmed"
    else:
        return "Confirmed and Ongoing Fixing"


def filter_bug_data(data):
    """
    Filter bug data based on the same criteria used in bug_status_plot.py
    
    Returns:
        dict: Filtered bug data with the same structure as input
    """
    # Apply the same filtering conditions as in bug_status_plot.py
    filtered_data = {
        k: v
        for k, v in data.items()
        if v.get("is_bug_related") == True
        and v.get("symptom") != "Feature Request"
    }
    
    return filtered_data


def generate_statistics(filtered_data):
    """Generate statistics for the filtered data."""
    stats = {
        'total_bugs': len(filtered_data),
        'by_project': defaultdict(lambda: {
            'Not Confirmed': 0,
            'Confirmed and Ongoing Fixing': 0,
            'Confirmed and Fixed': 0,
            'total': 0
        }),
        'by_status_category': Counter(),
        'by_confidence_range': Counter(),
        'with_root_cause': 0,
        'without_root_cause': 0
    }
    
    for url, bug_data in filtered_data.items():
        # Project and status category
        project = extract_project_name(url)
        status_category = categorize_bug_status(bug_data)
        
        stats['by_project'][project][status_category] += 1
        stats['by_project'][project]['total'] += 1
        stats['by_status_category'][status_category] += 1
        
        # Confidence range
        confidence = bug_data.get("confidence_for_bug_related", 0)
        if confidence >= 0.9:
            stats['by_confidence_range']['High (>=0.9)'] += 1
        elif confidence >= 0.7:
            stats['by_confidence_range']['Medium (0.7-0.9)'] += 1
        else:
            stats['by_confidence_range']['Low (<0.7)'] += 1
        
        # Root cause analysis
        if 'root_causes' in bug_data and bug_data['root_causes']:
            stats['with_root_cause'] += 1
        else:
            stats['without_root_cause'] += 1
    
    # Convert defaultdict to dict for JSON serialization
    stats['by_project'] = {
        k: dict(v) for k, v in stats['by_project'].items()
    }
    
    return stats


def save_filtered_data(filtered_data, output_file, statistics=None):
    """Save filtered data to JSON file with optional statistics."""
    output_data = {
        'metadata': {
            'generated_at': datetime.now().isoformat(),
            'description': 'Filtered bug data matching bug status chart criteria',
            'filter_criteria': {
                'is_bug_related': True,
                'exclude_symptom': 'Feature Request'
            },
            'status_categories': {
                'Confirmed and Fixed': 'status == "fixed" and pr_status == "Merged"',
                'Not Confirmed': 'status == "not_confirmed"',
                'Confirmed and Ongoing Fixing': 'all other cases'
            },
            'total_records': len(filtered_data)
        }
    }
    
    # Add statistics if provided
    if statistics:
        output_data['metadata']['statistics'] = {
            'total_bugs': statistics['total_bugs'],
            'by_project': statistics['by_project'],
            'by_status_category': dict(statistics['by_status_category']),
            'by_confidence_range': dict(statistics['by_confidence_range']),
            'with_root_cause': statistics['with_root_cause'],
            'without_root_cause': statistics['without_root_cause']
        }
        
        # Calculate percentages for each project
        for project, project_stats in statistics['by_project'].items():
            total = project_stats['total']
            if total > 0:
                project_stats['percentages'] = {
                    'Not Confirmed': project_stats['Not Confirmed'] / total * 100,
                    'Confirmed and Ongoing Fixing': project_stats['Confirmed and Ongoing Fixing'] / total * 100,
                    'Confirmed and Fixed': project_stats['Confirmed and Fixed'] / total * 100
                }
    
    # Add the filtered bug data with status category
    output_data['bugs'] = {}
    for url, bug_data in filtered_data.items():
        bug_entry = bug_data.copy()
        bug_entry['status_category'] = categorize_bug_status(bug_data)
        output_data['bugs'][url] = bug_entry
    
    # Save to file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    return output_data


def print_summary(filtered_data, statistics):
    """Print summary of filtered data."""
    print("=" * 80)
    print("Bug状态数据统计")
    print("=" * 80)
    print(f"\n总记录数: {statistics['total_bugs']:,} 个")
    
    print(f"\n按状态分类分布:")
    for status_cat, count in sorted(statistics['by_status_category'].items(), 
                                    key=lambda x: x[1], reverse=True):
        percentage = count / statistics['total_bugs'] * 100
        print(f"  {status_cat}: {count:,} 个 ({percentage:.1f}%)")
    
    print(f"\n按项目分布:")
    # Sort projects by total bugs
    sorted_projects = sorted(statistics['by_project'].items(), 
                            key=lambda x: x[1]['total'], reverse=True)
    
    for project, project_stats in sorted_projects:
        total = project_stats['total']
        print(f"\n  {project} (总计: {total:,} 个):")
        print(f"    未确认: {project_stats['Not Confirmed']:,} 个 "
              f"({project_stats['Not Confirmed']/total*100:.1f}%)")
        print(f"    已确认且正在修复: {project_stats['Confirmed and Ongoing Fixing']:,} 个 "
              f"({project_stats['Confirmed and Ongoing Fixing']/total*100:.1f}%)")
        print(f"    已确认且已修复: {project_stats['Confirmed and Fixed']:,} 个 "
              f"({project_stats['Confirmed and Fixed']/total*100:.1f}%)")
    
    print(f"\n按置信度分布:")
    for conf_range, count in sorted(statistics['by_confidence_range'].items()):
        percentage = count / statistics['total_bugs'] * 100
        print(f"  {conf_range}: {count:,} 个 ({percentage:.1f}%)")
    
    print(f"\n根因分析覆盖:")
    total = statistics['with_root_cause'] + statistics['without_root_cause']
    if total > 0:
        print(f"  有根因分析: {statistics['with_root_cause']:,} 个 "
              f"({statistics['with_root_cause']/total*100:.1f}%)")
        print(f"  无根因分析: {statistics['without_root_cause']:,} 个 "
              f"({statistics['without_root_cause']/total*100:.1f}%)")


def main():
    """Main function."""
    # Define file paths
    input_file = Path("data/final_bug_results_with_root_cause_completed_symptom.json")
    output_file = Path("data/filtered_bugs_status_chart.json")
    
    print("正在加载数据文件...")
    print(f"输入文件: {input_file}")
    
    # Load data
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"成功加载 {len(data):,} 条记录")
    except FileNotFoundError:
        print(f"错误: 找不到文件 {input_file}")
        return
    except json.JSONDecodeError as e:
        print(f"错误: JSON解析失败 - {e}")
        return
    
    # Filter data
    print("\n正在应用过滤条件...")
    print("  条件1: is_bug_related == True")
    print("  条件2: symptom != 'Feature Request'")
    
    filtered_data = filter_bug_data(data)
    print(f"过滤后剩余: {len(filtered_data):,} 条记录")
    
    # Generate statistics
    print("\n正在生成统计信息...")
    statistics = generate_statistics(filtered_data)
    
    # Print summary
    print_summary(filtered_data, statistics)
    
    # Save filtered data
    print(f"\n正在保存到文件: {output_file}")
    output_data = save_filtered_data(filtered_data, output_file, statistics)
    
    print(f"\n成功保存 {len(filtered_data):,} 条记录到 {output_file}")
    print(f"文件大小: {output_file.stat().st_size / 1024 / 1024:.2f} MB")
    print("\n文件结构:")
    print("  - metadata: 元数据、过滤条件、状态分类规则和统计信息")
    print("  - bugs: 过滤后的bug数据，每个bug包含'status_category'字段")
    print("\n状态分类说明:")
    print("  - 'Confirmed and Fixed': status == 'fixed' and pr_status == 'Merged'")
    print("  - 'Not Confirmed': status == 'not_confirmed'")
    print("  - 'Confirmed and Ongoing Fixing': 其他所有情况")
    print("\n完成!")


if __name__ == "__main__":
    main()
