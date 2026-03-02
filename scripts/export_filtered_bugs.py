#!/usr/bin/env python3
"""
导出过滤后的Bug数据脚本
将满足图表统计条件的bug数据保存到新的JSON文件中

过滤条件：
- is_bug_related == True
- status == "fixed"
- pr_status == "Merged"
- symptom != "Feature Request"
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


def filter_bug_data(data):
    """
    Filter bug data based on the same criteria used in symptom_distribution_plot.py
    
    Returns:
        dict: Filtered bug data with the same structure as input
    """
    # Apply the same filtering conditions as in symptom_distribution_plot.py
    filtered_data = {
        k: v
        for k, v in data.items()
        if v.get("is_bug_related") == True
        and v.get("status") == "fixed"
        and v.get("pr_status") == "Merged"
        and v.get("symptom") != "Feature Request"
    }
    
    return filtered_data


def generate_statistics(filtered_data):
    """Generate statistics for the filtered data."""
    stats = {
        'total_bugs': len(filtered_data),
        'by_project': Counter(),
        'by_symptom': Counter(),
        'by_confidence_range': Counter(),
        'with_root_cause': 0,
        'without_root_cause': 0
    }
    
    for url, bug_data in filtered_data.items():
        # Project distribution
        project = extract_project_name(url)
        stats['by_project'][project] += 1
        
        # Symptom distribution
        symptom = bug_data.get("symptom", "Unknown")
        stats['by_symptom'][symptom] += 1
        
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
    
    return stats


def save_filtered_data(filtered_data, output_file, statistics=None):
    """Save filtered data to JSON file with optional statistics."""
    output_data = {
        'metadata': {
            'generated_at': datetime.now().isoformat(),
            'description': 'Filtered bug data matching chart criteria',
            'filter_criteria': {
                'is_bug_related': True,
                'status': 'fixed',
                'pr_status': 'Merged',
                'exclude_symptom': 'Feature Request'
            },
            'total_records': len(filtered_data)
        }
    }
    
    # Add statistics if provided
    if statistics:
        output_data['metadata']['statistics'] = {
            'total_bugs': statistics['total_bugs'],
            'by_project': dict(statistics['by_project']),
            'by_symptom': dict(statistics['by_symptom']),
            'by_confidence_range': dict(statistics['by_confidence_range']),
            'with_root_cause': statistics['with_root_cause'],
            'without_root_cause': statistics['without_root_cause']
        }
    
    # Add the filtered bug data
    output_data['bugs'] = filtered_data
    
    # Save to file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    return output_data


def print_summary(filtered_data, statistics):
    """Print summary of filtered data."""
    print("=" * 80)
    print("过滤后的Bug数据统计")
    print("=" * 80)
    print(f"\n总记录数: {statistics['total_bugs']:,} 个")
    print(f"\n按项目分布:")
    for project, count in sorted(statistics['by_project'].items(), 
                                 key=lambda x: x[1], reverse=True):
        percentage = count / statistics['total_bugs'] * 100
        print(f"  {project}: {count:,} 个 ({percentage:.1f}%)")
    
    print(f"\n按症状分布 (Top 10):")
    for symptom, count in statistics['by_symptom'].most_common(10):
        percentage = count / statistics['total_bugs'] * 100
        print(f"  {symptom}: {count:,} 个 ({percentage:.1f}%)")
    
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
    output_file = Path("data/filtered_bugs_chart_criteria.json")
    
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
    print("  条件2: status == 'fixed'")
    print("  条件3: pr_status == 'Merged'")
    print("  条件4: symptom != 'Feature Request'")
    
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
    print("  - metadata: 元数据和统计信息")
    print("  - bugs: 过滤后的bug数据（原始结构保持不变）")
    print("\n完成!")


if __name__ == "__main__":
    main()
