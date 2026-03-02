#!/usr/bin/env python3
"""
Bug数据分析脚本
进行全面的bug数据分析，包括：
- 基本统计信息
- 状态分布分析
- 置信度分析
- 项目间比较
- 症状分布分析
- 根因分析
"""

import json
import os
from collections import defaultdict, Counter
from datetime import datetime
from typing import Dict, List, Any
import matplotlib.pyplot as plt
import numpy as np

def load_json_file(file_path: str) -> Dict:
    """加载JSON文件"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"加载文件 {file_path} 失败: {e}")
        return {}

def extract_project_name(url: str) -> str:
    """从GitHub URL中提取项目名"""
    try:
        if 'github.com' not in url:
            return 'unknown'
        parts = url.split('github.com/')[1].split('/')
        if len(parts) >= 2:
            return f"{parts[0]}/{parts[1]}"
    except:
        pass
    return 'unknown'

def analyze_basic_stats(data: Dict) -> Dict:
    """基本统计分析"""
    stats = {
        'total_bugs': 0,
        'by_project': defaultdict(int),
        'by_status': defaultdict(int),
        'by_pr_status': defaultdict(int),
        'confidence_scores': [],
        'bugs_with_root_cause': 0,
        'projects': set()
    }

    for url, bug in data.items():
        if url == 'metadata':
            continue

        stats['total_bugs'] += 1

        # 项目统计
        project = extract_project_name(url)
        stats['projects'].add(project)
        stats['by_project'][project] += 1

        # 状态统计
        status = bug.get('status', 'unknown')
        stats['by_status'][status] += 1

        # PR状态统计
        pr_status = bug.get('pr_status')
        if pr_status:
            stats['by_pr_status'][pr_status] += 1

        # 置信度统计
        confidence = bug.get('confidence_for_bug_related', 0)
        stats['confidence_scores'].append(confidence)

        # 根因统计
        if 'root_causes' in bug and bug['root_causes']:
            stats['bugs_with_root_cause'] += 1

    return stats

def analyze_symptoms(symptom_data: Dict) -> Dict:
    """症状分析"""
    if not symptom_data or 'statistics' not in symptom_data:
        return {}

    symptom_stats = symptom_data['statistics']

    # 项目症状分布
    project_symptoms = {}
    for project, proj_data in symptom_stats.get('repository_distribution', {}).items():
        if 'symptoms' in proj_data:
            project_symptoms[project] = proj_data['symptoms']

    # 总体症状分布
    overall_symptoms = symptom_stats.get('symptom_distribution', {})

    return {
        'project_symptoms': project_symptoms,
        'overall_symptoms': overall_symptoms
    }

def analyze_root_causes(data: Dict) -> Dict:
    """根因分析"""
    root_cause_stats = {
        'files': Counter(),
        'functions': Counter(),
        'file_function_pairs': Counter(),
        'by_project': defaultdict(lambda: {'files': Counter(), 'functions': Counter()})
    }

    for url, bug in data.items():
        if url == 'metadata' or 'root_causes' not in bug:
            continue

        project = extract_project_name(url)

        for root_cause in bug['root_causes']:
            file_path = root_cause.get('file', '')
            function = root_cause.get('function', '')

            # 全局统计
            if file_path:
                root_cause_stats['files'][file_path] += 1
            if function:
                root_cause_stats['functions'][function] += 1
            if file_path and function:
                root_cause_stats['file_function_pairs'][f"{file_path}::{function}"] += 1

            # 项目统计
            if file_path:
                root_cause_stats['by_project'][project]['files'][file_path] += 1
            if function:
                root_cause_stats['by_project'][project]['functions'][function] += 1

    return root_cause_stats

def print_basic_stats(stats: Dict):
    """打印基本统计信息"""
    print("=== 基础统计信息 ===")
    print(f"总bug数量: {stats['total_bugs']}")
    print(f"涉及项目数: {len(stats['projects'])}")
    print(f"有根因分析的bug: {stats['bugs_with_root_cause']} ({stats['bugs_with_root_cause']/stats['total_bugs']*100:.1f}%)")

    print(f"\n平均置信度: {np.mean(stats['confidence_scores']):.3f}")
    print(f"置信度标准差: {np.std(stats['confidence_scores']):.3f}")
    print(f"置信度中位数: {np.median(stats['confidence_scores']):.3f}")

    print("\n=== 项目分布 ===")
    for project, count in sorted(stats['by_project'].items(), key=lambda x: x[1], reverse=True):
        percentage = count / stats['total_bugs'] * 100
        print(f"{project}: {count} ({percentage:.1f}%)")

    print("\n=== Bug状态分布 ===")
    for status, count in sorted(stats['by_status'].items(), key=lambda x: x[1], reverse=True):
        percentage = count / stats['total_bugs'] * 100
        print(f"{status}: {count} ({percentage:.1f}%)")

    if stats['by_pr_status']:
        print("\n=== PR状态分布 ===")
        for status, count in sorted(stats['by_pr_status'].items(), key=lambda x: x[1], reverse=True):
            total_with_pr = sum(stats['by_pr_status'].values())
            percentage = count / total_with_pr * 100
            print(f"{status}: {count} ({percentage:.1f}%)")

def print_symptom_analysis(symptom_analysis: Dict):
    """打印症状分析结果"""
    if not symptom_analysis:
        print("无症状分析数据")
        return

    print("\n=== 总体症状分布 ===")
    overall = symptom_analysis.get('overall_symptoms', {})
    if overall:
        for symptom, count in sorted(overall.items(), key=lambda x: x[1], reverse=True):
            print(f"{symptom}: {count}")

    print("\n=== 各项目主要症状 ===")
    project_symptoms = symptom_analysis.get('project_symptoms', {})
    for project, symptoms in project_symptoms.items():
        if symptoms:
            top_symptom = max(symptoms.items(), key=lambda x: x[1])
            print(f"{project}: {top_symptom[0]} ({top_symptom[1]}个)")

def print_root_cause_analysis(root_causes: Dict):
    """打印根因分析结果"""
    print("\n=== 最常见的根因文件 ===")
    for file_path, count in root_causes['files'].most_common(10):
        print(f"{file_path}: {count}")

    print("\n=== 最常见的根因函数 ===")
    for function, count in root_causes['functions'].most_common(10):
        print(f"{function}: {count}")

    print("\n=== 最常见的文件-函数组合 ===")
    for pair, count in root_causes['file_function_pairs'].most_common(10):
        print(f"{pair}: {count}")

    print("\n=== 各项目根因热点 ===")
    for project, proj_stats in root_causes['by_project'].items():
        if proj_stats['files']:
            top_file = proj_stats['files'].most_common(1)[0]
            print(f"{project} - 文件: {top_file[0]} ({top_file[1]}次)")
        if proj_stats['functions']:
            top_func = proj_stats['functions'].most_common(1)[0]
            print(f"{project} - 函数: {top_func[0]} ({top_func[1]}次)")

def main():
    """主分析函数"""
    print("开始分析LLM推理引擎bug数据...")

    # 加载数据
    bug_data = load_json_file('data/final_bug_results_with_root_cause_completed.json')
    symptom_data = load_json_file('data/bug_symptoms_20250816_175653.json')

    if not bug_data:
        print("无法加载bug数据文件")
        return

    # 基本统计分析
    basic_stats = analyze_basic_stats(bug_data)
    print_basic_stats(basic_stats)

    # 症状分析
    symptom_analysis = analyze_symptoms(symptom_data)
    print_symptom_analysis(symptom_analysis)

    # 根因分析
    root_cause_analysis = analyze_root_causes(bug_data)
    print_root_cause_analysis(root_cause_analysis)

    print("\n=== 分析完成 ===")

if __name__ == "__main__":
    main()
