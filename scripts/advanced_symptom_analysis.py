#!/usr/bin/env python3
"""
高级Bug症状分析脚本
深入分析bug症状分布模式、趋势和关联关系
"""

import json
import os
from collections import defaultdict, Counter
from typing import Dict, List, Any, Tuple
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

def analyze_symptom_patterns(bug_data: Dict, symptom_data: Dict) -> Dict:
    """分析症状模式"""
    patterns = {
        'symptom_by_status': defaultdict(lambda: defaultdict(int)),
        'symptom_by_project': defaultdict(lambda: defaultdict(int)),
        'symptom_severity': defaultdict(lambda: {'total': 0, 'fixed': 0, 'not_fixed': 0}),
        'symptom_correlation': defaultdict(lambda: defaultdict(int)),
        'high_confidence_symptoms': defaultdict(int),
        'low_confidence_symptoms': defaultdict(int)
    }

    # 如果有详细的症状分类数据，使用它
    if symptom_data and 'symptom_details' in symptom_data:
        detailed_symptoms = symptom_data['symptom_details']
    else:
        detailed_symptoms = {}

    # 分析每个bug的症状模式
    for url, bug in bug_data.items():
        if url == 'metadata':
            continue

        project = extract_project_name(url)
        status = bug.get('status', 'unknown')
        confidence = bug.get('confidence_for_bug_related', 0)
        is_fixed = status == 'fixed'

        # 获取bug的症状（如果有详细分类）
        bug_symptoms = detailed_symptoms.get(url, [])

        # 如果没有详细症状，从标题和描述中推断
        if not bug_symptoms:
            title_desc = (bug.get('title', '') + ' ' + bug.get('description', '')).lower()
            inferred_symptoms = infer_symptoms_from_text(title_desc)
            bug_symptoms = inferred_symptoms

        # 统计各种模式
        for symptom in bug_symptoms:
            patterns['symptom_by_status'][symptom][status] += 1
            patterns['symptom_by_project'][project][symptom] += 1

            patterns['symptom_severity'][symptom]['total'] += 1
            if is_fixed:
                patterns['symptom_severity'][symptom]['fixed'] += 1
            else:
                patterns['symptom_severity'][symptom]['not_fixed'] += 1

            # 置信度分析
            if confidence >= 0.8:
                patterns['high_confidence_symptoms'][symptom] += 1
            elif confidence <= 0.6:
                patterns['low_confidence_symptoms'][symptom] += 1

            # 症状关联分析（简单的共现分析）
            for other_symptom in bug_symptoms:
                if symptom != other_symptom:
                    patterns['symptom_correlation'][symptom][other_symptom] += 1

    return patterns

def infer_symptoms_from_text(text: str) -> List[str]:
    """从文本中推断bug症状"""
    symptoms = []

    # 崩溃相关
    if any(word in text for word in ['crash', 'segmentation fault', 'segfault', 'core dump', 'aborted']):
        symptoms.append('Runtime Crash or Error')

    # 编译错误
    if any(word in text for word in ['compilation', 'compile', 'build error', 'linking', 'undefined reference']):
        symptoms.append('Build/Compilation Error')

    # 内存问题
    if any(word in text for word in ['memory', 'leak', 'out of memory', 'allocation', 'deallocation']):
        symptoms.append('Performance/Memory Issue')

    # 输出不正确
    if any(word in text for word in ['incorrect', 'wrong output', 'accuracy', 'precision', 'inaccuracy']):
        symptoms.append('Incorrect/Inaccuracy Output')

    # 加载问题
    if any(word in text for word in ['loading', 'load model', 'model loading', 'failed to load']):
        symptoms.append('Model Loading Error')

    # API问题
    if any(word in text for word in ['api', 'argument', 'parameter', 'parsing', 'invalid argument']):
        symptoms.append('API/argument parsing Error')

    # 硬件兼容性
    if any(word in text for word in ['cuda', 'gpu', 'hardware', 'compatibility', 'backend']):
        symptoms.append('Hardware/Backend Compatibility Issue')

    # 分布式
    if any(word in text for word in ['distributed', 'parallel', 'sharding', 'mpi', 'nccl']):
        symptoms.append('Distributed Parallelism/Sharding Bug')

    # 如果没有识别到症状，归类为其他
    if not symptoms:
        symptoms.append('Other')

    return symptoms

def analyze_symptom_trends(patterns: Dict) -> Dict:
    """分析症状趋势和洞察"""
    trends = {
        'most_common_symptoms': [],
        'hardest_to_fix': [],
        'project_specialties': {},
        'severity_ranking': [],
        'correlation_insights': []
    }

    # 最常见症状
    total_by_symptom = {}
    for symptom, status_counts in patterns['symptom_by_status'].items():
        total_by_symptom[symptom] = sum(status_counts.values())

    trends['most_common_symptoms'] = sorted(total_by_symptom.items(), key=lambda x: x[1], reverse=True)[:10]

    # 最难修复的症状（修复率最低）
    fix_rates = {}
    for symptom, severity in patterns['symptom_severity'].items():
        total = severity['total']
        if total > 0:
            fix_rate = severity['fixed'] / total
            fix_rates[symptom] = fix_rate

    trends['hardest_to_fix'] = sorted(fix_rates.items(), key=lambda x: x[1])[:5]

    # 项目特色症状（某个项目特别多的症状）
    project_totals = {}
    for project, symptom_counts in patterns['symptom_by_project'].items():
        project_totals[project] = sum(symptom_counts.values())

    for project, symptom_counts in patterns['symptom_by_project'].items():
        if project_totals[project] > 0:
            specialty_symptoms = {}
            for symptom, count in symptom_counts.items():
                percentage = count / project_totals[project]
                specialty_symptoms[symptom] = percentage
            trends['project_specialties'][project] = max(specialty_symptoms.items(), key=lambda x: x[1])

    # 严重程度排名
    severity_scores = {}
    for symptom, severity in patterns['symptom_severity'].items():
        total = severity['total']
        not_fixed_rate = severity['not_fixed'] / total if total > 0 else 0
        severity_scores[symptom] = not_fixed_rate

    trends['severity_ranking'] = sorted(severity_scores.items(), key=lambda x: x[1], reverse=True)[:10]

    return trends

def print_symptom_analysis(patterns: Dict, trends: Dict):
    """打印症状分析结果"""
    print("=== Bug症状深度分析 ===\n")

    print("[TOP] 最常见症状 Top 10:")
    for symptom, count in trends['most_common_symptoms']:
        print(f"  {symptom}: {count}次")

    print(f"\n[HARD] 最难修复的症状 (修复率最低):")
    for symptom, fix_rate in trends['hardest_to_fix']:
        severity = patterns['symptom_severity'][symptom]
        total = severity['total']
        fixed = severity['fixed']
        print(f"  {symptom}: {fix_rate:.1%}修复率 ({fixed}/{total})")

    print(f"\n[SPECIAL] 各项目特色症状:")
    for project, (symptom, percentage) in trends['project_specialties'].items():
        print(f"  {project}: {symptom} ({percentage:.1%})")

    print(f"\n[SEVERE] 严重程度排名 (未修复率最高):")
    for symptom, severity_score in trends['severity_ranking']:
        print(f"  {symptom}: {severity_score:.1%}未修复率")

    print(f"\n[STATS] 症状状态分布:")
    for symptom, status_counts in patterns['symptom_by_status'].items():
        total = sum(status_counts.values())
        if total >= 10:  # 只显示出现次数较多的症状
            print(f"\n  {symptom} (总数: {total}):")
            for status, count in status_counts.items():
                percentage = count / total * 100
                print(f"    {status}: {count} ({percentage:.1f}%)")

def print_interesting_findings(patterns: Dict, trends: Dict):
    """打印有趣的发现"""
    print("\n=== [INTERESTING] 有趣的发现 ===\n")

    # 发现1: 置信度与症状的关系
    high_conf = dict(patterns['high_confidence_symptoms'])
    low_conf = dict(patterns['low_confidence_symptoms'])

    if high_conf and low_conf:
        most_confident_symptom = max(high_conf.items(), key=lambda x: x[1])
        least_confident_symptom = max(low_conf.items(), key=lambda x: x[1])
        print("[1] 置信度分析:")
        print(f"   最容易识别的症状: {most_confident_symptom[0]} ({most_confident_symptom[1]}次高置信度)")
        print(f"   最难识别的症状: {least_confident_symptom[0]} ({least_confident_symptom[1]}次低置信度)")

    # 发现2: 项目差异
    project_comparison = {}
    for project, symptom_counts in patterns['symptom_by_project'].items():
        total_bugs = sum(symptom_counts.values())
        crash_rate = symptom_counts.get('Runtime Crash or Error', 0) / total_bugs if total_bugs > 0 else 0
        project_comparison[project] = crash_rate

    if project_comparison:
        most_crashy = max(project_comparison.items(), key=lambda x: x[1])
        least_crashy = min(project_comparison.items(), key=lambda x: x[1])
        print("\n[2] 崩溃率对比:")
        print(f"   崩溃最频繁的项目: {most_crashy[0]} ({most_crashy[1]:.1%})")
        print(f"   崩溃最少的项目: {least_crashy[0]} ({least_crashy[1]:.1%})")

    # 发现3: 症状共现模式
    print("\n[3] 症状共现模式:")
    correlation_matrix = patterns['symptom_correlation']
    if correlation_matrix:
        # 找出最常一起出现的症状对
        pairs = []
        for symptom1, correlations in correlation_matrix.items():
            for symptom2, count in correlations.items():
                if count >= 5:  # 只考虑共现次数>=5的
                    pairs.append((symptom1, symptom2, count))

        if pairs:
            pairs.sort(key=lambda x: x[2], reverse=True)
            for symptom1, symptom2, count in pairs[:3]:
                print(f"   '{symptom1}' 和 '{symptom2}' 经常一起出现 ({count}次)")

def main():
    """主分析函数"""
    print("开始进行高级Bug症状分析...")

    # 加载数据
    bug_data = load_json_file('data/final_bug_results_with_root_cause_completed.json')
    symptom_data = load_json_file('data/bug_symptoms_20250816_175653.json')

    if not bug_data:
        print("无法加载bug数据文件")
        return

    # 分析症状模式
    patterns = analyze_symptom_patterns(bug_data, symptom_data)

    # 分析趋势和洞察
    trends = analyze_symptom_trends(patterns)

    # 打印分析结果
    print_symptom_analysis(patterns, trends)
    print_interesting_findings(patterns, trends)

    print("\n=== 高级症状分析完成 ===")

if __name__ == "__main__":
    main()
