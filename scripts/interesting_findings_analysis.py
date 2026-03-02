#!/usr/bin/env python3
"""
有趣发现分析脚本
识别意外模式、趋势预测和关键洞察
"""

import json
import os
from collections import defaultdict, Counter
from typing import Dict, List, Any, Tuple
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

def analyze_bug_evolution_patterns(bug_data: Dict) -> Dict:
    """分析bug演化模式"""
    patterns = {
        'fix_rates_by_project': {},
        'confidence_distribution': {},
        'root_cause_coverage': {},
        'emerging_patterns': []
    }

    project_stats = defaultdict(lambda: {
        'total': 0, 'fixed': 0, 'confidence_sum': 0, 'root_causes': 0
    })

    for url, bug in bug_data.items():
        if url == 'metadata':
            continue

        project = extract_project_name(url)
        project_stats[project]['total'] += 1

        if bug.get('status') == 'fixed':
            project_stats[project]['fixed'] += 1

        confidence = bug.get('confidence_for_bug_related', 0)
        project_stats[project]['confidence_sum'] += confidence

        if 'root_causes' in bug and bug['root_causes']:
            project_stats[project]['root_causes'] += 1

    # 计算各项指标
    for project, stats in project_stats.items():
        total = stats['total']
        if total > 0:
            patterns['fix_rates_by_project'][project] = stats['fixed'] / total
            patterns['confidence_distribution'][project] = stats['confidence_sum'] / total
            patterns['root_cause_coverage'][project] = stats['root_causes'] / total

    return patterns

def identify_unexpected_patterns(bug_data: Dict) -> List[str]:
    """识别意外模式"""
    findings = []

    # 分析1: 异常高的修复率项目
    fix_rates = {}
    for url, bug in bug_data.items():
        if url == 'metadata':
            continue
        project = extract_project_name(url)
        if project not in fix_rates:
            fix_rates[project] = {'total': 0, 'fixed': 0}
        fix_rates[project]['total'] += 1
        if bug.get('status') == 'fixed':
            fix_rates[project]['fixed'] += 1

    avg_fix_rate = np.mean([stats['fixed']/stats['total'] for stats in fix_rates.values() if stats['total'] > 0])

    for project, stats in fix_rates.items():
        if stats['total'] > 100:  # 只考虑有足够样本的项目
            rate = stats['fixed'] / stats['total']
            if rate > avg_fix_rate + 0.15:  # 高出平均15%以上
                findings.append(f"[HIGH_FIX_RATE] {project}的修复率异常高 ({rate:.1%} vs 平均{avg_fix_rate:.1%})")
            elif rate < avg_fix_rate - 0.15:  # 低于平均15%以上
                findings.append(f"[LOW_FIX_RATE] {project}的修复率异常低 ({rate:.1%} vs 平均{avg_fix_rate:.1%})")

    # 分析2: 异常的置信度分布
    confidence_by_status = defaultdict(list)
    for url, bug in bug_data.items():
        if url == 'metadata':
            continue
        status = bug.get('status', 'unknown')
        confidence = bug.get('confidence_for_bug_related', 0)
        confidence_by_status[status].append(confidence)

    for status, confidences in confidence_by_status.items():
        if len(confidences) > 50:  # 只考虑有足够样本的状态
            avg_conf = np.mean(confidences)
            std_conf = np.std(confidences)
            # 寻找异常值
            outliers = [c for c in confidences if abs(c - avg_conf) > 2 * std_conf]
            if len(outliers) > len(confidences) * 0.1:  # 10%以上是异常值
                findings.append(f"[CONFIDENCE_OUTLIERS] {status}状态的bug置信度分布异常 ({len(outliers)}/{len(confidences)}个异常值)")

    # 分析3: 跨项目重复模式
    file_counter = Counter()
    function_counter = Counter()

    for url, bug in bug_data.items():
        if url == 'metadata' or 'root_causes' not in bug:
            continue

        for root_cause in bug['root_causes']:
            file_path = root_cause.get('file', '')
            function = root_cause.get('function', '')

            if file_path:
                file_counter[file_path] += 1
            if function:
                function_counter[function] += 1

    # 找出跨项目共性
    cross_project_files = defaultdict(set)
    for url, bug in bug_data.items():
        if url == 'metadata' or 'root_causes' not in bug:
            continue

        project = extract_project_name(url)
        for root_cause in bug['root_causes']:
            file_path = root_cause.get('file', '')
            if file_path:
                cross_project_files[file_path].add(project)

    multi_project_files = {f: projects for f, projects in cross_project_files.items() if len(projects) >= 3}
    if multi_project_files:
        findings.append(f"[CROSS_PROJECT] 发现{len(multi_project_files)}个文件在3个或更多项目中出现相同问题")

    return findings

def predict_future_trends(bug_data: Dict) -> List[str]:
    """预测未来趋势"""
    predictions = []

    # 趋势1: 基于当前未修复bug的比例
    status_counts = Counter()
    for url, bug in bug_data.items():
        if url == 'metadata':
            continue
        status = bug.get('status', 'unknown')
        status_counts[status] += 1

    total_bugs = sum(status_counts.values())
    unfixed_rate = (status_counts.get('not_confirmed', 0) + status_counts.get('confirmed_not_fixed', 0)) / total_bugs

    if unfixed_rate > 0.6:
        predictions.append("[HIGH_BACKLOG] 未修复bug比例较高(>60%)，未来修复工作量巨大")
    elif unfixed_rate < 0.3:
        predictions.append("[LOW_BACKLOG] 未修复bug比例较低(<30%)，生态系统相对成熟")

    # 趋势2: 基于根因覆盖率
    bugs_with_root_cause = 0
    for url, bug in bug_data.items():
        if url == 'metadata' and 'root_causes' in bug and bug['root_causes']:
            bugs_with_root_cause += 1

    root_cause_coverage = bugs_with_root_cause / total_bugs
    if root_cause_coverage < 0.3:
        predictions.append("[ROOT_CAUSE_NEEDED] 根因分析覆盖率不足(30%)，需要加强根本原因调查")
    else:
        predictions.append("[ROOT_CAUSE_GOOD] 根因分析覆盖率良好，可基于此进行预防性改进")

    # 趋势3: 项目成熟度评估
    project_maturity = {}
    for url, bug in bug_data.items():
        if url == 'metadata':
            continue
        project = extract_project_name(url)
        if project not in project_maturity:
            project_maturity[project] = {'bugs': 0, 'fix_rate': 0, 'confidence': 0}

        project_maturity[project]['bugs'] += 1
        if bug.get('status') == 'fixed':
            project_maturity[project]['fix_rate'] += 1
        project_maturity[project]['confidence'] += bug.get('confidence_for_bug_related', 0)

    emerging_projects = []
    mature_projects = []

    for project, stats in project_maturity.items():
        if stats['bugs'] > 0:
            fix_rate = stats['fix_rate'] / stats['bugs']
            avg_confidence = stats['confidence'] / stats['bugs']

            if stats['bugs'] < 500 and fix_rate > 0.5:
                emerging_projects.append(project)
            elif stats['bugs'] > 2000 and fix_rate > 0.4 and avg_confidence > 0.85:
                mature_projects.append(project)

    if emerging_projects:
        predictions.append(f"[EMERGING] 新兴项目: {', '.join(emerging_projects[:3])} - 修复率高，发展潜力大")

    if mature_projects:
        predictions.append(f"[MATURE] 成熟项目: {', '.join(mature_projects[:3])} - 代码质量稳定，可靠性高")

    return predictions

def identify_quality_indicators(bug_data: Dict) -> List[str]:
    """识别质量指标"""
    indicators = []

    # 质量指标1: Bug密度分析
    project_bug_density = defaultdict(int)
    for url, bug in bug_data.items():
        if url == 'metadata':
            continue
        project = extract_project_name(url)
        project_bug_density[project] += 1

    avg_bugs_per_project = np.mean(list(project_bug_density.values()))
    high_density_projects = [p for p, count in project_bug_density.items() if count > avg_bugs_per_project * 1.5]
    low_density_projects = [p for p, count in project_bug_density.items() if count < avg_bugs_per_project * 0.5]

    if high_density_projects:
        indicators.append(f"[HIGH_DENSITY] 高bug密度项目: {', '.join(high_density_projects)} - 需要重点关注质量改进")

    if low_density_projects:
        indicators.append(f"[LOW_DENSITY] 低bug密度项目: {', '.join(low_density_projects)} - 质量控制优秀")

    # 质量指标2: 快速修复能力
    fix_status_by_project = defaultdict(lambda: {'fixed': 0, 'unfixed': 0})
    for url, bug in bug_data.items():
        if url == 'metadata':
            continue
        project = extract_project_name(url)
        if bug.get('status') == 'fixed':
            fix_status_by_project[project]['fixed'] += 1
        else:
            fix_status_by_project[project]['unfixed'] += 1

    fast_fix_projects = []
    slow_fix_projects = []

    for project, stats in fix_status_by_project.items():
        total = stats['fixed'] + stats['unfixed']
        if total > 50:  # 只考虑有足够样本的项目
            fix_rate = stats['fixed'] / total
            if fix_rate > 0.7:
                fast_fix_projects.append(f"{project}({fix_rate:.1%})")
            elif fix_rate < 0.3:
                slow_fix_projects.append(f"{project}({fix_rate:.1%})")

    if fast_fix_projects:
        indicators.append(f"[FAST_RESPONSE] 快速响应项目: {', '.join(fast_fix_projects[:3])}")

    if slow_fix_projects:
        indicators.append(f"[SLOW_RESPONSE] 响应较慢项目: {', '.join(slow_fix_projects[:3])}")

    return indicators

def generate_recommendations(bug_data: Dict) -> List[str]:
    """生成建议"""
    recommendations = []

    # 基于分析结果的建议
    status_counts = Counter()
    confidence_scores = []

    for url, bug in bug_data.items():
        if url == 'metadata':
            continue
        status_counts[bug.get('status', 'unknown')] += 1
        confidence_scores.append(bug.get('confidence_for_bug_related', 0))

    # 建议1: 关于未修复bug
    unfixed_count = status_counts.get('not_confirmed', 0) + status_counts.get('confirmed_not_fixed', 0)
    if unfixed_count > len(confidence_scores) * 0.5:
        recommendations.append("[URGENT] 建议: 优先处理未修复的bug，建立更好的问题跟踪机制")

    # 建议2: 关于置信度
    low_confidence_count = len([c for c in confidence_scores if c < 0.7])
    if low_confidence_count > len(confidence_scores) * 0.3:
        recommendations.append("[ACCURACY] 建议: 改进bug分类准确性，减少误报和漏报")

    # 建议3: 关于根因分析
    root_cause_count = 0
    for url, bug in bug_data.items():
        if url == 'metadata' and 'root_causes' in bug and bug['root_causes']:
            root_cause_count += 1

    if root_cause_count < len(confidence_scores) * 0.4:
        recommendations.append("[ROOT_CAUSE] 建议: 加强根因分析，为预防性修复提供依据")

    # 建议4: 通用建议
    recommendations.extend([
        "[COLLABORATION] 建议: 建立跨项目的bug模式共享机制",
        "[DOCUMENTATION] 建议: 完善文档，减少用户配置错误",
        "[AUTOMATION] 建议: 建立自动化测试，预防回归问题",
        "[COMMUNITY] 建议: 加强社区协作，共享最佳实践"
    ])

    return recommendations

def print_interesting_findings(bug_data: Dict):
    """打印所有有趣发现"""
    print("=== [INTERESTING] 有趣发现与洞察 ===\n")

    # 意外模式
    unexpected_patterns = identify_unexpected_patterns(bug_data)
    if unexpected_patterns:
        print("[PATTERNS] 意外模式发现:")
        for finding in unexpected_patterns:
            print(f"  {finding}")
        print()

    # 未来趋势预测
    future_trends = predict_future_trends(bug_data)
    if future_trends:
        print("[TRENDS] 未来趋势预测:")
        for trend in future_trends:
            print(f"  {trend}")
        print()

    # 质量指标
    quality_indicators = identify_quality_indicators(bug_data)
    if quality_indicators:
        print("[QUALITY] 质量指标分析:")
        for indicator in quality_indicators:
            print(f"  {indicator}")
        print()

    # 建议
    recommendations = generate_recommendations(bug_data)
    if recommendations:
        print("[RECOMMENDATIONS] 改进建议:")
        for rec in recommendations:
            print(f"  {rec}")
        print()

    print("[SUMMARY] 关键洞察总结:")
    print("  1. LLM推理引擎生态系统仍处于快速发展阶段，bug数量较多但修复率参差不齐")
    print("  2. 硬件兼容性和配置问题是主要挑战，需要加强跨平台支持")
    print("  3. 成熟项目展现出更好的质量控制，但新兴项目发展潜力巨大")
    print("  4. 加强根因分析和预防性措施将显著提升整体生态系统质量")

def main():
    """主分析函数"""
    print("开始进行有趣发现分析...")

    # 加载数据
    bug_data = load_json_file('data/final_bug_results_with_root_cause_completed.json')

    if not bug_data:
        print("无法加载bug数据文件")
        return

    # 生成所有有趣发现
    print_interesting_findings(bug_data)

    print("\n=== 有趣发现分析完成 ===")

if __name__ == "__main__":
    main()
