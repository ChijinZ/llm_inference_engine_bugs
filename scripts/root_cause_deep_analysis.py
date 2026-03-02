#!/usr/bin/env python3
"""
Bug根因深度分析脚本
深入分析bug根因分布、热点识别和跨项目模式
"""

import json
import os
from collections import defaultdict, Counter
from typing import Dict, List, Any, Tuple
import re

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

def categorize_file_type(file_path: str) -> str:
    """根据文件路径分类文件类型"""
    if not file_path:
        return 'unknown'

    file_path = file_path.lower()

    # 核心推理引擎文件
    if any(ext in file_path for ext in ['.cpp', '.c', '.cu', '.metal']):
        if 'ggml' in file_path or 'gguf' in file_path:
            return 'Core Engine (GGML/GGUF)'
        elif 'cuda' in file_path or 'gpu' in file_path:
            return 'GPU/CUDA Backend'
        elif 'vulkan' in file_path or 'opencl' in file_path:
            return 'Other Backend'
        else:
            return 'Core Engine (C/C++)'

    # Python文件
    elif file_path.endswith('.py'):
        if 'config' in file_path or 'arg' in file_path:
            return 'Configuration/API'
        elif 'model' in file_path or 'engine' in file_path:
            return 'Model/Engine'
        elif 'test' in file_path:
            return 'Tests'
        else:
            return 'Python Utilities'

    # 构建文件
    elif any(name in file_path for name in ['cmake', 'makefile', 'setup.py', 'requirements']):
        return 'Build System'

    # 文档和脚本
    elif any(ext in file_path for ext in ['.md', '.txt', '.sh', '.bat', '.rs']):
        if 'readme' in file_path or 'doc' in file_path:
            return 'Documentation'
        else:
            return 'Scripts/Config'

    else:
        return 'Other'

def categorize_function_type(function_name: str) -> str:
    """根据函数名分类函数类型"""
    if not function_name:
        return 'unknown'

    func_lower = function_name.lower()

    # 初始化和配置
    if any(word in func_lower for word in ['init', '__init__', 'setup', 'config', 'create']):
        return 'Initialization/Config'

    # 推理和执行
    elif any(word in func_lower for word in ['forward', 'execute', 'run', 'inference', 'predict']):
        return 'Inference/Execution'

    # 内存管理
    elif any(word in func_lower for word in ['alloc', 'free', 'malloc', 'memory', 'load']):
        return 'Memory Management'

    # 参数解析
    elif any(word in func_lower for word in ['parse', 'arg', 'param', 'validate']):
        return 'Parameter Parsing'

    # 模型操作
    elif any(word in func_lower for word in ['load', 'save', 'model', 'weight']):
        return 'Model Operations'

    # 工具函数
    elif any(word in func_lower for word in ['get', 'set', 'check', 'is_', 'has_']):
        return 'Utility Functions'

    else:
        return 'Other'

def analyze_root_cause_patterns(bug_data: Dict) -> Dict:
    """分析根因模式"""
    patterns = {
        'file_types': Counter(),
        'function_types': Counter(),
        'file_function_combinations': Counter(),
        'cross_project_common_files': defaultdict(set),
        'cross_project_common_functions': defaultdict(set),
        'severity_by_file_type': defaultdict(lambda: {'total': 0, 'fixed': 0}),
        'hotspots': {
            'files': Counter(),
            'functions': Counter(),
            'file_function_pairs': Counter()
        },
        'project_specific_patterns': defaultdict(dict)
    }

    for url, bug in bug_data.items():
        if url == 'metadata' or 'root_causes' not in bug:
            continue

        project = extract_project_name(url)
        is_fixed = bug.get('status') == 'fixed'

        for root_cause in bug['root_causes']:
            file_path = root_cause.get('file', '')
            function = root_cause.get('function', '')

            # 文件类型分析
            file_type = categorize_file_type(file_path)
            patterns['file_types'][file_type] += 1

            # 函数类型分析
            func_type = categorize_function_type(function)
            patterns['function_types'][func_type] += 1

            # 文件-函数组合
            if file_path and function:
                combo = f"{file_type}::{func_type}"
                patterns['file_function_combinations'][combo] += 1

            # 跨项目通用文件/函数
            if file_path:
                patterns['cross_project_common_files'][file_path].add(project)
            if function:
                patterns['cross_project_common_functions'][function].add(project)

            # 严重程度分析
            patterns['severity_by_file_type'][file_type]['total'] += 1
            if is_fixed:
                patterns['severity_by_file_type'][file_type]['fixed'] += 1

            # 热点统计
            if file_path:
                patterns['hotspots']['files'][file_path] += 1
            if function:
                patterns['hotspots']['functions'][function] += 1
            if file_path and function:
                pair = f"{file_path}::{function}"
                patterns['hotspots']['file_function_pairs'][pair] += 1

    # 找出跨项目共性
    cross_project_files = {}
    cross_project_functions = {}

    for file_path, projects in patterns['cross_project_common_files'].items():
        if len(projects) >= 2:  # 至少在2个项目中出现
            cross_project_files[file_path] = len(projects)

    for function, projects in patterns['cross_project_common_functions'].items():
        if len(projects) >= 2:  # 至少在2个项目中出现
            cross_project_functions[function] = len(projects)

    patterns['cross_project_files'] = dict(sorted(cross_project_files.items(), key=lambda x: x[1], reverse=True))
    patterns['cross_project_functions'] = dict(sorted(cross_project_functions.items(), key=lambda x: x[1], reverse=True))

    return patterns

def analyze_root_cause_insights(patterns: Dict) -> Dict:
    """生成根因洞察"""
    insights = {
        'most_problematic_file_types': [],
        'most_problematic_function_types': [],
        'cross_project_vulnerabilities': [],
        'fix_rates_by_category': [],
        'hotspot_files': [],
        'hotspot_functions': []
    }

    # 最容易出问题的文件类型
    total_by_file_type = sum(patterns['file_types'].values())
    insights['most_problematic_file_types'] = [
        (file_type, count, count/total_by_file_type*100)
        for file_type, count in patterns['file_types'].most_common(5)
    ]

    # 最容易出问题的函数类型
    total_by_func_type = sum(patterns['function_types'].values())
    insights['most_problematic_function_types'] = [
        (func_type, count, count/total_by_func_type*100)
        for func_type, count in patterns['function_types'].most_common(5)
    ]

    # 跨项目漏洞（在多个项目中出现相同问题的文件/函数）
    insights['cross_project_vulnerabilities'] = [
        ('file', file_path, project_count)
        for file_path, project_count in list(patterns['cross_project_files'].items())[:5]
    ] + [
        ('function', func_name, project_count)
        for func_name, project_count in list(patterns['cross_project_functions'].items())[:5]
    ]

    # 各类别的修复率
    for file_type, stats in patterns['severity_by_file_type'].items():
        total = stats['total']
        if total >= 10:  # 只考虑有足够样本的类别
            fix_rate = stats['fixed'] / total
            insights['fix_rates_by_category'].append((file_type, fix_rate, total))

    insights['fix_rates_by_category'].sort(key=lambda x: x[1])  # 按修复率排序

    # 热点文件和函数
    insights['hotspot_files'] = patterns['hotspots']['files'].most_common(10)
    insights['hotspot_functions'] = patterns['hotspots']['functions'].most_common(10)

    return insights

def print_root_cause_analysis(patterns: Dict, insights: Dict):
    """打印根因分析结果"""
    print("=== Bug根因深度分析 ===\n")

    print("[TYPES] 文件类型分布:")
    for file_type, count in patterns['file_types'].most_common():
        percentage = count / sum(patterns['file_types'].values()) * 100
        print(f"  {file_type}: {count} ({percentage:.1f}%)")

    print(f"\n[FUNCTIONS] 函数类型分布:")
    for func_type, count in patterns['function_types'].most_common():
        percentage = count / sum(patterns['function_types'].values()) * 100
        print(f"  {func_type}: {count} ({percentage:.1f}%)")

    print(f"\n[HOTSPOTS] 最热点文件 Top 10:")
    for file_path, count in insights['hotspot_files']:
        print(f"  {file_path}: {count}次")

    print(f"\n[HOTSPOTS] 最热点函数 Top 10:")
    for func_name, count in insights['hotspot_functions']:
        print(f"  {func_name}: {count}次")

    print(f"\n[CROSS_PROJECT] 跨项目通用问题:")
    print("  文件 (出现在多个项目中):")
    for file_path, project_count in list(patterns['cross_project_files'].items())[:5]:
        print(f"    {file_path}: {project_count}个项目")

    print("  函数 (出现在多个项目中):")
    for func_name, project_count in list(patterns['cross_project_functions'].items())[:5]:
        print(f"    {func_name}: {project_count}个项目")

    print(f"\n[FIX_RATES] 各类别修复率:")
    for file_type, fix_rate, total in insights['fix_rates_by_category']:
        print(f"  {file_type}: {fix_rate:.1%} ({patterns['severity_by_file_type'][file_type]['fixed']}/{total})")

def print_interesting_root_cause_findings(insights: Dict):
    """打印有趣的根因发现"""
    print("\n=== [INSIGHTS] 有趣的根因发现 ===\n")

    print("[1] 风险最高的组件类型:")
    for file_type, count, percentage in insights['most_problematic_file_types']:
        print(f"   {file_type}: {count}个bug ({percentage:.1f}%)")
        if 'GPU' in file_type or 'Backend' in file_type:
            print("     -> 硬件兼容性是主要风险点")
        elif 'Config' in file_type:
            print("     -> 配置和API问题是常见问题")
        elif 'Core Engine' in file_type:
            print("     -> 核心推理引擎需要特别关注")
    print()

    print("[2] 最脆弱的函数类型:")
    for func_type, count, percentage in insights['most_problematic_function_types']:
        print(f"   {func_type}: {count}个bug ({percentage:.1f}%)")
        if 'Memory' in func_type:
            print("     -> 内存管理是关键风险领域")
        elif 'Init' in func_type:
            print("     -> 初始化代码质量影响大")
        elif 'Inference' in func_type:
            print("     -> 推理执行逻辑复杂，易出错")
    print()

    print("[3] 跨项目系统性问题:")
    if insights['cross_project_vulnerabilities']:
        print("   这些问题在多个项目中重复出现，表明是行业性问题:")
        for item_type, name, project_count in insights['cross_project_vulnerabilities'][:3]:
            print(f"   {item_type}: {name} (影响{project_count}个项目)")
    print()

    print("[4] 修复难度分析:")
    hardest_to_fix = insights['fix_rates_by_category'][:3]
    easiest_to_fix = insights['fix_rates_by_category'][-3:]

    print("   最难修复的类别:")
    for file_type, fix_rate, total in hardest_to_fix:
        print(f"   {file_type}: {fix_rate:.1%}修复率")

    print("   最容易修复的类别:")
    for file_type, fix_rate, total in easiest_to_fix:
        print(f"   {file_type}: {fix_rate:.1%}修复率")

def main():
    """主分析函数"""
    print("开始进行Bug根因深度分析...")

    # 加载数据
    bug_data = load_json_file('data/final_bug_results_with_root_cause_completed.json')

    if not bug_data:
        print("无法加载bug数据文件")
        return

    # 分析根因模式
    patterns = analyze_root_cause_patterns(bug_data)

    # 生成洞察
    insights = analyze_root_cause_insights(patterns)

    # 打印分析结果
    print_root_cause_analysis(patterns, insights)
    print_interesting_root_cause_findings(insights)

    print("\n=== 根因深度分析完成 ===")

if __name__ == "__main__":
    main()
