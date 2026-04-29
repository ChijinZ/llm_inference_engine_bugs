#!/usr/bin/env python3
"""
分析bug修复代码的代码层面特征
"""

import json
import re
import os
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any
import sys

# 设置UTF-8编码
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

def parse_diff(diff_content: str) -> Dict[str, Any]:
    """解析diff内容，提取代码特征"""
    if not diff_content or diff_content == "no_diff_available":
        return None
    
    features = {
        'total_added_lines': 0,
        'total_removed_lines': 0,
        'total_changed_files': 0,
        'file_types': Counter(),
        'file_changes': [],
        'hunks': 0,
        'has_error_handling': False,
        'has_null_check': False,
        'has_boundary_check': False,
        'has_type_cast': False,
        'has_assert': False,
        'has_logging': False,
        'has_comment': False,
        'has_condition_fix': False,
        'has_loop_fix': False,
        'has_memory_management': False,
        'has_api_change': False,
        'common_patterns': []
    }
    
    # 统计行数
    added_lines = re.findall(r'^\+(?!\+{3})(.*)', diff_content, re.MULTILINE)
    removed_lines = re.findall(r'^\-(?!\-{3})(.*)', diff_content, re.MULTILINE)
    features['total_added_lines'] = len(added_lines)
    features['total_removed_lines'] = len(removed_lines)
    
    # 统计文件
    file_pattern = r'^diff --git a/(.+?) b/(.+?)$'
    files = re.findall(file_pattern, diff_content, re.MULTILINE)
    features['total_changed_files'] = len(set(f[0] for f in files))
    
    # 统计hunk数量
    hunk_pattern = r'^@@'
    hunks = re.findall(hunk_pattern, diff_content, re.MULTILINE)
    features['hunks'] = len(hunks)
    
    # 分析文件类型
    for old_path, new_path in files:
        path = new_path if new_path else old_path
        ext = Path(path).suffix.lower()
        if ext:
            features['file_types'][ext] += 1
        else:
            features['file_types']['no_extension'] += 1
    
    # 分析代码模式
    all_changes = added_lines + removed_lines
    code_text = '\n'.join(all_changes)
    
    # 错误处理模式
    error_patterns = [
        r'catch\s*\(', r'except\s+', r'if\s+.*error', r'if\s+.*Error',
        r'throw\s+', r'raise\s+', r'return\s+.*error', r'return\s+.*Error',
        r'CHECK\s*\(', r'assert\s+', r'ERROR\s*\(', r'FATAL\s*\('
    ]
    features['has_error_handling'] = any(re.search(p, code_text, re.IGNORECASE) for p in error_patterns)
    
    # 空指针检查
    null_patterns = [
        r'if\s*\(\s*.*\s*==\s*nullptr', r'if\s*\(\s*.*\s*!=\s*nullptr',
        r'if\s+.*\s+is\s+None', r'if\s+.*\s+is\s+not\s+None',
        r'if\s*\(\s*.*\s*==\s*NULL', r'if\s*\(\s*.*\s*!=\s*NULL',
        r'\.is_empty\s*\(', r'\.empty\s*\('
    ]
    features['has_null_check'] = any(re.search(p, code_text, re.IGNORECASE) for p in null_patterns)
    
    # 边界检查
    boundary_patterns = [
        r'if\s*\(\s*.*\s*<\s*\d+', r'if\s*\(\s*.*\s*>\s*\d+',
        r'if\s*\(\s*.*\s*<=\s*\d+', r'if\s*\(\s*.*\s*>=\s*\d+',
        r'if\s+.*\s+<\s+\d+', r'if\s+.*\s+>\s+\d+',
        r'\.size\s*\(\s*\)', r'\.length\s*\(\s*\)', r'len\s*\(',
        r'\.at\s*\(', r'\[.*\]', r'\.bounds_check'
    ]
    features['has_boundary_check'] = any(re.search(p, code_text, re.IGNORECASE) for p in boundary_patterns)
    
    # 类型转换
    cast_patterns = [
        r'\(int\)', r'\(float\)', r'\(double\)', r'\(char\s*\*\)',
        r'static_cast', r'dynamic_cast', r'reinterpret_cast',
        r'int\s*\(', r'float\s*\(', r'str\s*\(', r'\.to_string',
        r'\.as\s*\(', r'\.cast\s*\('
    ]
    features['has_type_cast'] = any(re.search(p, code_text, re.IGNORECASE) for p in cast_patterns)
    
    # Assert
    features['has_assert'] = bool(re.search(r'assert\s*\(', code_text, re.IGNORECASE))
    
    # 日志
    log_patterns = [
        r'LOG\s*\(', r'log\s*\(', r'print\s*\(', r'printf\s*\(',
        r'logger\.', r'logging\.', r'std::cout', r'std::cerr',
        r'console\.log', r'debug\s*\(', r'info\s*\(', r'warn\s*\(', r'error\s*\('
    ]
    features['has_logging'] = any(re.search(p, code_text, re.IGNORECASE) for p in log_patterns)
    
    # 注释
    comment_patterns = [
        r'^\s*//', r'^\s*#', r'/\*', r'\*/', r'^\s*\*'
    ]
    features['has_comment'] = any(re.search(p, code_text, re.IGNORECASE | re.MULTILINE) for p in comment_patterns)
    
    # 条件修复
    condition_patterns = [
        r'if\s*\(', r'else\s+if', r'else\s*{', r'ternary\s*\?',
        r'switch\s*\(', r'case\s+', r'&&', r'\|\|'
    ]
    features['has_condition_fix'] = any(re.search(p, code_text, re.IGNORECASE) for p in condition_patterns)
    
    # 循环修复
    loop_patterns = [
        r'for\s*\(', r'while\s*\(', r'do\s*{', r'foreach\s*\(',
        r'\.map\s*\(', r'\.filter\s*\(', r'\.forEach\s*\('
    ]
    features['has_loop_fix'] = any(re.search(p, code_text, re.IGNORECASE) for p in loop_patterns)
    
    # 内存管理
    memory_patterns = [
        r'new\s+', r'delete\s+', r'malloc\s*\(', r'free\s*\(',
        r'alloc\s*\(', r'dealloc\s*\(', r'\.release\s*\(',
        r'std::unique_ptr', r'std::shared_ptr', r'std::make_unique',
        r'std::make_shared', r'gc\.', r'\.dispose\s*\('
    ]
    features['has_memory_management'] = any(re.search(p, code_text, re.IGNORECASE) for p in memory_patterns)
    
    # API变更
    api_patterns = [
        r'def\s+\w+\s*\(', r'function\s+\w+\s*\(', r'\w+\s*::\s*\w+\s*\(',
        r'public\s+', r'private\s+', r'protected\s+', r'@override',
        r'virtual\s+', r'override\s+'
    ]
    features['has_api_change'] = any(re.search(p, code_text, re.IGNORECASE) for p in api_patterns)
    
    return features

def analyze_code_features(input_file: str):
    """分析所有bug的代码特征"""
    print("正在加载数据文件...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    bugs = data.get('bugs', {})
    print(f"总bug数: {len(bugs):,}")
    
    # 统计信息
    stats = {
        'total_bugs': len(bugs),
        'bugs_with_diff': 0,
        'bugs_without_diff': 0,
        'file_type_distribution': Counter(),
        'change_size_distribution': Counter(),
        'pattern_frequency': Counter(),
        'project_patterns': defaultdict(lambda: Counter()),
        'symptom_patterns': defaultdict(lambda: Counter()),
        'size_stats': {
            'added_lines': [],
            'removed_lines': [],
            'changed_files': [],
            'hunks': []
        },
        'pattern_co_occurrence': defaultdict(int)
    }
    
    # 分析每个bug
    print("\n正在分析代码特征...")
    for i, (url, bug_info) in enumerate(bugs.items()):
        if (i + 1) % 1000 == 0:
            print(f"  已处理: {i + 1:,}/{len(bugs):,}")
        
        diff = bug_info.get('diff')
        if not diff or diff == "no_diff_available":
            stats['bugs_without_diff'] += 1
            continue
        
        stats['bugs_with_diff'] += 1
        features = parse_diff(diff)
        
        if not features:
            continue
        
        # 文件类型统计
        for file_type, count in features['file_types'].items():
            stats['file_type_distribution'][file_type] += count
        
        # 变更规模分类
        total_lines = features['total_added_lines'] + features['total_removed_lines']
        if total_lines <= 10:
            size_category = 'small (≤10 lines)'
        elif total_lines <= 50:
            size_category = 'medium (11-50 lines)'
        elif total_lines <= 200:
            size_category = 'large (51-200 lines)'
        else:
            size_category = 'very_large (>200 lines)'
        stats['change_size_distribution'][size_category] += 1
        
        # 收集规模数据
        stats['size_stats']['added_lines'].append(features['total_added_lines'])
        stats['size_stats']['removed_lines'].append(features['total_removed_lines'])
        stats['size_stats']['changed_files'].append(features['total_changed_files'])
        stats['size_stats']['hunks'].append(features['hunks'])
        
        # 将布尔特征映射为模式名称列表，用于后续频率与共现统计
        patterns = []
        feature_to_pattern = {
            'has_error_handling': 'error_handling',
            'has_null_check': 'null_check',
            'has_boundary_check': 'boundary_check',
            'has_type_cast': 'type_cast',
            'has_assert': 'assert',
            'has_logging': 'logging',
            'has_comment': 'comment',
            'has_condition_fix': 'condition_fix',
            'has_loop_fix': 'loop_fix',
            'has_memory_management': 'memory_management',
            'has_api_change': 'api_change',
        }
        for feature_key, pattern_name in feature_to_pattern.items():
            if features.get(feature_key):
                patterns.append(pattern_name)
                stats['pattern_frequency'][pattern_name] += 1

       
        # 模式共现
        for i, p1 in enumerate(patterns):
            for p2 in patterns[i+1:]:
                pair = tuple(sorted([p1, p2]))
                stats['pattern_co_occurrence'][pair] += 1
        
        # 按项目统计
        project = url.split('github.com/')[1].split('/')[0] if 'github.com/' in url else 'unknown'
        for pattern in patterns:
            stats['project_patterns'][project][pattern] += 1
        
        # 按症状统计
        symptom = bug_info.get('symptom', 'unknown')
        for pattern in patterns:
            stats['symptom_patterns'][symptom][pattern] += 1
    
    # 计算统计量
    def calc_stats(values):
        if not values:
            return {}
        sorted_vals = sorted(values)
        return {
            'min': sorted_vals[0],
            'max': sorted_vals[-1],
            'median': sorted_vals[len(sorted_vals)//2],
            'mean': sum(values) / len(values),
            'p25': sorted_vals[len(sorted_vals)//4],
            'p75': sorted_vals[3*len(sorted_vals)//4],
            'p90': sorted_vals[9*len(sorted_vals)//10],
            'p95': sorted_vals[19*len(sorted_vals)//20]
        }
    
    size_stats_calculated = {}
    for key, values in stats['size_stats'].items():
        size_stats_calculated[key] = calc_stats(values)
    
    # 输出结果
    print("\n" + "="*80)
    print("代码层面特征分析结果")
    print("="*80)
    
    print(f"\n📊 基本统计:")
    print(f"  总bug数: {stats['total_bugs']:,}")
    print(f"  有diff的bug: {stats['bugs_with_diff']:,} ({stats['bugs_with_diff']/stats['total_bugs']*100:.1f}%)")
    print(f"  无diff的bug: {stats['bugs_without_diff']:,} ({stats['bugs_without_diff']/stats['total_bugs']*100:.1f}%)")
    
    print(f"\n📁 文件类型分布 (Top 15):")
    for file_type, count in stats['file_type_distribution'].most_common(15):
        pct = count / sum(stats['file_type_distribution'].values()) * 100
        print(f"  {file_type:20s}: {count:6,} ({pct:5.1f}%)")
    
    print(f"\n📏 变更规模分布:")
    for size_cat, count in stats['change_size_distribution'].most_common():
        pct = count / stats['bugs_with_diff'] * 100
        print(f"  {size_cat:25s}: {count:6,} ({pct:5.1f}%)")
    
    print(f"\n📈 代码变更规模统计 (行数):")
    print(f"  添加行数:")
    print(f"    平均: {size_stats_calculated['added_lines']['mean']:.1f}")
    print(f"    中位数: {size_stats_calculated['added_lines']['median']:.0f}")
    print(f"    P25: {size_stats_calculated['added_lines']['p25']:.0f}, P75: {size_stats_calculated['added_lines']['p75']:.0f}")
    print(f"    P90: {size_stats_calculated['added_lines']['p90']:.0f}, P95: {size_stats_calculated['added_lines']['p95']:.0f}")
    print(f"  删除行数:")
    print(f"    平均: {size_stats_calculated['removed_lines']['mean']:.1f}")
    print(f"    中位数: {size_stats_calculated['removed_lines']['median']:.0f}")
    print(f"    P25: {size_stats_calculated['removed_lines']['p25']:.0f}, P75: {size_stats_calculated['removed_lines']['p75']:.0f}")
    print(f"  变更文件数:")
    print(f"    平均: {size_stats_calculated['changed_files']['mean']:.1f}")
    print(f"    中位数: {size_stats_calculated['changed_files']['median']:.0f}")
    print(f"    P90: {size_stats_calculated['changed_files']['p90']:.0f}")
    
    print(f"\n🔍 代码修复模式频率:")
    total_with_patterns = stats['bugs_with_diff']
    for pattern, count in stats['pattern_frequency'].most_common():
        pct = count / total_with_patterns * 100
        print(f"  {pattern:25s}: {count:6,} ({pct:5.1f}%)")
    
    print(f"\n🔗 常见模式共现 (Top 10):")
    for (p1, p2), count in sorted(stats['pattern_co_occurrence'].items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {p1:20s} + {p2:20s}: {count:5,}")
    
    print(f"\n📦 按项目统计代码模式 (Top 5模式):")
    for project in sorted(stats['project_patterns'].keys()):
        print(f"\n  {project}:")
        for pattern, count in stats['project_patterns'][project].most_common(5):
            print(f"    {pattern:25s}: {count:5,}")
    
    print(f"\n🏥 按症状统计代码模式 (Top 5模式):")
    for symptom in sorted(stats['symptom_patterns'].keys()):
        print(f"\n  {symptom}:")
        for pattern, count in stats['symptom_patterns'][symptom].most_common(5):
            print(f"    {pattern:25s}: {count:5,}")
    
    # 保存结果
    output_file = Path("data/code_features_analysis.json")
    output_data = {
        'summary': {
            'total_bugs': stats['total_bugs'],
            'bugs_with_diff': stats['bugs_with_diff'],
            'bugs_without_diff': stats['bugs_without_diff']
        },
        'file_type_distribution': dict(stats['file_type_distribution']),
        'change_size_distribution': dict(stats['change_size_distribution']),
        'size_statistics': size_stats_calculated,
        'pattern_frequency': dict(stats['pattern_frequency']),
        'pattern_co_occurrence': {f"{p1}+{p2}": count for (p1, p2), count in stats['pattern_co_occurrence'].items()},
        'project_patterns': {k: dict(v) for k, v in stats['project_patterns'].items()},
        'symptom_patterns': {k: dict(v) for k, v in stats['symptom_patterns'].items()}
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ 详细结果已保存到: {output_file}")
    print("="*80)

if __name__ == "__main__":
    input_file = "data/filtered_bugs_with_diffs.json"
    analyze_code_features(input_file)


