#!/usr/bin/env python3
"""
提取bug类型与代码变更规模、修复模式与代码变更规模的关系数据
生成新的数据集用于分析
"""

import json
import re
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any
import sys
import numpy as np

# 设置UTF-8编码
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

def parse_diff(diff_content: str) -> Dict[str, Any]:
    """解析diff内容,提取代码特征和修复模式"""
    if not diff_content or diff_content == "no_diff_available":
        return None
    
    features = {
        'total_added_lines': 0,
        'total_removed_lines': 0,
        'total_changed_files': 0,
        'hunks': 0,
        'has_error_handling': False,
        'has_null_check': False,
        'has_boundary_check': False,
        'has_type_cast': False,
        'has_assert': False,
        'has_condition_fix': False,
        'has_loop_fix': False,
        'has_memory_management': False,
        'has_api_change': False,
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

def calculate_statistics(values: List[float]) -> Dict[str, float]:
    """计算统计信息"""
    if not values:
        return {}
    
    values_array = np.array(values)
    return {
        'count': len(values),
        'min': float(np.min(values_array)),
        'max': float(np.max(values_array)),
        'mean': float(np.mean(values_array)),
        'median': float(np.median(values_array)),
        'std': float(np.std(values_array)),
        'p25': float(np.percentile(values_array, 25)),
        'p75': float(np.percentile(values_array, 75)),
        'p90': float(np.percentile(values_array, 90)),
        'p95': float(np.percentile(values_array, 95))
    }

def analyze_size_relationships(input_file: str, output_file: str):
    """分析bug类型和修复模式与代码变更规模的关系"""
    print("正在加载数据文件...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    bugs = data.get('bugs', {})
    print(f"总bug数: {len(bugs):,}")
    
    # 存储每个bug的详细信息
    individual_bugs = []
    
    # 按symptom统计代码变更规模
    symptom_size_data = defaultdict(lambda: {
        'total_changes': [],  # 总变更行数（added + removed）
        'added_lines': [],
        'removed_lines': [],
        'changed_files': [],
        'hunks': [],
        'bug_count': 0
    })
    
    # 按修复模式统计代码变更规模
    pattern_size_data = defaultdict(lambda: {
        'total_changes': [],
        'added_lines': [],
        'removed_lines': [],
        'changed_files': [],
        'hunks': [],
        'bug_count': 0
    })
    
    # 修复模式列表（去除日志和注释）
    pattern_keys = [
        'has_error_handling', 'has_null_check', 'has_boundary_check',
        'has_type_cast', 'has_assert',
        'has_condition_fix', 'has_loop_fix', 'has_memory_management',
        'has_api_change'
    ]
    
    # 分析每个bug
    print("\n正在分析代码特征...")
    bugs_with_diff = 0
    bugs_without_diff = 0
    
    for i, (url, bug_info) in enumerate(bugs.items()):
        if (i + 1) % 1000 == 0:
            print(f"  已处理: {i + 1:,}/{len(bugs):,}")
        
        diff = bug_info.get('diff')
        if not diff or diff == "no_diff_available":
            bugs_without_diff += 1
            continue
        
        bugs_with_diff += 1
        features = parse_diff(diff)
        
        if not features:
            continue
        
        symptom = bug_info.get('symptom', 'unknown')
        total_changes = features['total_added_lines'] + features['total_removed_lines']
        
        # 记录每个bug的详细信息
        bug_record = {
            'url': url,
            'symptom': symptom,
            'total_changes': total_changes,
            'added_lines': features['total_added_lines'],
            'removed_lines': features['total_removed_lines'],
            'changed_files': features['total_changed_files'],
            'hunks': features['hunks'],
            'patterns': [key.replace('has_', '') for key in pattern_keys if features.get(key, False)]
        }
        individual_bugs.append(bug_record)
        
        # 按symptom统计
        symptom_size_data[symptom]['total_changes'].append(total_changes)
        symptom_size_data[symptom]['added_lines'].append(features['total_added_lines'])
        symptom_size_data[symptom]['removed_lines'].append(features['total_removed_lines'])
        symptom_size_data[symptom]['changed_files'].append(features['total_changed_files'])
        symptom_size_data[symptom]['hunks'].append(features['hunks'])
        symptom_size_data[symptom]['bug_count'] += 1
        
        # 按修复模式统计
        for pattern_key in pattern_keys:
            if features.get(pattern_key, False):
                pattern_name = pattern_key.replace('has_', '')
                pattern_size_data[pattern_name]['total_changes'].append(total_changes)
                pattern_size_data[pattern_name]['added_lines'].append(features['total_added_lines'])
                pattern_size_data[pattern_name]['removed_lines'].append(features['total_removed_lines'])
                pattern_size_data[pattern_name]['changed_files'].append(features['total_changed_files'])
                pattern_size_data[pattern_name]['hunks'].append(features['hunks'])
                pattern_size_data[pattern_name]['bug_count'] += 1
    
    print(f"\n有diff的bug数: {bugs_with_diff:,}")
    print(f"无diff的bug数: {bugs_without_diff:,}")
    
    # 计算统计信息
    print("\n正在计算统计信息...")
    
    # symptom统计
    symptom_statistics = {}
    for symptom, data in symptom_size_data.items():
        symptom_statistics[symptom] = {
            'bug_count': data['bug_count'],
            'total_changes': calculate_statistics(data['total_changes']),
            'added_lines': calculate_statistics(data['added_lines']),
            'removed_lines': calculate_statistics(data['removed_lines']),
            'changed_files': calculate_statistics(data['changed_files']),
            'hunks': calculate_statistics(data['hunks'])
        }
    
    # pattern统计
    pattern_statistics = {}
    for pattern, data in pattern_size_data.items():
        pattern_statistics[pattern] = {
            'bug_count': data['bug_count'],
            'total_changes': calculate_statistics(data['total_changes']),
            'added_lines': calculate_statistics(data['added_lines']),
            'removed_lines': calculate_statistics(data['removed_lines']),
            'changed_files': calculate_statistics(data['changed_files']),
            'hunks': calculate_statistics(data['hunks'])
        }
    
    # 构建输出数据
    output_data = {
        'summary': {
            'total_bugs': len(bugs),
            'bugs_with_diff': bugs_with_diff,
            'bugs_without_diff': bugs_without_diff,
            'total_symptoms': len(symptom_statistics),
            'total_patterns': len(pattern_statistics)
        },
        'symptom_size_relationship': symptom_statistics,
        'pattern_size_relationship': pattern_statistics,
        'individual_bugs':individual_bugs,
    }
    
    # 保存结果
    print(f"\n正在保存结果到: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"✓ 分析完成！")
    print(f"  - 统计了 {len(symptom_statistics)} 种故障症状")
    print(f"  - 统计了 {len(pattern_statistics)} 种修复模式")
    print(f"  - 保存了 {len(output_data['individual_bugs'])} 个bug的详细信息（样本）")

def main():
    # analyze.py 所在目录：scripts/
    script_dir = Path(__file__).resolve().parent

    # 项目根目录：llm_inference_engine_bugs/
    project_root = script_dir.parent

    input_file = project_root / 'data' / 'filtered_bugs_with_diffs.json'
    output_file = project_root / 'data' / 'size_relationship_analysis.json'

    if not input_file.exists():
        print(f"错误: 找不到输入文件 {input_file}")
        return

    analyze_size_relationships(str(input_file), str(output_file))


if __name__ == '__main__':
    main()