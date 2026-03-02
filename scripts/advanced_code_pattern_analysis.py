#!/usr/bin/env python3
"""
基于系统化框架的代码层面深度分析
分析8847个bug的代码缺陷模式
"""

import json
import re
import os
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any, Set
import sys

# 设置UTF-8编码
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

class AdvancedCodePatternAnalyzer:
    """高级代码模式分析器"""
    
    def __init__(self):
        self.patterns = {
            # A. 代码结构与控制流方面
            'A1_wrong_control_flow': {
                'name': '错误的控制流路径',
                'patterns': [
                    r'if\s*\([^)]*\)\s*\{[^}]*\}',  # if条件检查
                    r'else\s*\{',  # else分支
                    r'return\s+',  # 提前返回
                    r'throw\s+', r'raise\s+',  # 异常抛出
                    r'goto\s+',  # goto语句
                ],
                'indicators': [
                    r'未初始化|uninitialized|not initialized',
                    r'漏检|missing check|missing validation',
                    r'顺序错误|wrong order|incorrect order',
                ]
            },
            'A2_boundary_check_missing': {
                'name': '边界条件处理不足',
                'patterns': [
                    r'\[.*\]',  # 数组访问
                    r'\.at\s*\(',  # at()访问
                    r'\.size\s*\(\)', r'\.length\s*\(\)', r'len\s*\(',  # 长度检查
                    r'<|>|<=|>=',  # 比较操作
                ],
                'indicators': [
                    r'越界|out of bounds|index out of range',
                    r'null|nullptr|None',  # null检查
                    r'边界|boundary|bounds check',
                    r'维度|dimension|shape',
                ]
            },
            'A3_incomplete_branch_coverage': {
                'name': '分支覆盖不完整（ROPO问题）',
                'patterns': [
                    r'switch\s*\(', r'case\s+',  # switch-case
                    r'if\s+.*elif|else if',  # 多个条件分支
                    r'match\s+',  # pattern matching
                ],
                'indicators': [
                    r'漏了|missing case|未处理',
                    r'同类|similar|same pattern',
                    r'冗余|redundant',
                ]
            },
            
            # B. 数据流/状态流方面
            'B4_data_misuse': {
                'name': '数据流错配（data misuse）',
                'patterns': [
                    r'\.shape', r'\.dtype', r'\.size',  # tensor属性
                    r'reshape|view|transpose',  # 形状操作
                    r'int8|int16|int32|int64|float32|float64',  # 类型
                    r'cast|convert|as_type',  # 类型转换
                ],
                'indicators': [
                    r'shape|维度|dimension',
                    r'dtype|类型|type',
                    r'溢出|overflow|underflow',
                    r'sanitize|validate|check',
                ]
            },
            'B5_memory_management_error': {
                'name': '内存管理错误',
                'patterns': [
                    r'malloc\s*\(|calloc\s*\(|realloc\s*\(',  # C内存分配
                    r'free\s*\(',  # C内存释放
                    r'new\s+|delete\s+',  # C++内存管理
                    r'std::unique_ptr|std::shared_ptr|std::make_unique|std::make_shared',  # 智能指针
                    r'cudaMalloc|cudaFree|cudaMemcpy',  # CUDA内存
                    r'\.release\s*\(|\.dispose\s*\('  # 资源释放
                ],
                'indicators': [
                    r'内存泄漏|memory leak|leak',
                    r'use after free|use-after-free|UAF',
                    r'双重释放|double free',
                    r'未释放|not freed|not released',
                ]
            },
            'B6_concurrency_error': {
                'name': '锁与并发状态错误',
                'patterns': [
                    r'lock\s*\(|unlock\s*\(|acquire\s*\(|release\s*\(',
                    r'mutex|semaphore|condition_variable',
                    r'std::lock|std::unique_lock|std::shared_lock',
                    r'thread|pthread|std::thread',
                    r'atomic|std::atomic',
                ],
                'indicators': [
                    r'死锁|deadlock',
                    r'竞争条件|race condition',
                    r'未持有锁|lock not held',
                    r'并发|concurrency|thread',
                ]
            },
            
            # C. 代码实现策略方面
            'C7_algorithm_assumption_violation': {
                'name': '算法假设被破坏',
                'patterns': [
                    r'assert\s*\(',  # 断言
                    r'assume|假设',
                    r'precondition|postcondition',
                ],
                'indicators': [
                    r'假设|assumption|assume',
                    r'非法|invalid|illegal',
                    r'预期|expected|assumed',
                    r'破坏|violate|break',
                ]
            },
            'C8_offset_index_calculation_error': {
                'name': '偏移量/索引计算错误',
                'patterns': [
                    r'stride|offset|index',
                    r'\+\s*\d+|-\s*\d+',  # 偏移计算
                    r'\*\s*\d+|\/\s*\d+',  # 乘除计算
                    r'bytes|sizeof',
                ],
                'indicators': [
                    r'stride|步长',
                    r'offset|偏移',
                    r'溢出|overflow',
                    r'索引|index|计算错误',
                ]
            },
            'C9_code_duplication_inconsistency': {
                'name': '代码重复导致一致性错误',
                'patterns': [
                    r'CPU|GPU|cuda|opencl',  # 多平台实现
                    r'kernel|device|host',
                    r'version|v1|v2',  # 版本
                ],
                'indicators': [
                    r'重复|duplicate|copy',
                    r'不一致|inconsistent',
                    r'同类|similar|same',
                    r'漏修|missing fix',
                ]
            },
            
            # D. 开发过程/补丁方面
            'D10_incomplete_fix': {
                'name': '不完整修复（Incomplete Fix）',
                'patterns': [
                    r'fix|修复|bug',
                    r'partial|部分|不完全',
                ],
                'indicators': [
                    r'只修|only fix|partial fix',
                    r'未处理|not handled|missing',
                    r'根因|root cause',
                    r'引入新bug|introduce|regression',
                ]
            },
            'D11_api_misuse': {
                'name': 'API误用/上下游协同问题',
                'patterns': [
                    r'API|api|interface',
                    r'call|调用|invoke',
                    r'parameter|参数|arg',
                    r'sync|synchronize|同步',
                ],
                'indicators': [
                    r'API|接口',
                    r'参数错误|wrong parameter|invalid arg',
                    r'未检查|not checked|missing validation',
                    r'同步|sync|synchronize',
                ]
            },
        }
    
    def analyze_diff(self, diff_content: str, title: str = "", description: str = "") -> Dict[str, Any]:
        """分析单个diff，识别代码缺陷模式"""
        if not diff_content or diff_content == "no_diff_available":
            return None
        
        results = {
            'patterns_detected': [],
            'pattern_details': {},
            'confidence_scores': {},
        }
        
        # 合并所有文本用于分析
        all_text = f"{title}\n{description}\n{diff_content}".lower()
        
        # 提取添加和删除的代码行
        added_lines = re.findall(r'^\+(?!\+{3})(.*)', diff_content, re.MULTILINE)
        removed_lines = re.findall(r'^\-(?!\-{3})(.*)', diff_content, re.MULTILINE)
        added_code = '\n'.join(added_lines)
        removed_code = '\n'.join(removed_lines)
        
        # 分析每个模式
        for pattern_id, pattern_info in self.patterns.items():
            pattern_name = pattern_info['name']
            pattern_regexes = pattern_info['patterns']
            indicators = pattern_info['indicators']
            
            # 检查代码模式
            pattern_matches = 0
            for regex in pattern_regexes:
                if re.search(regex, diff_content, re.IGNORECASE | re.MULTILINE):
                    pattern_matches += 1
            
            # 检查指标关键词
            indicator_matches = 0
            for indicator in indicators:
                if re.search(indicator, all_text, re.IGNORECASE):
                    indicator_matches += 1
            
            # 计算置信度
            pattern_score = min(pattern_matches / len(pattern_regexes), 1.0) if pattern_regexes else 0
            indicator_score = min(indicator_matches / len(indicators), 1.0) if indicators else 0
            confidence = (pattern_score * 0.7 + indicator_score * 0.3) if (pattern_score > 0 or indicator_score > 0) else 0
            
            # 如果置信度足够高，认为检测到了该模式
            if confidence > 0.3:  # 阈值可调
                results['patterns_detected'].append(pattern_id)
                results['pattern_details'][pattern_id] = {
                    'name': pattern_name,
                    'pattern_matches': pattern_matches,
                    'indicator_matches': indicator_matches,
                    'confidence': confidence,
                    'evidence': []
                }
                
                # 收集证据
                for line in added_lines[:5]:  # 只取前5行作为证据
                    if any(re.search(regex, line, re.IGNORECASE) for regex in pattern_regexes):
                        results['pattern_details'][pattern_id]['evidence'].append(line.strip()[:100])
        
        return results
    
    def detect_specific_patterns(self, diff_content: str) -> Dict[str, Any]:
        """检测特定的代码模式"""
        patterns = {
            'null_check_added': False,
            'boundary_check_added': False,
            'error_handling_added': False,
            'type_cast_added': False,
            'memory_alloc_added': False,
            'memory_free_added': False,
            'lock_added': False,
            'assert_added': False,
            'shape_check_added': False,
            'index_calculation_fixed': False,
        }
        
        added_lines = re.findall(r'^\+(?!\+{3})(.*)', diff_content, re.MULTILINE)
        added_code = '\n'.join(added_lines)
        
        # 检测添加的模式
        if re.search(r'if\s*\(.*==\s*nullptr|if\s+.*is\s+None|if\s*\(.*==\s*NULL', added_code, re.IGNORECASE):
            patterns['null_check_added'] = True
        
        if re.search(r'if\s*\(.*<|if\s*\(.*>|if\s*\(.*<=|if\s*\(.*>=|\.size\s*\(\)|len\s*\(', added_code, re.IGNORECASE):
            patterns['boundary_check_added'] = True
        
        if re.search(r'catch|except|throw|raise|error|Error', added_code, re.IGNORECASE):
            patterns['error_handling_added'] = True
        
        if re.search(r'cast|convert|\.astype|int\s*\(|float\s*\(', added_code, re.IGNORECASE):
            patterns['type_cast_added'] = True
        
        if re.search(r'malloc|new\s+|cudaMalloc|std::make_unique|std::make_shared', added_code, re.IGNORECASE):
            patterns['memory_alloc_added'] = True
        
        if re.search(r'free\s*\(|delete\s+|cudaFree|\.release\s*\(' , added_code, re.IGNORECASE):
            patterns['memory_free_added'] = True
        
        if re.search(r'lock|mutex|acquire', added_code, re.IGNORECASE):
            patterns['lock_added'] = True
        
        if re.search(r'assert\s*\(', added_code, re.IGNORECASE):
            patterns['assert_added'] = True
        
        if re.search(r'\.shape|\.size|dimension|维度', added_code, re.IGNORECASE):
            patterns['shape_check_added'] = True
        
        if re.search(r'stride|offset|index.*\+|index.*-|index.*\*', added_code, re.IGNORECASE):
            patterns['index_calculation_fixed'] = True
        
        return patterns

def analyze_all_bugs(input_file: str):
    """分析所有bug"""
    print("正在加载数据文件...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    bugs = data.get('bugs', {})
    print(f"总bug数: {len(bugs):,}")
    
    analyzer = AdvancedCodePatternAnalyzer()
    
    # 统计信息
    stats = {
        'total_bugs': len(bugs),
        'bugs_with_diff': 0,
        'bugs_without_diff': 0,
        'pattern_frequency': Counter(),
        'pattern_co_occurrence': defaultdict(int),
        'pattern_by_project': defaultdict(lambda: Counter()),
        'pattern_by_symptom': defaultdict(lambda: Counter()),
        'specific_patterns': {
            'null_check_added': 0,
            'boundary_check_added': 0,
            'error_handling_added': 0,
            'type_cast_added': 0,
            'memory_alloc_added': 0,
            'memory_free_added': 0,
            'lock_added': 0,
            'assert_added': 0,
            'shape_check_added': 0,
            'index_calculation_fixed': 0,
        },
        'category_distribution': {
            'A_control_flow': 0,
            'B_data_state_flow': 0,
            'C_implementation_strategy': 0,
            'D_development_patch': 0,
        },
        'detailed_results': []
    }
    
    print("\n正在分析代码模式...")
    for i, (url, bug_info) in enumerate(bugs.items()):
        if (i + 1) % 1000 == 0:
            print(f"  已处理: {i + 1:,}/{len(bugs):,}")
        
        diff = bug_info.get('diff')
        if not diff or diff == "no_diff_available":
            stats['bugs_without_diff'] += 1
            continue
        
        stats['bugs_with_diff'] += 1
        
        # 分析代码模式
        analysis_result = analyzer.analyze_diff(
            diff,
            bug_info.get('title', ''),
            bug_info.get('description', '')
        )
        
        if not analysis_result:
            continue
        
        # 统计模式频率
        detected_patterns = analysis_result['patterns_detected']
        for pattern_id in detected_patterns:
            stats['pattern_frequency'][pattern_id] += 1
            
            # 分类统计
            if pattern_id.startswith('A'):
                stats['category_distribution']['A_control_flow'] += 1
            elif pattern_id.startswith('B'):
                stats['category_distribution']['B_data_state_flow'] += 1
            elif pattern_id.startswith('C'):
                stats['category_distribution']['C_implementation_strategy'] += 1
            elif pattern_id.startswith('D'):
                stats['category_distribution']['D_development_patch'] += 1
        
        # 模式共现
        for i, p1 in enumerate(detected_patterns):
            for p2 in detected_patterns[i+1:]:
                pair = tuple(sorted([p1, p2]))
                stats['pattern_co_occurrence'][pair] += 1
        
        # 按项目统计
        project = url.split('github.com/')[1].split('/')[0] if 'github.com/' in url else 'unknown'
        for pattern_id in detected_patterns:
            stats['pattern_by_project'][project][pattern_id] += 1
        
        # 按症状统计
        symptom = bug_info.get('symptom', 'unknown')
        for pattern_id in detected_patterns:
            stats['pattern_by_symptom'][symptom][pattern_id] += 1
        
        # 检测特定模式
        specific_patterns = analyzer.detect_specific_patterns(diff)
        for pattern_name, detected in specific_patterns.items():
            if detected:
                stats['specific_patterns'][pattern_name] += 1
        
        # 保存详细结果（只保存前100个作为示例）
        if len(stats['detailed_results']) < 100:
            stats['detailed_results'].append({
                'url': url,
                'title': bug_info.get('title', ''),
                'patterns': detected_patterns,
                'specific_patterns': specific_patterns,
            })
    
    # 输出结果
    print("\n" + "="*80)
    print("基于系统化框架的代码层面深度分析结果")
    print("="*80)
    
    print(f"\n📊 基本统计:")
    print(f"  总bug数: {stats['total_bugs']:,}")
    print(f"  有diff的bug: {stats['bugs_with_diff']:,} ({stats['bugs_with_diff']/stats['total_bugs']*100:.1f}%)")
    print(f"  无diff的bug: {stats['bugs_without_diff']:,}")
    
    print(f"\n📋 缺陷类别分布:")
    total_detected = sum(stats['category_distribution'].values())
    if total_detected > 0:
        for category, count in stats['category_distribution'].items():
            pct = count / total_detected * 100
            category_name = {
                'A_control_flow': 'A. 代码结构与控制流方面',
                'B_data_state_flow': 'B. 数据流/状态流方面',
                'C_implementation_strategy': 'C. 代码实现策略方面',
                'D_development_patch': 'D. 开发过程/补丁方面',
            }.get(category, category)
            print(f"  {category_name:35s}: {count:6,} ({pct:5.1f}%)")
    
    print(f"\n🔍 具体缺陷模式频率 (Top 15):")
    for pattern_id, count in stats['pattern_frequency'].most_common(15):
        pattern_name = analyzer.patterns.get(pattern_id, {}).get('name', pattern_id)
        pct = count / stats['bugs_with_diff'] * 100
        print(f"  {pattern_name:45s}: {count:6,} ({pct:5.1f}%)")
    
    print(f"\n🔗 常见模式共现 (Top 10):")
    for (p1, p2), count in sorted(stats['pattern_co_occurrence'].items(), key=lambda x: x[1], reverse=True)[:10]:
        name1 = analyzer.patterns.get(p1, {}).get('name', p1)
        name2 = analyzer.patterns.get(p2, {}).get('name', p2)
        print(f"  {name1[:25]:25s} + {name2[:25]:25s}: {count:5,}")
    
    print(f"\n🛠️  具体修复模式统计:")
    for pattern_name, count in stats['specific_patterns'].items():
        pct = count / stats['bugs_with_diff'] * 100
        pattern_display = {
            'null_check_added': '添加空指针检查',
            'boundary_check_added': '添加边界检查',
            'error_handling_added': '添加错误处理',
            'type_cast_added': '添加类型转换',
            'memory_alloc_added': '添加内存分配',
            'memory_free_added': '添加内存释放',
            'lock_added': '添加锁机制',
            'assert_added': '添加断言',
            'shape_check_added': '添加形状检查',
            'index_calculation_fixed': '修复索引计算',
        }.get(pattern_name, pattern_name)
        print(f"  {pattern_display:30s}: {count:6,} ({pct:5.1f}%)")
    
    print(f"\n📦 按项目统计缺陷模式 (Top 5):")
    for project in sorted(stats['pattern_by_project'].keys()):
        print(f"\n  {project}:")
        for pattern_id, count in stats['pattern_by_project'][project].most_common(5):
            pattern_name = analyzer.patterns.get(pattern_id, {}).get('name', pattern_id)
            print(f"    {pattern_name[:40]:40s}: {count:5,}")
    
    print(f"\n🏥 按症状统计缺陷模式 (Top 5):")
    for symptom in sorted(stats['pattern_by_symptom'].keys())[:10]:  # 只显示前10个症状
        if len(stats['pattern_by_symptom'][symptom]) > 0:
            print(f"\n  {symptom}:")
            for pattern_id, count in stats['pattern_by_symptom'][symptom].most_common(5):
                pattern_name = analyzer.patterns.get(pattern_id, {}).get('name', pattern_id)
                print(f"    {pattern_name[:40]:40s}: {count:5,}")
    
    # 保存结果
    output_file = Path("data/advanced_code_pattern_analysis.json")
    output_data = {
        'summary': {
            'total_bugs': stats['total_bugs'],
            'bugs_with_diff': stats['bugs_with_diff'],
            'bugs_without_diff': stats['bugs_without_diff'],
        },
        'category_distribution': stats['category_distribution'],
        'pattern_frequency': dict(stats['pattern_frequency']),
        'pattern_co_occurrence': {f"{p1}+{p2}": count for (p1, p2), count in stats['pattern_co_occurrence'].items()},
        'specific_patterns': stats['specific_patterns'],
        'pattern_by_project': {k: dict(v) for k, v in stats['pattern_by_project'].items()},
        'pattern_by_symptom': {k: dict(v) for k, v in stats['pattern_by_symptom'].items()},
        'pattern_definitions': {pid: {'name': info['name']} for pid, info in analyzer.patterns.items()},
        'sample_results': stats['detailed_results'][:20],  # 只保存前20个示例
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ 详细结果已保存到: {output_file}")
    print("="*80)

if __name__ == "__main__":
    input_file = "data/filtered_bugs_with_diffs.json"
    analyze_all_bugs(input_file)


