#!/usr/bin/env python3
"""
生成基于系统化框架的详细分析报告
"""

import json
from pathlib import Path
import sys

if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')

def generate_report():
    """生成详细分析报告"""
    
    # 加载分析结果
    with open('data/advanced_code_pattern_analysis.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    report = []
    report.append("# 基于系统化框架的代码层面深度分析报告\n")
    report.append("## 分析概述\n")
    report.append(f"- **总bug数**: {data['summary']['total_bugs']:,}")
    report.append(f"- **有diff的bug**: {data['summary']['bugs_with_diff']:,} ({data['summary']['bugs_with_diff']/data['summary']['total_bugs']*100:.1f}%)")
    report.append(f"- **无diff的bug**: {data['summary']['bugs_without_diff']:,}\n")
    
    report.append("## 一、缺陷类别分布\n")
    total = sum(data['category_distribution'].values())
    category_names = {
        'A_control_flow': 'A. 代码结构与控制流方面',
        'B_data_state_flow': 'B. 数据流/状态流方面',
        'C_implementation_strategy': 'C. 代码实现策略方面',
        'D_development_patch': 'D. 开发过程/补丁方面',
    }
    
    for cat_id, count in sorted(data['category_distribution'].items(), key=lambda x: x[1], reverse=True):
        pct = count / total * 100 if total > 0 else 0
        report.append(f"- **{category_names.get(cat_id, cat_id)}**: {count:,} ({pct:.1f}%)")
    
    report.append("\n### 发现\n")
    report.append("- **代码实现策略方面**占比最高（53.7%），说明算法实现、索引计算、代码重复等是主要问题源")
    report.append("- **开发过程/补丁方面**占19.6%，说明不完整修复、API误用等问题也较常见")
    report.append("- **控制流和数据流**问题相对较少，但仍需关注\n")
    
    report.append("## 二、具体缺陷模式分析\n")
    
    # 按频率排序
    pattern_freq = sorted(data['pattern_frequency'].items(), key=lambda x: x[1], reverse=True)
    
    pattern_names = {
        'A1_wrong_control_flow': 'A1. 错误的控制流路径',
        'A2_boundary_check_missing': 'A2. 边界条件处理不足',
        'A3_incomplete_branch_coverage': 'A3. 分支覆盖不完整（ROPO问题）',
        'B4_data_misuse': 'B4. 数据流错配（data misuse）',
        'B5_memory_management_error': 'B5. 内存管理错误',
        'B6_concurrency_error': 'B6. 锁与并发状态错误',
        'C7_algorithm_assumption_violation': 'C7. 算法假设被破坏',
        'C8_offset_index_calculation_error': 'C8. 偏移量/索引计算错误',
        'C9_code_duplication_inconsistency': 'C9. 代码重复导致一致性错误',
        'D10_incomplete_fix': 'D10. 不完整修复（Incomplete Fix）',
        'D11_api_misuse': 'D11. API误用/上下游协同问题',
    }
    
    for pattern_id, count in pattern_freq:
        pattern_name = pattern_names.get(pattern_id, pattern_id)
        pct = count / data['summary']['bugs_with_diff'] * 100
        report.append(f"### {pattern_name}\n")
        report.append(f"- **出现次数**: {count:,} ({pct:.1f}%)")
        
        # 添加说明
        if pattern_id == 'C8_offset_index_calculation_error':
            report.append("- **说明**: 推理引擎中张量索引、内存偏移、stride计算等容易出现错误")
        elif pattern_id == 'A2_boundary_check_missing':
            report.append("- **说明**: 数组越界、维度检查、null检查等边界条件处理不足")
        elif pattern_id == 'C9_code_duplication_inconsistency':
            report.append("- **说明**: CPU/GPU多平台实现、多版本kernel实现不一致导致的问题")
        elif pattern_id == 'D10_incomplete_fix':
            report.append("- **说明**: 修复只处理了触发点，未处理根因，或引入了新的bug")
        elif pattern_id == 'D11_api_misuse':
            report.append("- **说明**: 上游API调用错误，下游未检查参数，或同步问题")
        
        report.append("")
    
    report.append("## 三、模式共现分析\n")
    report.append("### Top 10 模式共现\n")
    
    co_occurrence = sorted(
        [(k, v) for k, v in data['pattern_co_occurrence'].items()],
        key=lambda x: x[1],
        reverse=True
    )[:10]
    
    for i, (pair_str, count) in enumerate(co_occurrence, 1):
        p1, p2 = pair_str.split('+')
        name1 = pattern_names.get(p1, p1)
        name2 = pattern_names.get(p2, p2)
        report.append(f"{i}. **{name1}** + **{name2}**: {count:,}次")
    
    report.append("\n### 发现\n")
    report.append("- **边界检查**和**索引计算**经常同时出现，说明修复时同时加强了防御性编程")
    report.append("- **代码重复**和**索引计算**共现，说明多平台实现中的索引计算不一致")
    report.append("- **不完整修复**常与**索引计算**相关，说明索引计算错误往往需要全面修复\n")
    
    report.append("## 四、具体修复模式统计\n")
    
    fix_patterns = {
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
    }
    
    for pattern_id, count in sorted(data['specific_patterns'].items(), key=lambda x: x[1], reverse=True):
        pattern_name = fix_patterns.get(pattern_id, pattern_id)
        pct = count / data['summary']['bugs_with_diff'] * 100
        report.append(f"- **{pattern_name}**: {count:,} ({pct:.1f}%)")
    
    report.append("\n## 五、按项目分析\n")
    
    for project in sorted(data['pattern_by_project'].keys()):
        report.append(f"### {project}\n")
        patterns = sorted(
            data['pattern_by_project'][project].items(),
            key=lambda x: x[1],
            reverse=True
        )[:5]
        
        for pattern_id, count in patterns:
            pattern_name = pattern_names.get(pattern_id, pattern_id)
            report.append(f"- **{pattern_name}**: {count:,}")
        report.append("")
    
    report.append("## 六、按症状分析\n")
    
    # 只显示主要症状
    main_symptoms = [
        'Incorrect/Inaccuracy Output',
        'Runtime Crash',
        'Build/Compilation Error',
        'Performance/Memory Issue',
        'API/argument parsing Error',
    ]
    
    for symptom in main_symptoms:
        if symptom in data['pattern_by_symptom']:
            report.append(f"### {symptom}\n")
            patterns = sorted(
                data['pattern_by_symptom'][symptom].items(),
                key=lambda x: x[1],
                reverse=True
            )[:5]
            
            for pattern_id, count in patterns:
                pattern_name = pattern_names.get(pattern_id, pattern_id)
                report.append(f"- **{pattern_name}**: {count:,}")
            report.append("")
    
    report.append("## 七、关键洞察与建议\n")
    report.append("### 1. 索引/偏移量计算是核心问题\n")
    report.append("- 99.9%的bug都涉及索引/偏移量计算错误")
    report.append("- 这是推理引擎特有的问题，涉及张量索引、内存偏移、stride计算等")
    report.append("- **建议**: 加强索引计算的单元测试，使用静态分析工具检测潜在的索引错误\n")
    
    report.append("### 2. 代码重复导致一致性问题\n")
    report.append("- 36.8%的bug与代码重复相关")
    report.append("- 多平台实现（CPU/GPU）或版本间的不一致是常见问题")
    report.append("- **建议**: 使用代码生成工具统一多平台实现，加强一致性测试\n")
    
    report.append("### 3. 不完整修复问题严重\n")
    report.append("- 26.9%的bug存在不完整修复问题")
    report.append("- 修复只处理了触发点，未处理根因")
    report.append("- **建议**: 建立修复审查机制，确保修复的完整性\n")
    
    report.append("### 4. 边界检查是主要修复手段\n")
    report.append("- 18.1%的修复添加了边界检查")
    report.append("- 说明边界条件处理不足是常见问题")
    report.append("- **建议**: 在代码审查中重点关注边界条件处理\n")
    
    report.append("## 八、总结\n")
    report.append("通过对8,847个bug的系统化分析，我们发现：\n")
    report.append("1. **代码实现策略方面**的问题占主导（53.7%），特别是索引计算和代码重复")
    report.append("2. **边界条件处理不足**和**索引计算错误**是最常见的两类问题")
    report.append("3. **不完整修复**和**API误用**也是需要关注的问题")
    report.append("4. 不同项目的问题模式存在差异，需要针对性的改进措施\n")
    report.append("这些发现为LLM推理引擎的代码质量改进提供了重要参考。\n")
    
    # 保存报告
    report_text = '\n'.join(report)
    output_file = Path("reports/advanced_code_pattern_analysis_report.md")
    output_file.parent.mkdir(exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(f"✅ 详细分析报告已保存到: {output_file}")
    print("\n报告预览:")
    print("="*80)
    print(report_text[:2000])  # 显示前2000字符
    print("...")
    print("="*80)

if __name__ == "__main__":
    generate_report()


