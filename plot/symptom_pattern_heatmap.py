#!/usr/bin/env python3
"""
Script to plot a heatmap of bug symptoms vs. code fix patterns.
Shows percentage of bugs in each symptom category that use each fix pattern.
Fixed with robust Chinese font support for Windows.
"""

import json
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.font_manager as fm
from collections import Counter

# Language configuration
LANGUAGE = "zh"  # "en" or "zh"

# Translations
LABELS = {
    "en": {
        "title": "Fix Pattern Usage Rate by Symptom (Percentage)",
        "xlabel": "Fix Pattern",
        "ylabel": "Bug Symptom",
        "cbar_label": "Percentage (%)",
    },
    "zh": {
        "title": "各故障症状中修复模式使用率",
        "xlabel": "修复模式",
        "ylabel": "故障症状",
        "cbar_label": "使用率 (%)",
    }
}

PATTERN_NAMES = {
    "en": {
        "boundary_check": "Boundary Check",
        "comment": "Comment",
        "api_change": "API Change",
        "error_handling": "Error Handling",
        "logging": "Logging",
        "condition_fix": "Condition Fix",
        "type_cast": "Type Cast",
        "null_check": "Null Check",
        "loop_fix": "Loop Fix",
        "memory_management": "Memory Management",
        "assert": "Assert"
    },
    "zh": {
        "boundary_check": "边界检查",
        "comment": "注释",
        "api_change": "API变更",
        "error_handling": "错误处理",
        "logging": "日志",
        "condition_fix": "条件修复",
        "type_cast": "类型转换",
        "null_check": "空指针检查",
        "loop_fix": "循环修复",
        "memory_management": "内存管理",
        "assert": "断言"
    }
}

SYMPTOM_NAMES = {
    "en": {
        "API/argument parsing Error": "API/Args Error",
        "Hardware/Backend Compatibility Issue": "Hardware/Backend",
        "Incorrect/Inaccuracy Output": "Incorrect Output",
        "Runtime Crash": "Runtime Crash",
        "Model Loading Error": "Model Loading",
        "Build/Compilation Error": "Build Error",
        "Performance/Memory Issue": "Perf/Memory",
        "Distributed Parallelism/Sharding Bug": "Distributed/Sharding",
        "Security vulnerability": "Security"
    },
    "zh": {
        "API/argument parsing Error": "API/参数解析错误",
        "Hardware/Backend Compatibility Issue": "硬件/后端兼容性",
        "Incorrect/Inaccuracy Output": "输出错误/不准确",
        "Runtime Crash": "运行时崩溃",
        "Model Loading Error": "模型加载错误",
        "Build/Compilation Error": "构建/编译错误",
        "Performance/Memory Issue": "性能/内存问题",
        "Distributed Parallelism/Sharding Bug": "分布式并行/分片",
        "Security vulnerability": "安全漏洞"
    }
}

# Patterns to exclude from the heatmap
EXCLUDED_PATTERNS = {'logging', 'comment'}

def get_chinese_font():
    """Find a valid Chinese font name from the system"""
    # Common names in Matplotlib/Windows/Linux
    chinese_fonts = [
        'Microsoft YaHei', 'SimHei', 'SimSun', 'STHeiti', 'SimHei', 
        'Hiragino Sans GB', 'Heiti SC', 'Arial Unicode MS',
        'Noto Sans CJK SC', 'WenQuanYi Micro Hei'
    ]
    
    available_fonts = [f.name for f in fm.fontManager.ttflist]
    for font in chinese_fonts:
        if font in available_fonts:
            return font
    return None

def count_bugs_per_symptom(bugs_data):
    """Count total number of bugs for each symptom"""
    symptom_counts = Counter()
    for url, bug_info in bugs_data.items():
        symptom = bug_info.get('symptom')
        if symptom and not symptom.startswith("other:"):
            symptom_counts[symptom] += 1
    return symptom_counts

def main():
    # Set theme FIRST
    sns.set_theme(style="white")
    
    # Font setup
    target_font = get_chinese_font()
    lang = LANGUAGE
    
    if LANGUAGE == "zh":
        if target_font:
            print(f"Using Chinese font: {target_font}")
            plt.rcParams['font.sans-serif'] = [target_font]
            plt.rcParams['axes.unicode_minus'] = False
        else:
            print("Warning: No Chinese font found. Falling back to English.")
            lang = "en"

    # Load data
    input_file = Path("data/code_features_analysis.json")
    bugs_file = Path("data/filtered_bugs_with_diffs.json")
    output_file = Path("plot/symptom_pattern_heatmap.png")
    
    if not input_file.exists():
        print(f"Error: {input_file} not found.")
        return
    
    if not bugs_file.exists():
        print(f"Error: {bugs_file} not found.")
        return

    # Load pattern frequency data
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Load bugs data to count bugs per symptom
    with open(bugs_file, 'r', encoding='utf-8') as f:
        bugs_data = json.load(f)
    
    bugs = bugs_data.get('bugs', {})
    symptom_bug_counts = count_bugs_per_symptom(bugs)
    
    symptom_data = data.get('symptom_patterns', {})
    target_symptoms = [s for s in symptom_data.keys() if not s.startswith("other:")]
    
    # Extract all patterns, excluding logging and comment
    all_patterns = set()
    for s in target_symptoms:
        for p in symptom_data[s].keys():
            if p not in EXCLUDED_PATTERNS:  # Filter out excluded patterns
                all_patterns.add(p)
    sorted_patterns = sorted(list(all_patterns))
    
    # Prepare matrix with raw counts
    matrix_data = []
    display_symptoms = []
    for s in target_symptoms:
        row = [symptom_data[s].get(p, 0) for p in sorted_patterns]
        matrix_data.append(row)
        display_symptoms.append(SYMPTOM_NAMES[lang].get(s, s))

    # Convert to numpy array for easier calculation
    matrix_array = np.array(matrix_data)
    
    # Calculate percentages: pattern count / total bugs in that symptom
    symptom_totals = np.array([symptom_bug_counts.get(s, 1) for s in target_symptoms])
    # Avoid division by zero
    symptom_totals[symptom_totals == 0] = 1
    # Reshape to column vector for broadcasting
    symptom_totals = symptom_totals.reshape(-1, 1)
    percentage_matrix = (matrix_array / symptom_totals) * 100
    
    # Create DataFrame with percentages
    display_patterns = [PATTERN_NAMES[lang].get(p, p) for p in sorted_patterns]
    df = pd.DataFrame(percentage_matrix, index=display_symptoms, columns=display_patterns)
    
    # Plot
    plt.figure(figsize=(16, 12))
    
    # Draw heatmap with percentage format
    ax = sns.heatmap(df, annot=True, fmt=".1f", cmap="YlGnBu", 
                    linewidths=.5, cbar_kws={'label': LABELS[lang]["cbar_label"]},
                    vmin=0, vmax=100)  # Set range to 0-100%
    
    # Force labels onto axes again to be sure
    ax.set_title(LABELS[lang]["title"], fontsize=18, pad=20)
    ax.set_xlabel(LABELS[lang]["xlabel"], fontsize=14)
    ax.set_ylabel(LABELS[lang]["ylabel"], fontsize=14)
    
    # Use the found font explicitly for tick labels if rcParams fails
    if target_font and lang == "zh":
        for item in ([ax.title, ax.xaxis.label, ax.yaxis.label] +
                     ax.get_xticklabels() + ax.get_yticklabels()):
            item.set_fontfamily(target_font)

    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.yticks(rotation=0, fontsize=12)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Success! Heatmap saved to: {output_file}")
    print(f"Note: Values show the percentage of bugs in each symptom category that use each fix pattern")
    print(f"Symptom bug counts: {dict(symptom_bug_counts)}")

if __name__ == "__main__":
    main()