#!/usr/bin/env python3
"""
Script to plot a heatmap of repair patterns vs. repair patterns co-occurrence.
Shows percentage of co-occurrence based on each pattern's total frequency.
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

# Language configuration
LANGUAGE = "zh"  # "en" or "zh"

# Translations
LABELS = {
    "en": {
        "title": "Co-occurrence Heatmap of Repair Patterns (Percentage)",
        "xlabel": "Repair Pattern",
        "ylabel": "Repair Pattern",
        "cbar_label": "Co-occurrence Rate (%)",
    },
    "zh": {
        "title": "修复模式共现关系热力图（百分比）",
        "xlabel": "修复模式",
        "ylabel": "修复模式",
        "cbar_label": "共现率 (%)",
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
    output_file = Path("plot/pattern_pattern_heatmap.png")
    
    if not input_file.exists():
        # Try absolute path if relative fails
        input_file = Path("d:/VSCode/llm_inference_engine_bugs/data/code_features_analysis.json")
        output_file = Path("d:/VSCode/llm_inference_engine_bugs/plot/pattern_pattern_heatmap.png")

    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    pattern_freq = data.get('pattern_frequency', {})
    pattern_co_occurrence = data.get('pattern_co_occurrence', {})
    
    # Filter out excluded patterns
    patterns = sorted([p for p in pattern_freq.keys() if p not in EXCLUDED_PATTERNS])
    n = len(patterns)
    
    # Initialize matrix with co-occurrence counts
    matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            if i == j:
                # Diagonal: total frequency of that pattern
                matrix[i][j] = pattern_freq[patterns[i]]
            else:
                # Off-diagonal: check both p1+p2 and p2+p1
                p1, p2 = patterns[i], patterns[j]
                key1 = f"{p1}+{p2}"
                key2 = f"{p2}+{p1}"
                count = pattern_co_occurrence.get(key1, pattern_co_occurrence.get(key2, 0))
                matrix[i][j] = count
    
    # Calculate percentages: normalize each row by the pattern's total frequency
    # For each pattern (row), calculate what percentage of its occurrences co-occur with each other pattern
    pattern_frequencies = np.array([pattern_freq[p] for p in patterns])
    # Avoid division by zero
    pattern_frequencies[pattern_frequencies == 0] = 1
    
    # Convert co-occurrence counts to percentages
    percentage_matrix = np.zeros((n, n))
    for i in range(n):
        total_freq = pattern_frequencies[i]
        for j in range(n):
            if i == j:
                # Diagonal: set to NaN so it won't be colored
                percentage_matrix[i][j] = np.nan
            else:
                # Off-diagonal: co-occurrence count / total frequency * 100
                co_occur_count = matrix[i][j]
                percentage_matrix[i][j] = (co_occur_count / total_freq) * 100
    
    # Create display names
    display_names = [PATTERN_NAMES[lang].get(p, p) for p in patterns]
    
    df = pd.DataFrame(percentage_matrix, index=display_names, columns=display_names)
    
    # Plot
    plt.figure(figsize=(14, 12))
    
    # Draw heatmap with percentage format
    # mask parameter will hide NaN values (diagonal)
    ax = sns.heatmap(df, annot=True, fmt=".1f", cmap="YlGnBu", 
                    linewidths=.5, cbar_kws={'label': LABELS[lang]["cbar_label"]},
                    vmin=0, vmax=100, mask=df.isna())  # mask NaN values
    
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
    print(f"Note: Values show the percentage of each pattern's occurrences that co-occur with other patterns")
    print(f"Diagonal cells are masked (not colored)")

if __name__ == "__main__":
    main()