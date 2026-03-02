#!/usr/bin/env python3
"""
根据重新划分的变更规模（Change Size）绘制柱状图和饼状图。
数据来源: data/change_size_reclassified.json
"""

import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import matplotlib.font_manager as fm
import sys

# 设置编码
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# 语言配置
LANGUAGE = "zh"

LABELS = {
    "en": {
        "pie_title": "Distribution of Bug Fix Change Size",
        "bar_title": "Frequency of Bug Fix Change Size",
        "total_bugs": "Total Bugs",
        "frequency": "Number of Bugs",
        "size_category": "Change Size (Added + Removed Lines)"
    },
    "zh": {
        "pie_title": "Bug修复变更规模分布",
        "bar_title": "Bug修复变更规模分布（柱状图）",
        "total_bugs": "总Bug数",
        "frequency": "Bug数量",
        "size_category": "变更规模 (添加 + 删除行数)"
    }
}

# 颜色方案
COLORS = [
    "#FF9999",  # 1. ≤10
    "#66B2FF",  # 2. 11-30
    "#99FF99",  # 3. 31-70
    "#FFCC99",  # 4. 71-150
    "#FFD700",  # 5. 151-310
    "#FF99CC",  # 6. 311-600
    "#C0C0C0"   # 7. >600
]

def setup_chinese_font():
    if LANGUAGE == "zh":
        chinese_fonts = ['SimHei', 'Microsoft YaHei', 'STHeiti', 'Noto Sans CJK SC', 'WenQuanYi Micro Hei']
        for font_name in chinese_fonts:
            try:
                font_list = [f.name for f in fm.fontManager.ttflist]
                if font_name in font_list:
                    plt.rcParams['font.sans-serif'] = [font_name]
                    plt.rcParams['axes.unicode_minus'] = False
                    return True
            except:
                continue
    return False

def load_data(json_file: str):
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['distribution'], data['total_bugs_with_diff']

def create_charts():
    setup_chinese_font()
    
    input_file = Path("data/change_size_reclassified.json")
    pie_output = Path("plot/change_size_pie_chart.png")
    bar_output = Path("plot/change_size_bar_chart.png")
    
    if not input_file.exists():
        print(f"错误: 找不到文件 {input_file}")
        return

    distribution, total_bugs = load_data(input_file)
    
    # 按照类别排序 (1. 2. 3...)
    sorted_keys = sorted(distribution.keys())
    values = [distribution[k] for k in sorted_keys]
    
    # --- 饼状图 ---
    print("正在创建饼状图...")
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 格式化标签显示百分比和数量
    labels_with_info = []
    for k in sorted_keys:
        v = distribution[k]
        pct = (v / total_bugs) * 100
        labels_with_info.append(f"{k}\n{v:,} ({pct:.1f}%)")
        
    wedges, texts, autotexts = ax.pie(
        values, 
        labels=labels_with_info,
        autopct='', 
        startangle=140, 
        colors=COLORS,
        textprops={'fontsize': 10, 'weight': 'bold'}
    )
    
    ax.set_title(LABELS[LANGUAGE]["pie_title"], fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(pie_output, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 饼状图已保存: {pie_output}")

    # --- 柱状图 ---
    print("正在创建柱状图...")
    fig, ax = plt.subplots(figsize=(12, 7))
    
    bars = ax.bar(sorted_keys, values, color=COLORS, edgecolor='black', alpha=0.8)
    
    # 在柱子上方添加数值
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 50,
                f'{int(height):,}', ha='center', va='bottom', fontweight='bold')
    
    ax.set_title(LABELS[LANGUAGE]["bar_title"], fontsize=16, fontweight='bold', pad=20)
    ax.set_ylabel(LABELS[LANGUAGE]["frequency"], fontsize=12, fontweight='bold')
    ax.set_xlabel(LABELS[LANGUAGE]["size_category"], fontsize=12, fontweight='bold')
    
    # 添加总数标注
    ax.text(0.95, 0.95, f"{LABELS[LANGUAGE]['total_bugs']}: {total_bugs:,}", 
            transform=ax.transAxes, ha='right', va='top', 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.xticks(rotation=15)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(bar_output, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 柱状图已保存: {bar_output}")

if __name__ == "__main__":
    create_charts()

