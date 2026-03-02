#!/usr/bin/env python3
"""
制作9种修复模式的小提琴图，展示不同修复模式与代码变更规模的关系
y轴按指定区间划分
"""

import json
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
import warnings
import os
warnings.filterwarnings('ignore')

# Language configuration
LANGUAGE = "zh"  # "en" or "zh"

# 变更规模区间定义
SIZE_CATEGORIES = [
    (0, 10, "≤10lines"),
    (11, 30, "11-30lines"),
    (31, 70, "31-70lines"),
    (71, 150, "71-150lines"),  # 修正用户输入的错误
    (151, 310, "151-310lines"),
    (311, float('inf'), ">310lines")
]

# 修复模式翻译
PATTERN_NAMES = {
    "en": {
        "error_handling": "Error Handling",
        "null_check": "Null Check",
        "boundary_check": "Boundary Check",
        "type_cast": "Type Cast",
        "assert": "Assert",
        "condition_fix": "Condition Fix",
        "loop_fix": "Loop Fix",
        "memory_management": "Memory Management",
        "api_change": "API Change"
    },
    "zh": {
        "error_handling": "错误处理",
        "null_check": "空指针检查",
        "boundary_check": "边界检查",
        "type_cast": "类型转换",
        "assert": "断言",
        "condition_fix": "条件修复",
        "loop_fix": "循环修复",
        "memory_management": "内存管理",
        "api_change": "API变更"
    }
}

# 全局字体属性
chinese_font_prop = None

def get_category_center(category_index):
    """获取区间的中心值，用于y轴刻度位置"""
    min_val, max_val, _ = SIZE_CATEGORIES[category_index]
    if max_val == float('inf'):
        # 对于最后一个区间，使用一个较大的值
        return min_val + 100
    return (min_val + max_val) / 2

def map_value_to_category(value):
    """将数值映射到区间索引"""
    for idx, (min_val, max_val, _) in enumerate(SIZE_CATEGORIES):
        if min_val <= value <= max_val:
            return idx
    return len(SIZE_CATEGORIES) - 1  # 返回最后一个区间

def setup_chinese_font():
    """Setup Chinese font for matplotlib - 使用更强制性的方法"""
    global chinese_font_prop
    
    if LANGUAGE == "zh":
        # Windows系统常见中文字体及其可能的路径
        font_candidates = [
            ('Microsoft YaHei', ['C:/Windows/Fonts/msyh.ttc', 'C:/Windows/Fonts/msyhbd.ttc']),
            ('SimHei', ['C:/Windows/Fonts/simhei.ttf']),
            ('SimSun', ['C:/Windows/Fonts/simsun.ttc']),
            ('KaiTi', ['C:/Windows/Fonts/simkai.ttf']),
            ('FangSong', ['C:/Windows/Fonts/simfang.ttf']),
        ]
        
        # 首先尝试通过字体名称查找
        available_fonts = {f.name: f for f in fm.fontManager.ttflist}
        
        for font_name, font_paths in font_candidates:
            # 方法1: 通过字体名称查找
            if font_name in available_fonts:
                try:
                    font_file = available_fonts[font_name].fname
                    chinese_font_prop = FontProperties(fname=font_file)
                    plt.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
                    plt.rcParams['axes.unicode_minus'] = False
                    print(f"✓ 使用中文字体: {font_name} (通过字体名称)")
                    return True
                except Exception as e:
                    print(f"警告: 设置字体 {font_name} 失败: {e}")
            
            # 方法2: 通过文件路径查找
            for font_path in font_paths:
                if os.path.exists(font_path):
                    try:
                        chinese_font_prop = FontProperties(fname=font_path)
                        plt.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
                        plt.rcParams['axes.unicode_minus'] = False
                        print(f"✓ 使用中文字体: {font_name} (通过文件路径: {font_path})")
                        return True
                    except Exception as e:
                        print(f"警告: 加载字体文件 {font_path} 失败: {e}")
        
        # 如果都失败了，尝试查找任何包含CJK的字体
        print("尝试查找其他中文字体...")
        for font in fm.fontManager.ttflist:
            font_name = font.name
            if any(keyword in font_name.lower() for keyword in ['cjk', 'chinese', 'han', 'yahei', 'simhei', 'simsun']):
                try:
                    chinese_font_prop = FontProperties(fname=font.fname)
                    plt.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
                    plt.rcParams['axes.unicode_minus'] = False
                    print(f"✓ 使用中文字体: {font_name}")
                    return True
                except Exception as e:
                    continue
        
        # 最后的回退方案
        print("警告: 未找到中文字体，使用默认设置")
        plt.rcParams['axes.unicode_minus'] = False
        chinese_font_prop = None
        return False
    else:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
        chinese_font_prop = None
        return True

def load_data(json_file: str):
    """从JSON文件加载数据"""
    print(f"正在加载数据: {json_file}")
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 获取所有bug的详细信息
    individual_bugs = data.get('individual_bugs', [])
    
    print(f"加载了 {len(individual_bugs)} 个bug的数据")
    
    if len(individual_bugs) == 0:
        print("警告: 没有找到数据")
    
    return individual_bugs

def prepare_violin_data(bugs_data):
    """准备小提琴图数据"""
    # 收集每个修复模式的所有变更规模数据（原始值）
    pattern_raw_sizes = defaultdict(list)
    
    for bug in bugs_data:
        total_changes = bug.get('total_changes', 0)
        patterns = bug.get('patterns', [])
        
        # 如果bug没有任何修复模式，跳过
        if not patterns:
            continue
        
        # 为每个修复模式添加变更规模数据
        for pattern in patterns:
            pattern_raw_sizes[pattern].append(total_changes)
    
    return pattern_raw_sizes

def create_violin_plot(pattern_raw_sizes, output_file: str):
    """创建小提琴图"""
    # 在创建图形之前设置字体
    setup_chinese_font()
    
    # 设置样式
    sns.set_style("whitegrid")
    plt.rcParams['font.size'] = 10
    
    # 获取所有修复模式
    all_patterns = sorted(pattern_raw_sizes.keys())
    
    # 定义顺序（按照模式名称排序）
    pattern_order = [
        'error_handling', 'null_check', 'boundary_check', 'type_cast',
        'assert', 'condition_fix', 'loop_fix', 'memory_management', 'api_change'
    ]
    
    # 只保留存在的模式
    pattern_order = [p for p in pattern_order if p in all_patterns]
    
    # 创建图形 - 3x3布局
    fig, axes = plt.subplots(3, 3, figsize=(18, 14))
    axes = axes.flatten()
    
    # 为每个修复模式创建小提琴图
    for idx, pattern in enumerate(pattern_order):
        ax = axes[idx]
        
        # 获取该模式的数据
        sizes = pattern_raw_sizes[pattern]
        
        if len(sizes) == 0:
            ax.text(0.5, 0.5, 'No Data', ha='center', va='center', 
                   transform=ax.transAxes, fontsize=12, fontproperties=chinese_font_prop)
            pattern_name = PATTERN_NAMES[LANGUAGE].get(pattern, pattern)
            ax.set_title(pattern_name, fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
            continue
        
        # 创建小提琴图 - 使用单个数据列表
        parts = ax.violinplot([sizes], positions=[0], widths=0.6, 
                             showmeans=True, showmedians=True, showextrema=True)
        
        # 设置颜色
        colors = plt.cm.viridis(0.5)  # 使用单一颜色
        for pc in parts['bodies']:
            pc.set_facecolor(colors)
            pc.set_alpha(0.7)
        
        # 设置中位数和均值的颜色
        parts['cmedians'].set_color('red')
        parts['cmedians'].set_linewidth(2)
        parts['cmeans'].set_color('blue')
        parts['cmeans'].set_linewidth(2)
        
        # 设置x轴标签 - 使用fontproperties
        ax.set_xticks([0])
        pattern_name = PATTERN_NAMES[LANGUAGE].get(pattern, pattern)
        ax.set_xticklabels([pattern_name], rotation=0, fontsize=11, fontweight='bold', 
                          fontproperties=chinese_font_prop)
        
        # 设置标题（显示统计信息）- 使用fontproperties
        count = len(sizes)
        median_val = np.median(sizes)
        mean_val = np.mean(sizes)
        if LANGUAGE == "zh":
            title = f'n={count}\n中位数={median_val:.1f}, 均值={mean_val:.1f}'
        else:
            title = f'n={count}\nMedian={median_val:.1f}, Mean={mean_val:.1f}'
        ax.set_title(title, fontsize=10, pad=8, fontproperties=chinese_font_prop)
        
        # 设置y轴 - 使用区间标签
        # 设置y轴刻度位置和标签
        y_ticks = [get_category_center(i) for i in range(len(SIZE_CATEGORIES))]
        y_labels = [SIZE_CATEGORIES[i][2] for i in range(len(SIZE_CATEGORIES))]
        
        ax.set_yticks(y_ticks)
        ax.set_yticklabels(y_labels, fontsize=9, fontproperties=chinese_font_prop)
        
        # 设置y轴范围
        ax.set_ylim(0, get_category_center(len(SIZE_CATEGORIES) - 1) + 50)
        
        # 设置y轴标签（只在左侧的子图显示）
        if idx % 3 == 0:
            if LANGUAGE == "zh":
                ylabel = "代码变更行数区间"
            else:
                ylabel = "Code Changes (size categories)"
            ax.set_ylabel(ylabel, fontsize=11, fontweight='bold', fontproperties=chinese_font_prop)
        
        # 设置网格
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, axis='y')
        ax.set_axisbelow(True)
    
    # 隐藏未使用的子图
    for idx in range(len(pattern_order), len(axes)):
        axes[idx].axis('off')
    
    # 设置总标题 - 使用fontproperties
    if LANGUAGE == "zh":
        title = "修复模式与代码变更规模分布（小提琴图）"
    else:
        title = "Fix Pattern vs Code Change Size Distribution (Violin Plot)"
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.995, fontproperties=chinese_font_prop)
    
    # 调整布局
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    
    # 保存图形
    try:
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ 小提琴图已保存到: {output_file}")
    except Exception as e:
        print(f"错误: 保存图片失败: {e}")
        import traceback
        traceback.print_exc()
    
    plt.close(fig)

def main():
    """主函数"""
    # 文件路径
    input_file = Path('data/size_relationship_analysis.json')
    output_file = Path('plot/pattern_size_violin_plot.png')
    
    # 检查输入文件
    if not input_file.exists():
        print(f"错误: 找不到输入文件 {input_file}")
        return
    
    # 创建输出目录
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 加载数据
    bugs_data = load_data(str(input_file))
    
    if not bugs_data:
        print("错误: 没有找到数据")
        return
    
    # 准备数据
    print("\n正在准备数据...")
    pattern_raw_sizes = prepare_violin_data(bugs_data)
    
    print(f"\n数据统计:")
    for pattern in sorted(pattern_raw_sizes.keys()):
        count = len(pattern_raw_sizes[pattern])
        sizes = pattern_raw_sizes[pattern]
        if count > 0:
            median_val = np.median(sizes)
            mean_val = np.mean(sizes)
            pattern_name = PATTERN_NAMES[LANGUAGE].get(pattern, pattern)
            print(f"  {pattern_name}: {count} 个bug, 中位数={median_val:.1f}, 均值={mean_val:.1f}")
    
    # 创建小提琴图
    print("\n正在创建小提琴图...")
    create_violin_plot(pattern_raw_sizes, str(output_file))
    
    print("\n✓ 完成！")

if __name__ == '__main__':
    main()