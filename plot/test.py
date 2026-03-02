#!/usr/bin/env python3
"""
制作代码变更规模分布的小提琴图（1-100行范围）
y轴显示1-100行的范围，每5行一个小格
"""

import json
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties
import seaborn as sns
import numpy as np
from pathlib import Path
import warnings
import os
import re
warnings.filterwarnings('ignore')

# Language configuration
LANGUAGE = "zh"  # "en" or "zh"

# 全局字体属性
chinese_font_prop = None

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

def get_line_counts(diff_content):
    """从diff内容计算总变更行数"""
    if not diff_content or diff_content == "no_diff_available":
        return None
    
    # 统计行数 (排除 --- 和 +++ 行)
    added = len(re.findall(r'^\+(?!\+{3})(.*)', diff_content, re.MULTILINE))
    removed = len(re.findall(r'^\-(?!\-{3})(.*)', diff_content, re.MULTILINE))
    return added + removed

def load_data_from_filtered_bugs(json_file: str):
    """从filtered_bugs_with_diffs.json加载数据"""
    print(f"正在加载数据: {json_file}")
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    bugs = data.get('bugs', {})
    all_sizes = []
    
    print(f"正在处理 {len(bugs)} 个bug...")
    for url, bug_info in bugs.items():
        diff = bug_info.get('diff')
        total_lines = get_line_counts(diff)
        
        if total_lines is not None and total_lines > 0:
            all_sizes.append(total_lines)
    
    print(f"提取了 {len(all_sizes)} 个有变更的bug数据")
    return all_sizes

def create_violin_plot(all_sizes, output_file: str):
    """创建小提琴图 - 1-100行范围"""
    # 在创建图形之前设置字体
    setup_chinese_font()
    
    # 设置样式
    sns.set_style("whitegrid")
    plt.rcParams['font.size'] = 14
    
    # 过滤数据：只保留1-100行的数据
    filtered_sizes = [s for s in all_sizes if 1 <= s <= 100]
    
    print(f"\n数据过滤统计:")
    print(f"  原始数据: {len(all_sizes):,} 个bug")
    print(f"  1-100行数据: {len(filtered_sizes):,} 个bug ({len(filtered_sizes)/len(all_sizes)*100:.1f}%)")
    
    # 创建更大的图形
    fig, ax = plt.subplots(figsize=(12, 14))
    
    if len(filtered_sizes) == 0:
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center', 
               transform=ax.transAxes, fontsize=18, fontproperties=chinese_font_prop)
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        return
    
    # 创建小提琴图
    parts = ax.violinplot([filtered_sizes], positions=[0], widths=0.7, 
                         showmeans=True, showmedians=True, showextrema=True)
    
    # 设置颜色
    colors = plt.cm.viridis(0.5)
    for pc in parts['bodies']:
        pc.set_facecolor(colors)
        pc.set_alpha(0.7)
    
    # 设置中位数和均值的颜色
    parts['cmedians'].set_color('red')
    parts['cmedians'].set_linewidth(3)
    parts['cmeans'].set_color('blue')
    parts['cmeans'].set_linewidth(3)
    
    # 设置x轴
    ax.set_xticks([0])
    if LANGUAGE == "zh":
        ax.set_xticklabels(["代码变更规模 (1-100行)"], fontsize=16, fontweight='bold', 
                          fontproperties=chinese_font_prop)
    else:
        ax.set_xticklabels(["Code Change Size (1-100 lines)"], fontsize=16, fontweight='bold')
    
    # 设置y轴 - 显示1-100行的范围，每5行一个小格
    ax.set_ylim(0, 100)
    
    # 设置y轴刻度 - 每5行一个刻度
    y_ticks = list(range(0, 101, 5))
    ax.set_yticks(y_ticks)
    
    # 设置y轴标签格式 - 每10行显示一个标签，其他显示小刻度
    y_tick_labels = []
    for tick in y_ticks:
        if tick % 10 == 0:  # 每10行显示标签
            y_tick_labels.append(str(tick))
        else:
            y_tick_labels.append('')  # 其他位置不显示标签，只显示刻度线
    
    ax.set_yticklabels(y_tick_labels, fontsize=11, fontproperties=chinese_font_prop)
    
    # 设置次要刻度 - 每5行一个小刻度
    from matplotlib.ticker import MultipleLocator
    ax.yaxis.set_minor_locator(MultipleLocator(5))
    
    # 设置y轴标签
    if LANGUAGE == "zh":
        ylabel = "代码变更行数"
    else:
        ylabel = "Code Changes (lines)"
    ax.set_ylabel(ylabel, fontsize=15, fontweight='bold', fontproperties=chinese_font_prop)
    
    # 设置标题（显示统计信息）
    count = len(filtered_sizes)
    median_val = np.median(filtered_sizes)
    mean_val = np.mean(filtered_sizes)
    p25_val = np.percentile(filtered_sizes, 25)
    p75_val = np.percentile(filtered_sizes, 75)
    
    if LANGUAGE == "zh":
        title = f'代码变更规模分布 (1-100行)\nn={count:,} | 中位数={median_val:.1f} | 均值={mean_val:.1f}\nP25={p25_val:.1f} | P75={p75_val:.1f}'
    else:
        title = f'Code Change Size Distribution (1-100 lines)\nn={count:,} | Median={median_val:.1f} | Mean={mean_val:.1f}\nP25={p25_val:.1f} | P75={p75_val:.1f}'
    
    ax.set_title(title, fontsize=14, pad=20, fontweight='bold', fontproperties=chinese_font_prop)
    
    # 设置网格 - 主网格和次网格
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, axis='y', which='major')
    ax.grid(True, alpha=0.15, linestyle=':', linewidth=0.3, axis='y', which='minor')
    ax.set_axisbelow(True)
    
    # 调整布局
    plt.tight_layout()
    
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
    input_file = Path('data/filtered_bugs_with_diffs.json')
    output_file = Path('plot/change_size_violin_plot_1_100.png')
    
    # 检查输入文件
    if not input_file.exists():
        print(f"错误: 找不到输入文件 {input_file}")
        return
    
    # 创建输出目录
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 加载数据
    print("\n正在从filtered_bugs_with_diffs.json加载数据...")
    all_sizes = load_data_from_filtered_bugs(str(input_file))
    
    if not all_sizes:
        print("错误: 没有找到数据")
        return
    
    print(f"\n数据统计:")
    if len(all_sizes) > 0:
        print(f"  总bug数: {len(all_sizes):,}")
        print(f"  中位数: {np.median(all_sizes):.1f}")
        print(f"  均值: {np.mean(all_sizes):.1f}")
        print(f"  最小值: {np.min(all_sizes):.1f}")
        print(f"  最大值: {np.max(all_sizes):.1f}")
    
    # 创建小提琴图
    print("\n正在创建小提琴图（1-100行范围）...")
    create_violin_plot(all_sizes, str(output_file))
    
    print("\n✓ 完成！")

if __name__ == '__main__':
    main()