#!/usr/bin/env python3
"""
根因分布及其与外显表现关系的可视化
生成多种图表来具象化根因分布规律和根因-症状关联
"""

import json
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties
import seaborn as sns
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
import warnings
import os
import re
import math
warnings.filterwarnings('ignore')

# Language configuration
LANGUAGE = "zh"  # "en" or "zh"

# 全局字体属性
chinese_font_prop = None

def setup_chinese_font():
    """Setup Chinese font for matplotlib"""
    global chinese_font_prop
    
    if LANGUAGE == "zh":
        font_candidates = [
            ('Microsoft YaHei', ['C:/Windows/Fonts/msyh.ttc', 'C:/Windows/Fonts/msyhbd.ttc']),
            ('SimHei', ['C:/Windows/Fonts/simhei.ttf']),
            ('SimSun', ['C:/Windows/Fonts/simsun.ttc']),
        ]
        
        available_fonts = {f.name: f for f in fm.fontManager.ttflist}
        
        for font_name, font_paths in font_candidates:
            if font_name in available_fonts:
                try:
                    font_file = available_fonts[font_name].fname
                    chinese_font_prop = FontProperties(fname=font_file)
                    plt.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
                    plt.rcParams['axes.unicode_minus'] = False
                    return True
                except Exception as e:
                    pass
            
            for font_path in font_paths:
                if os.path.exists(font_path):
                    try:
                        chinese_font_prop = FontProperties(fname=font_path)
                        plt.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
                        plt.rcParams['axes.unicode_minus'] = False
                        return True
                    except Exception as e:
                        pass
        
        plt.rcParams['axes.unicode_minus'] = False
        chinese_font_prop = None
        return False
    else:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
        chinese_font_prop = None
        return True

def safe_div(n: float, d: float) -> float:
    return n / d if d else 0.0

LAYER_ORDER = [
    "Operators/Backend",
    "Hardware Adaptation",
    "Scheduler/Runtime",
    "Compiler/Optimization",
    "Config/Entrypoint",
    "Build/Release",
    "Tests/Bench",
    "Docs",
    "Other",
]

def layer_from_path(file_path: str, function: str = "") -> str:
    """将文件路径映射到工程层次"""
    p = (file_path or "").lstrip("./")
    low = p.lower()
    fname = Path(p).name.lower()
    fn = (function or "").lower()

    # Docs first
    if low.startswith("docs/") or fname in {"readme.md", "readme.rst", "contributing.md"} or fname.endswith(".md"):
        return "Docs"

    # Tests / benchmarks
    if low.startswith("tests/") or low.startswith("test/") or "/tests/" in low or "/test/" in low:
        return "Tests/Bench"
    if fname.startswith("test_") or fname.endswith("_test.py") or fname.endswith("_test.cc") or fname.endswith("_test.cpp"):
        return "Tests/Bench"
    if "benchmark" in low or low.startswith("bench") or "/bench" in low:
        return "Tests/Bench"

    # Build / release / packaging
    if low.startswith(".github/") or "/.github/" in low:
        return "Build/Release"
    if fname in {"cmakelists.txt", "makefile", "dockerfile", "setup.py", "pyproject.toml"}:
        return "Build/Release"
    if fname.endswith(".nix") or fname in {"flake.nix"}:
        return "Build/Release"

    # Config / entrypoints / server
    if "entrypoints" in low or "api_server" in low or "/server" in low or "openai" in low:
        return "Config/Entrypoint"
    if "config" in low and low.endswith((".py", ".yaml", ".yml", ".json", ".toml")):
        return "Config/Entrypoint"
    if "arg" in low and low.endswith(".py"):
        return "Config/Entrypoint"

    # Hardware adaptation
    hardware_kw = ["cuda", "cudnn", "hip", "rocm", "vulkan", "metal", "tensorrt", "xpu", "hpu", "neuron", "opencl"]
    if any(k in low for k in hardware_kw) or any(k in fn for k in hardware_kw):
        return "Hardware Adaptation"

    # Compiler / optimization stack
    compiler_kw = ["triton", "cutlass", "tvm", "xla", "compiler", "jit", "kernel", "codegen", "fusion", "inductor"]
    if any(k in low for k in compiler_kw) or any(k in fn for k in compiler_kw):
        return "Compiler/Optimization"

    # Scheduler / runtime
    runtime_kw = ["scheduler", "engine", "runtime", "worker", "executor", "parallel", "shard", "pipeline", "ray"]
    if any(k in low for k in runtime_kw) or any(k in fn for k in runtime_kw):
        return "Scheduler/Runtime"

    # Operators / backend core compute code
    if low.startswith("ggml/") or low.startswith("src/") or "/csrc/" in low:
        return "Operators/Backend"
    if low.endswith((".cu", ".cuh", ".c", ".cc", ".cpp", ".h", ".hpp", ".m", ".mm")):
        return "Operators/Backend"

    # Python core modules
    if low.endswith(".py"):
        return "Scheduler/Runtime"

    return "Other"

def normalize_symptom(symptom: str) -> str:
    """标准化症状名称"""
    if not symptom:
        return "Other"
    
    if symptom.startswith("other:"):
        return "Other"
    
    main_symptoms = {
        "Incorrect/Inaccuracy Output",
        "Build/Compilation Error", 
        "Runtime Crash",
        "Performance/Memory Issue",
        "API/argument parsing Error",
        "Hardware/Backend Compatibility Issue",
        "Model Loading Error",
        "Distributed Parallelism/Sharding Bug",
        "Security Vulnerability",
    }
    
    if symptom == "Security vulnerability":
        return "Security Vulnerability"
    
    if symptom in main_symptoms:
        return symptom
    else:
        return "Other"

def load_and_process_data(json_file: str):
    """加载并处理数据"""
    print(f"正在加载数据: {json_file}")
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    layer_weight = Counter()
    symptom_total = Counter()
    layer_by_symptom = defaultdict(Counter)
    
    included_records = 0
    
    for url, bug in data.items():
        if url == 'metadata':
            continue
        
        # 过滤条件
        if not (bug.get("status") == "fixed" and bug.get("pr_status") == "Merged"):
            continue
        if bug.get("is_bug_related") is not True:
            continue
        
        symptom = bug.get("symptom")
        if not symptom or symptom == "Feature Request":
            continue
        
        symptom = normalize_symptom(symptom)
        root_causes = bug.get("root_causes") or []
        if not isinstance(root_causes, list) or len(root_causes) == 0:
            continue
        
        included_records += 1
        symptom_total[symptom] += 1
        
        # 每个bug的权重均分到其root_causes
        w_each = 1.0 / len(root_causes)
        for rc in root_causes:
            if not isinstance(rc, dict):
                continue
            fp = rc.get("file", "") or ""
            fn = rc.get("function", "") or ""
            layer = layer_from_path(fp, fn)
            layer_weight[layer] += w_each
            layer_by_symptom[symptom][layer] += w_each
    
    print(f"处理了 {included_records:,} 条有效记录")
    return layer_weight, symptom_total, layer_by_symptom

def create_layer_distribution_plot(layer_weight, output_file: str):
    """创建根因层次分布图"""
    setup_chinese_font()
    
    # 准备数据
    total_weight = sum(layer_weight.values())
    layers = []
    weights = []
    percentages = []
    
    for layer in LAYER_ORDER:
        if layer in layer_weight:
            w = layer_weight[layer]
            layers.append(layer)
            weights.append(w)
            percentages.append(w / total_weight * 100)
    
    # 创建子图：饼图和柱状图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    
    # 饼图
    colors = plt.cm.Set3(np.linspace(0, 1, len(layers)))
    wedges, texts, autotexts = ax1.pie(weights, labels=layers, autopct='%1.1f%%',
                                       startangle=90, colors=colors,
                                       textprops={'fontsize': 9, 'fontproperties': chinese_font_prop})
    
    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(9)
    
    ax1.set_title('根因层次分布（饼图）', fontsize=14, fontweight='bold', pad=20, fontproperties=chinese_font_prop)
    
    # 柱状图
    bars = ax2.barh(layers, weights, color=colors, edgecolor='black', alpha=0.8)
    ax2.set_xlabel('加权Bug数量', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    ax2.set_ylabel('根因层次', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    ax2.set_title('根因层次分布（柱状图）', fontsize=14, fontweight='bold', pad=20, fontproperties=chinese_font_prop)
    
    # 在柱子上添加数值
    for i, (bar, w, pct) in enumerate(zip(bars, weights, percentages)):
        ax2.text(bar.get_width() + 50, bar.get_y() + bar.get_height()/2,
                f'{w:.1f} ({pct:.1f}%)', 
                ha='left', va='center', fontsize=9, fontweight='bold', fontproperties=chinese_font_prop)
    
    ax2.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"根因层次分布图已保存: {output_file}")

def create_layer_symptom_heatmap(layer_weight, layer_by_symptom, output_file: str):
    """创建根因层次与症状的热力图（绝对数量）"""
    setup_chinese_font()
    
    # 定义症状顺序
    symptoms_list = [
        "Incorrect/Inaccuracy Output",
        "Build/Compilation Error",
        "Runtime Crash",
        "Performance/Memory Issue",
        "API/argument parsing Error",
        "Hardware/Backend Compatibility Issue",
        "Model Loading Error",
        "Distributed Parallelism/Sharding Bug",
        "Security Vulnerability",
        "Other"
    ]
    
    # 准备数据矩阵
    layers = [l for l in LAYER_ORDER if l in layer_weight]
    heatmap_data = np.zeros((len(layers), len(symptoms_list)))
    
    for i, layer in enumerate(layers):
        for j, symptom in enumerate(symptoms_list):
            heatmap_data[i, j] = layer_by_symptom[symptom].get(layer, 0.0)
    
    # 创建热力图
    plt.figure(figsize=(16, 10))
    ax = sns.heatmap(heatmap_data, 
                     annot=False,
                     fmt='.1f',
                     cmap='YlOrRd',
                     xticklabels=symptoms_list,
                     yticklabels=layers,
                     cbar_kws={'label': '加权Bug数量'},
                     linewidths=0.5,
                     linecolor='gray',
                     vmin=0,
                     vmax=heatmap_data.max(),
                     square=False,
                     cbar=True)
    
    # 手动添加文本标注
    for i in range(len(layers)):
        for j in range(len(symptoms_list)):
            value = heatmap_data[i, j]
            if value > 0:
                threshold = heatmap_data.max() * 0.4
                text_color = 'white' if value > threshold else 'black'
                ax.text(j + 0.5, i + 0.5, f'{value:.1f}',
                       ha='center', va='center',
                       fontsize=9, fontweight='bold', color=text_color, fontproperties=chinese_font_prop)
    
    plt.title('根因层次与症状分布热力图', fontsize=16, pad=20, fontweight='bold', fontproperties=chinese_font_prop)
    plt.xlabel('Bug症状', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    plt.ylabel('根因层次', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    plt.xticks(rotation=45, ha='right', fontproperties=chinese_font_prop)
    plt.yticks(rotation=0, fontproperties=chinese_font_prop)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"根因-症状热力图已保存: {output_file}")

def create_layer_symptom_heatmap_percentage(layer_weight, layer_by_symptom, output_file: str):
    """创建根因层次与症状的热力图（百分比形式，按行计算）"""
    setup_chinese_font()
    
    # 定义症状顺序
    symptoms_list = [
        "Incorrect/Inaccuracy Output",
        "Build/Compilation Error",
        "Runtime Crash",
        "Performance/Memory Issue",
        "API/argument parsing Error",
        "Hardware/Backend Compatibility Issue",
        "Model Loading Error",
        "Distributed Parallelism/Sharding Bug",
        "Security Vulnerability",
        "Other"
    ]
    
    # 准备数据矩阵
    layers = [l for l in LAYER_ORDER if l in layer_weight]
    heatmap_data = np.zeros((len(layers), len(symptoms_list)))
    
    for i, layer in enumerate(layers):
        for j, symptom in enumerate(symptoms_list):
            heatmap_data[i, j] = layer_by_symptom[symptom].get(layer, 0.0)
    
    # 计算行百分比（每个层次内各症状的占比）
    row_sums = heatmap_data.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # 避免除零
    percentage_data = (heatmap_data / row_sums * 100)
    
    # 创建热力图
    plt.figure(figsize=(16, 10))
    ax = sns.heatmap(percentage_data, 
                     annot=False,
                     fmt='.1f',
                     cmap='YlOrRd',
                     xticklabels=symptoms_list,
                     yticklabels=layers,
                     cbar_kws={'label': '百分比 (%)'},
                     linewidths=0.5,
                     linecolor='gray',
                     vmin=0,
                     vmax=100,
                     square=False,
                     cbar=True)
    
    # 手动添加文本标注（显示百分比）
    for i in range(len(layers)):
        for j in range(len(symptoms_list)):
            percentage = percentage_data[i, j]
            if percentage > 0:  # 只显示非零值
                threshold = 40  # 百分比阈值，用于判断文字颜色
                text_color = 'white' if percentage > threshold else 'black'
                ax.text(j + 0.5, i + 0.5, f'{percentage:.1f}%',
                       ha='center', va='center',
                       fontsize=9, fontweight='bold', color=text_color, fontproperties=chinese_font_prop)
    
    plt.title('根因层次与症状分布热力图（百分比）\n每行总和为100%，表示该层次内各症状的占比', 
              fontsize=16, pad=20, fontweight='bold', fontproperties=chinese_font_prop)
    plt.xlabel('Bug症状', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    plt.ylabel('根因层次', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    plt.xticks(rotation=45, ha='right', fontproperties=chinese_font_prop)
    plt.yticks(rotation=0, fontproperties=chinese_font_prop)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"根因-症状热力图（百分比）已保存: {output_file}")

def calculate_lift_data(layer_weight, layer_by_symptom):
    """计算lift数据矩阵（公共函数）"""
    symptoms_list = [
        "Incorrect/Inaccuracy Output",
        "Build/Compilation Error",
        "Runtime Crash",
        "Performance/Memory Issue",
        "API/argument parsing Error",
        "Hardware/Backend Compatibility Issue",
        "Model Loading Error",
        "Distributed Parallelism/Sharding Bug",
        "Security Vulnerability",
        "Other"
    ]
    
    # 计算基础概率
    total_weight = sum(layer_weight.values())
    layer_base = {layer: safe_div(layer_weight[layer], total_weight) for layer in LAYER_ORDER if layer in layer_weight}
    
    # 准备数据矩阵
    layers = [l for l in LAYER_ORDER if l in layer_weight]
    lift_data = np.zeros((len(layers), len(symptoms_list)))
    
    for i, layer in enumerate(layers):
        for j, symptom in enumerate(symptoms_list):
            s_total_w = sum(layer_by_symptom[symptom].values()) or 0.0
            if s_total_w > 0:
                p_ls = safe_div(layer_by_symptom[symptom].get(layer, 0.0), s_total_w)
                p_l = layer_base.get(layer, 0.0)
                lift = safe_div(p_ls, p_l) if p_l > 0 else 0.0
                lift_data[i, j] = lift
    
    return lift_data, layers, symptoms_list

def create_lift_heatmap(layer_weight, layer_by_symptom, output_file: str):
    """创建lift值热力图（只显示lift>=1的版本）"""
    setup_chinese_font()
    
    lift_data, layers, symptoms_list = calculate_lift_data(layer_weight, layer_by_symptom)
    
    # 创建热力图
    plt.figure(figsize=(16, 10))
    
    # 使用mask隐藏lift < 1的值（表示负相关）
    mask = lift_data < 1.0
    
    ax = sns.heatmap(lift_data, 
                     annot=False,
                     fmt='.2f',
                     cmap='YlOrRd',  # 黄-橙-红，表示lift值从低到高
                     xticklabels=symptoms_list,
                     yticklabels=layers,
                     cbar_kws={'label': 'Lift值 (P(层次|症状)/P(层次))'},
                     linewidths=0.5,
                     linecolor='gray',
                     vmin=0,
                     vmax=lift_data.max(),
                     square=False,
                     cbar=True,
                     mask=mask)
    
    # 手动添加文本标注（只显示lift >= 1的值）
    for i in range(len(layers)):
        for j in range(len(symptoms_list)):
            lift = lift_data[i, j]
            if lift >= 1.0:  # 只显示正相关的lift值
                text_color = 'white' if lift > lift_data.max() * 0.6 else 'black'
                ax.text(j + 0.5, i + 0.5, f'{lift:.2f}',
                       ha='center', va='center',
                       fontsize=9, fontweight='bold', color=text_color, fontproperties=chinese_font_prop)
    
    plt.title('根因层次与症状关联强度热力图（Lift值，仅显示正相关）\nLift > 1表示该症状更偏向该层次', 
              fontsize=16, pad=20, fontweight='bold', fontproperties=chinese_font_prop)
    plt.xlabel('Bug症状', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    plt.ylabel('根因层次', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    plt.xticks(rotation=45, ha='right', fontproperties=chinese_font_prop)
    plt.yticks(rotation=0, fontproperties=chinese_font_prop)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Lift值热力图（仅正相关）已保存: {output_file}")

def create_lift_heatmap_all(layer_weight, layer_by_symptom, output_file: str):
    """创建lift值热力图（显示所有lift值的版本）"""
    setup_chinese_font()
    
    lift_data, layers, symptoms_list = calculate_lift_data(layer_weight, layer_by_symptom)
    
    # 创建热力图
    plt.figure(figsize=(16, 10))
    
    # 计算合适的vmin和vmax，确保1.0在中心
    max_lift = lift_data.max()
    min_lift = lift_data[lift_data > 0].min() if np.any(lift_data > 0) else 0.1
    # 确保对称范围，以1.0为中心
    vmin = min(0.5, min_lift)  # 至少显示到0.5
    vmax = max(2.0, max_lift)  # 至少显示到2.0
    
    # 使用diverging colormap
    ax = sns.heatmap(lift_data, 
                     annot=False,
                     fmt='.2f',
                     cmap='RdBu_r',  # 红-白-蓝，红色表示lift高（正相关），蓝色表示lift低（负相关）
                     xticklabels=symptoms_list,
                     yticklabels=layers,
                     cbar_kws={'label': 'Lift值 (P(层次|症状)/P(层次))'},
                     linewidths=0.5,
                     linecolor='gray',
                     vmin=vmin,
                     vmax=vmax,
                     center=1.0,  # 以1.0为中心
                     square=False,
                     cbar=True)
    
    # 手动添加文本标注（显示所有非零值）
    for i in range(len(layers)):
        for j in range(len(symptoms_list)):
            lift = lift_data[i, j]
            if lift > 0:  # 显示所有非零值
                # 根据lift值判断文字颜色
                if lift >= 1.0:
                    # 正相关：深色背景用白色字，浅色背景用黑色字
                    text_color = 'white' if lift > 1.5 else 'black'
                else:
                    # 负相关：浅色背景用黑色字
                    text_color = 'black'
                
                ax.text(j + 0.5, i + 0.5, f'{lift:.2f}',
                       ha='center', va='center',
                       fontsize=9, fontweight='bold', color=text_color, fontproperties=chinese_font_prop)
    
    plt.title('根因层次与症状关联强度热力图（Lift值，显示全部）\n红色=Lift>1（正相关，症状偏向该层次）| 蓝色=Lift<1（负相关，症状不太可能来自该层次）', 
              fontsize=16, pad=20, fontweight='bold', fontproperties=chinese_font_prop)
    plt.xlabel('Bug症状', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    plt.ylabel('根因层次', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    plt.xticks(rotation=45, ha='right', fontproperties=chinese_font_prop)
    plt.yticks(rotation=0, fontproperties=chinese_font_prop)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Lift值热力图（显示全部）已保存: {output_file}")

def create_lift_heatmap_range_1_2(layer_weight, layer_by_symptom, output_file: str):
    """创建lift值热力图（颜色范围限制在1-2）"""
    setup_chinese_font()
    
    lift_data, layers, symptoms_list = calculate_lift_data(layer_weight, layer_by_symptom)
    
    # 创建热力图
    plt.figure(figsize=(16, 10))
    
    # 固定颜色范围在1-2
    vmin = 1.0
    vmax = 2.0
    
    # 使用sequential colormap（从1到2的渐变色）
    ax = sns.heatmap(lift_data, 
                     annot=False,
                     fmt='.2f',
                     cmap='YlOrRd',  # 黄-橙-红，表示lift值从1到2的渐变
                     xticklabels=symptoms_list,
                     yticklabels=layers,
                     cbar_kws={'label': 'Lift值 (P(层次|症状)/P(层次))'},
                     linewidths=0.5,
                     linecolor='gray',
                     vmin=vmin,
                     vmax=vmax,
                     square=False,
                     cbar=True)
    
    # 手动添加文本标注
    for i in range(len(layers)):
        for j in range(len(symptoms_list)):
            lift = lift_data[i, j]
            if lift >= 1.0:  # 只显示正相关的值
                if lift <= 2.0:
                    # 1-2范围内的值：根据lift值判断文字颜色
                    text_color = 'white' if lift > 1.6 else 'black'
                    ax.text(j + 0.5, i + 0.5, f'{lift:.2f}',
                           ha='center', va='center',
                           fontsize=9, fontweight='bold', color=text_color, fontproperties=chinese_font_prop)
                else:
                    # >2的值：显示数值，添加星号标记表示超出范围
                    text_color = 'white'  # 最深红色背景用白色字
                    ax.text(j + 0.5, i + 0.5, f'{lift:.2f}*',
                           ha='center', va='center',
                           fontsize=9, fontweight='bold', color=text_color, fontproperties=chinese_font_prop)
    
    plt.title('根因层次与症状关联强度热力图（Lift值，颜色范围1-2）\n颜色越深表示Lift值越高（范围1.0-2.0，>2.0的值标记*）', 
              fontsize=16, pad=20, fontweight='bold', fontproperties=chinese_font_prop)
    plt.xlabel('Bug症状', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    plt.ylabel('根因层次', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    plt.xticks(rotation=45, ha='right', fontproperties=chinese_font_prop)
    plt.yticks(rotation=0, fontproperties=chinese_font_prop)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Lift值热力图（颜色范围1-2）已保存: {output_file}")

def create_top_associations_plot(layer_weight, layer_by_symptom, output_file: str):
    """创建最强关联的条形图（Top N）"""
    setup_chinese_font()
    
    # 计算所有lift值
    total_weight = sum(layer_weight.values())
    layer_base = {layer: safe_div(layer_weight[layer], total_weight) for layer in LAYER_ORDER if layer in layer_weight}
    
    associations = []
    
    symptoms_list = [
        "Incorrect/Inaccuracy Output",
        "Build/Compilation Error",
        "Runtime Crash",
        "Performance/Memory Issue",
        "API/argument parsing Error",
        "Hardware/Backend Compatibility Issue",
        "Model Loading Error",
        "Distributed Parallelism/Sharding Bug",
        "Security Vulnerability",
        "Other"
    ]
    
    for symptom in symptoms_list:
        s_total_w = sum(layer_by_symptom[symptom].values()) or 0.0
        if s_total_w <= 0:
            continue
        for layer in LAYER_ORDER:
            if layer not in layer_weight:
                continue
            p_ls = safe_div(layer_by_symptom[symptom].get(layer, 0.0), s_total_w)
            p_l = layer_base.get(layer, 0.0)
            lift = safe_div(p_ls, p_l) if p_l > 0 else 0.0
            if lift >= 1.25:  # 只保留显著关联
                associations.append({
                    'symptom': symptom,
                    'layer': layer,
                    'lift': lift
                })
    
    # 按lift值排序，取Top 15
    associations.sort(key=lambda x: x['lift'], reverse=True)
    top_associations = associations[:15]
    
    # 创建条形图
    fig, ax = plt.subplots(figsize=(14, 10))
    
    labels = [f"{a['symptom']}\n× {a['layer']}" for a in top_associations]
    lifts = [a['lift'] for a in top_associations]
    
    bars = ax.barh(range(len(labels)), lifts, color=plt.cm.viridis(np.linspace(0, 1, len(labels))))
    
    # 添加数值标签
    for i, (bar, lift) in enumerate(zip(bars, lifts)):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                f'{lift:.2f}', ha='left', va='center', 
                fontsize=10, fontweight='bold', fontproperties=chinese_font_prop)
    
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9, fontproperties=chinese_font_prop)
    ax.set_xlabel('Lift值', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    ax.set_title('根因层次与症状最强关联（Top 15）\nLift值越高，表示该症状更偏向该层次', 
                 fontsize=14, pad=20, fontweight='bold', fontproperties=chinese_font_prop)
    ax.axvline(x=1.0, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Lift=1（无关联）')
    legend = ax.legend(prop=chinese_font_prop)
    if legend:
        for text in legend.get_texts():
            text.set_fontproperties(chinese_font_prop)
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"最强关联图已保存: {output_file}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="Generate root-cause symptom visualizations")
    parser.add_argument(
        "--input-file",
        default='data/final_bug_results_with_root_cause_completed_symptom.json',
        help='Path to symptom-labeled bug dataset JSON'
    )
    parser.add_argument(
        "--output-dir",
        default='plot',
        help='Output directory for generated plots'
    )
    parser.add_argument(
        "--output-prefix",
        default='',
        help='Optional prefix added before each output filename (for dataset variants)'
    )
    args = parser.parse_args()

    setup_chinese_font()
    
    # 文件路径
    input_file = Path(args.input_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    prefix = args.output_prefix
    
    if not input_file.exists():
        print(f"错误: 找不到输入文件 {input_file}")
        return
    
    # 加载和处理数据
    layer_weight, symptom_total, layer_by_symptom = load_and_process_data(str(input_file))
    
    # 创建各种可视化图表
    print("\n正在生成可视化图表...")
    
    # 1. 根因层次分布图
    create_layer_distribution_plot(layer_weight, str(output_dir / f'{prefix}root_cause_layer_distribution.png'))
    
    # 2. 根因层次与症状热力图（绝对数量）
    create_layer_symptom_heatmap(layer_weight, layer_by_symptom, 
                                str(output_dir / f'{prefix}root_cause_symptom_heatmap.png'))
    
    # 2b. 根因层次与症状热力图（百分比形式）
    create_layer_symptom_heatmap_percentage(layer_weight, layer_by_symptom, 
                                           str(output_dir / f'{prefix}root_cause_symptom_heatmap_percentage.png'))
    
    # 3. Lift值热力图（关联强度）- 只显示lift>=1的版本
    create_lift_heatmap(layer_weight, layer_by_symptom, 
                       str(output_dir / f'{prefix}root_cause_symptom_lift_heatmap.png'))
    
    # 3b. Lift值热力图（显示所有lift值）
    create_lift_heatmap_all(layer_weight, layer_by_symptom, 
                           str(output_dir / f'{prefix}root_cause_symptom_lift_heatmap_all.png'))
    
    # 3c. Lift值热力图（颜色范围限制在1-2）
    create_lift_heatmap_range_1_2(layer_weight, layer_by_symptom, 
                                  str(output_dir / f'{prefix}root_cause_symptom_lift_heatmap_range_1_2.png'))
    
    # 4. 最强关联条形图
    create_top_associations_plot(layer_weight, layer_by_symptom,
                                str(output_dir / f'{prefix}root_cause_symptom_top_associations.png'))
    
    print("\n所有可视化图表生成完成！")

if __name__ == '__main__':
    main()
