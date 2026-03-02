#!/usr/bin/env python3
"""
项目间根因与bug表现对比可视化

生成多种图表来比较不同推理引擎项目在根因分布和症状关联方面的共性与差异：
1. 各项目根因层次分布对比（堆叠柱状图）
2. 各项目根因层次分布对比（分组柱状图）
3. 各项目症状分布对比
4. 各项目lift值模式对比（相关性矩阵）
5. 项目间相似性分析（层次聚类热力图）
"""

import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties
import seaborn as sns
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from typing import Dict, List, Any, Tuple
import warnings
import re
warnings.filterwarnings('ignore')

# 尝试导入scipy，如果没有则使用numpy替代
try:
    from scipy.stats import pearsonr
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("警告: scipy未安装，将使用numpy计算相关性")

# 全局字体属性
chinese_font_prop = None

def setup_chinese_font():
    """Setup Chinese font for matplotlib"""
    global chinese_font_prop
    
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

import os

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

def safe_div(n: float, d: float) -> float:
    return n / d if d else 0.0

def extract_project_name(url: str) -> str:
    """从GitHub URL提取项目名"""
    match = re.search(r'github\.com/([^/]+/[^/]+)', url)
    if match:
        org_repo = match.group(1)
        if org_repo == "vllm-project/vllm":
            return "vllm"
        elif org_repo == "ggml-org/llama.cpp":
            return "llama.cpp"
        elif org_repo == "deepspeedai/DeepSpeed":
            return "DeepSpeed"
        elif org_repo == "NVIDIA/TensorRT-LLM":
            return "TensorRT-LLM"
        elif org_repo == "huggingface/text-generation-inference":
            return "TGI"
        elif org_repo == "mlc-ai/mlc-llm":
            return "mlc-llm"
        else:
            return org_repo.split('/')[-1]
    return "unknown"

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
    
    symptom_lower = symptom.lower()
    
    # 标准化映射
    if "incorrect" in symptom_lower or "inaccuracy" in symptom_lower or "wrong" in symptom_lower:
        return "Incorrect/Inaccuracy Output"
    elif "build" in symptom_lower or "compil" in symptom_lower:
        return "Build/Compilation Error"
    elif "crash" in symptom_lower or "error" in symptom_lower or "exception" in symptom_lower:
        return "Runtime Crash"
    elif "performance" in symptom_lower or "memory" in symptom_lower or "slow" in symptom_lower:
        return "Performance/Memory Issue"
    elif "api" in symptom_lower or "argument" in symptom_lower or "parsing" in symptom_lower:
        return "API/argument parsing Error"
    elif "hardware" in symptom_lower or "backend" in symptom_lower or "compatibility" in symptom_lower:
        return "Hardware/Backend Compatibility Issue"
    elif "model" in symptom_lower and "load" in symptom_lower:
        return "Model Loading Error"
    elif "distributed" in symptom_lower or "parallel" in symptom_lower or "sharding" in symptom_lower:
        return "Distributed Parallelism/Sharding Bug"
    elif "security" in symptom_lower or "vulnerability" in symptom_lower:
        return "Security Vulnerability"
    elif symptom_lower.startswith("other"):
        return "Other"
    else:
        return "Other"

def load_and_process_data(input_file: str) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Counter], Dict[str, Dict[str, Counter]]]:
    """加载数据并按项目处理"""
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 按项目分组
    project_layer_weight = defaultdict(Counter)  # project -> layer -> weight
    project_symptom_total = defaultdict(Counter)  # project -> symptom -> count
    project_layer_by_symptom = defaultdict(lambda: defaultdict(Counter))  # project -> symptom -> layer -> weight
    
    included_records = 0
    
    for url, bug in data.items():
        if bug.get('status') != 'fixed' or bug.get('pr_status') != 'Merged':
            continue
        if not bug.get('is_bug_related'):
            continue
        
        symptom = bug.get('symptom')
        if not symptom or symptom == 'Feature Request':
            continue
        
        root_causes = bug.get('root_causes') or []
        if not isinstance(root_causes, list) or len(root_causes) == 0:
            continue
        
        project = extract_project_name(url)
        symptom = normalize_symptom(symptom)
        
        included_records += 1
        project_symptom_total[project][symptom] += 1
        
        # 每个bug的权重均分到其root_causes
        w_each = 1.0 / len(root_causes)
        for rc in root_causes:
            if not isinstance(rc, dict):
                continue
            fp = rc.get("file", "") or ""
            fn = rc.get("function", "") or ""
            layer = layer_from_path(fp, fn)
            project_layer_weight[project][layer] += w_each
            project_layer_by_symptom[project][symptom][layer] += w_each
    
    print(f"处理了 {included_records:,} 条有效记录")
    print(f"涉及 {len(project_layer_weight)} 个项目")
    
    # 转换为百分比格式
    project_layer_percentages = {}
    for project, layer_weight in project_layer_weight.items():
        total = sum(layer_weight.values())
        if total > 0:
            project_layer_percentages[project] = {
                layer: safe_div(layer_weight[layer], total) * 100 
                for layer in LAYER_ORDER
            }
    
    return project_layer_percentages, project_symptom_total, project_layer_by_symptom

def create_layer_distribution_comparison_stacked(project_layer_percentages: Dict[str, Dict[str, float]], output_file: str):
    """创建各项目根因层次分布对比（堆叠柱状图）"""
    setup_chinese_font()
    
    # 选择主要项目（bug数量较多的）
    projects = sorted(project_layer_percentages.keys(), 
                     key=lambda p: sum(project_layer_percentages[p].values()), 
                     reverse=True)[:10]  # 最多显示10个项目
    
    if not projects:
        print("没有足够的数据生成图表")
        return
    
    # 准备数据
    layers = [l for l in LAYER_ORDER if any(project_layer_percentages[p].get(l, 0) > 0 for p in projects)]
    
    # 创建堆叠柱状图
    fig, ax = plt.subplots(figsize=(16, 8))
    
    x = np.arange(len(projects))
    width = 0.8
    
    # 颜色映射
    colors = plt.cm.Set3(np.linspace(0, 1, len(layers)))
    layer_colors = {layer: colors[i] for i, layer in enumerate(layers)}
    
    bottom = np.zeros(len(projects))
    
    for layer in layers:
        values = [project_layer_percentages[p].get(layer, 0) for p in projects]
        ax.bar(x, values, width, label=layer, bottom=bottom, color=layer_colors[layer])
        bottom += values
    
    ax.set_xlabel('项目', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    ax.set_ylabel('根因层次占比 (%)', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    ax.set_title('各项目根因层次分布对比（堆叠柱状图）\n每列总和为100%，展示各项目内根因层次的相对分布', 
                 fontsize=14, pad=20, fontweight='bold', fontproperties=chinese_font_prop)
    ax.set_xticks(x)
    ax.set_xticklabels(projects, rotation=45, ha='right', fontproperties=chinese_font_prop)
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)
    
    # 图例
    legend = ax.legend(loc='upper left', bbox_to_anchor=(1, 1), prop=chinese_font_prop)
    for text in legend.get_texts():
        text.set_fontproperties(chinese_font_prop)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"项目根因分布对比（堆叠）已保存: {output_file}")

def create_layer_distribution_comparison_grouped(project_layer_percentages: Dict[str, Dict[str, float]], output_file: str):
    """创建各项目根因层次分布对比（分组柱状图）"""
    setup_chinese_font()
    
    # 选择主要项目和主要层次
    projects = sorted(project_layer_percentages.keys(), 
                     key=lambda p: sum(project_layer_percentages[p].values()), 
                     reverse=True)[:6]  # 最多显示6个项目
    
    # 选择占比最高的几个层次
    all_layer_totals = Counter()
    for project_data in project_layer_percentages.values():
        for layer, pct in project_data.items():
            all_layer_totals[layer] += pct
    
    top_layers = [layer for layer, _ in all_layer_totals.most_common(6)]
    
    if not projects or not top_layers:
        print("没有足够的数据生成图表")
        return
    
    # 准备数据
    x = np.arange(len(projects))
    width = 0.12
    fig, ax = plt.subplots(figsize=(18, 8))
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(top_layers)))
    
    for i, layer in enumerate(top_layers):
        values = [project_layer_percentages[p].get(layer, 0) for p in projects]
        offset = (i - len(top_layers)/2) * width + width/2
        ax.bar(x + offset, values, width, label=layer, color=colors[i])
    
    ax.set_xlabel('项目', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    ax.set_ylabel('根因层次占比 (%)', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    ax.set_title('各项目根因层次分布对比（分组柱状图）\n便于横向比较不同项目在同一层次上的占比', 
                 fontsize=14, pad=20, fontweight='bold', fontproperties=chinese_font_prop)
    ax.set_xticks(x)
    ax.set_xticklabels(projects, rotation=45, ha='right', fontproperties=chinese_font_prop)
    ax.legend(prop=chinese_font_prop)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"项目根因分布对比（分组）已保存: {output_file}")

def create_symptom_distribution_comparison(project_symptom_total: Dict[str, Counter], output_file: str):
    """创建各项目症状分布对比"""
    setup_chinese_font()
    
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
    
    # 选择主要项目
    projects = sorted(project_symptom_total.keys(), 
                     key=lambda p: sum(project_symptom_total[p].values()), 
                     reverse=True)[:8]
    
    if not projects:
        print("没有足够的数据生成图表")
        return
    
    # 准备数据（转换为百分比）
    project_symptom_percentages = {}
    for project in projects:
        total = sum(project_symptom_total[project].values())
        if total > 0:
            project_symptom_percentages[project] = {
                symptom: safe_div(project_symptom_total[project][symptom], total) * 100
                for symptom in symptoms_list
            }
    
    # 创建热力图
    heatmap_data = np.zeros((len(projects), len(symptoms_list)))
    for i, project in enumerate(projects):
        for j, symptom in enumerate(symptoms_list):
            heatmap_data[i, j] = project_symptom_percentages[project].get(symptom, 0)
    
    plt.figure(figsize=(16, 8))
    ax = sns.heatmap(heatmap_data,
                     annot=True,
                     fmt='.1f',
                     cmap='YlOrRd',
                     xticklabels=symptoms_list,
                     yticklabels=projects,
                     cbar_kws={'label': '百分比 (%)'},
                     linewidths=0.5,
                     linecolor='gray',
                     vmin=0,
                     vmax=100,
                     square=False,
                     cbar=True,
                     annot_kws={'fontsize': 8, 'fontproperties': chinese_font_prop})
    
    plt.title('各项目症状分布对比（百分比）\n每行总和为100%，展示各项目内症状类型的相对分布', 
              fontsize=14, pad=20, fontweight='bold', fontproperties=chinese_font_prop)
    plt.xlabel('Bug症状', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    plt.ylabel('项目', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    plt.xticks(rotation=45, ha='right', fontproperties=chinese_font_prop)
    plt.yticks(rotation=0, fontproperties=chinese_font_prop)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"项目症状分布对比已保存: {output_file}")

def create_project_similarity_heatmap(project_layer_percentages: Dict[str, Dict[str, float]], output_file: str):
    """创建项目间相似性热力图（基于根因分布的相关性）"""
    setup_chinese_font()
    
    projects = sorted(project_layer_percentages.keys(), 
                     key=lambda p: sum(project_layer_percentages[p].values()), 
                     reverse=True)[:10]
    
    if len(projects) < 2:
        print("项目数量不足，无法计算相似性")
        return
    
    # 构建特征向量（每个项目的根因层次分布）
    feature_matrix = []
    for project in projects:
        features = [project_layer_percentages[project].get(layer, 0) for layer in LAYER_ORDER]
        feature_matrix.append(features)
    
    feature_matrix = np.array(feature_matrix)
    
    # 计算项目间的相关性（Pearson相关系数）
    similarity_matrix = np.zeros((len(projects), len(projects)))
    for i in range(len(projects)):
        for j in range(len(projects)):
            if i == j:
                similarity_matrix[i, j] = 1.0
            else:
                if SCIPY_AVAILABLE:
                    corr, _ = pearsonr(feature_matrix[i], feature_matrix[j])
                    similarity_matrix[i, j] = corr
                else:
                    # 使用numpy计算Pearson相关系数
                    x = feature_matrix[i]
                    y = feature_matrix[j]
                    x_mean = np.mean(x)
                    y_mean = np.mean(y)
                    numerator = np.sum((x - x_mean) * (y - y_mean))
                    denominator = np.sqrt(np.sum((x - x_mean)**2) * np.sum((y - y_mean)**2))
                    if denominator > 0:
                        corr = numerator / denominator
                    else:
                        corr = 0.0
                    similarity_matrix[i, j] = corr
    
    # 创建热力图
    plt.figure(figsize=(12, 10))
    ax = sns.heatmap(similarity_matrix,
                     annot=True,
                     fmt='.2f',
                     cmap='RdYlGn',
                     xticklabels=projects,
                     yticklabels=projects,
                     cbar_kws={'label': '相关系数'},
                     linewidths=0.5,
                     linecolor='gray',
                     vmin=-1,
                     vmax=1,
                     center=0,
                     square=True,
                     cbar=True,
                     annot_kws={'fontsize': 9, 'fontproperties': chinese_font_prop})
    
    plt.title('项目间根因分布相似性矩阵（Pearson相关系数）\n值越接近1表示根因分布模式越相似', 
              fontsize=14, pad=20, fontweight='bold', fontproperties=chinese_font_prop)
    plt.xlabel('项目', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    plt.ylabel('项目', fontsize=12, fontweight='bold', fontproperties=chinese_font_prop)
    plt.xticks(rotation=45, ha='right', fontproperties=chinese_font_prop)
    plt.yticks(rotation=0, fontproperties=chinese_font_prop)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"项目相似性热力图已保存: {output_file}")

def create_top_layers_comparison(project_layer_percentages: Dict[str, Dict[str, float]], output_file: str):
    """创建各项目Top 3根因层次对比"""
    setup_chinese_font()
    
    projects = sorted(project_layer_percentages.keys(), 
                     key=lambda p: sum(project_layer_percentages[p].values()), 
                     reverse=True)[:8]
    
    if not projects:
        print("没有足够的数据生成图表")
        return
    
    # 为每个项目提取Top 3层次
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E2']
    
    for idx, project in enumerate(projects):
        if idx >= len(axes):
            break
        
        ax = axes[idx]
        layer_data = project_layer_percentages[project]
        top_layers = sorted(layer_data.items(), key=lambda x: x[1], reverse=True)[:5]
        
        layers = [l[0] for l in top_layers]
        percentages = [l[1] for l in top_layers]
        
        bars = ax.barh(layers, percentages, color=colors[:len(layers)])
        ax.set_xlabel('占比 (%)', fontsize=10, fontproperties=chinese_font_prop)
        ax.set_title(f'{project}\nTop 5根因层次', fontsize=11, fontweight='bold', fontproperties=chinese_font_prop)
        ax.set_xlim(0, max(percentages) * 1.2 if percentages else 100)
        ax.grid(axis='x', alpha=0.3)
        
        # 添加数值标签
        for bar, pct in zip(bars, percentages):
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                   f'{pct:.1f}%', ha='left', va='center', fontsize=9, fontproperties=chinese_font_prop)
    
    # 隐藏多余的子图
    for idx in range(len(projects), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('各项目Top 5根因层次分布对比', 
                 fontsize=16, fontweight='bold', fontproperties=chinese_font_prop)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"项目Top层次对比已保存: {output_file}")

def main():
    """主函数"""
    input_file = 'data/final_bug_results_with_root_cause_completed_symptom.json'
    output_dir = Path('plot')
    output_dir.mkdir(exist_ok=True)
    
    print("=" * 80)
    print("开始生成项目间对比可视化图表...")
    print("=" * 80)
    
    # 加载和处理数据
    project_layer_percentages, project_symptom_total, project_layer_by_symptom = load_and_process_data(input_file)
    
    if not project_layer_percentages:
        print("没有足够的数据生成图表")
        return
    
    # 生成各种对比图表
    print("\n生成项目间对比图表...")
    
    # 1. 根因层次分布对比（堆叠柱状图）
    create_layer_distribution_comparison_stacked(
        project_layer_percentages,
        str(output_dir / 'project_layer_distribution_stacked.png')
    )
    
    # 2. 根因层次分布对比（分组柱状图）
    create_layer_distribution_comparison_grouped(
        project_layer_percentages,
        str(output_dir / 'project_layer_distribution_grouped.png')
    )
    
    # 3. 症状分布对比
    create_symptom_distribution_comparison(
        project_symptom_total,
        str(output_dir / 'project_symptom_distribution_comparison.png')
    )
    
    # 4. 项目相似性热力图
    create_project_similarity_heatmap(
        project_layer_percentages,
        str(output_dir / 'project_similarity_heatmap.png')
    )
    
    # 5. Top层次对比
    create_top_layers_comparison(
        project_layer_percentages,
        str(output_dir / 'project_top_layers_comparison.png')
    )
    
    print("\n" + "=" * 80)
    print("所有项目对比图表生成完成！")
    print("=" * 80)

if __name__ == '__main__':
    main()
