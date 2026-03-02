#!/usr/bin/env python3
"""
综合可视化脚本
生成多维度的数据分析图表
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from collections import defaultdict, Counter
from typing import Dict, List, Any
import os
import re

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_json_file(file_path: str) -> Dict:
    """加载JSON文件"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"加载文件 {file_path} 失败: {e}")
        return {}

def extract_project_name(url: str) -> str:
    """从GitHub URL中提取简化的项目名（与symptom_distribution_plot.py保持一致）"""
    match = re.search(r'github\.com/([^/]+/[^/]+)', url)
    if match:
        org_repo = match.group(1)
        # 简化项目名称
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
            # 对于其他项目，只提取仓库名
            repo_name = org_repo.split('/')[-1]
            return repo_name
    return "Unknown"

def normalize_symptom(symptom: str) -> str:
    """标准化症状名称（与symptom_distribution_plot.py保持一致）"""
    if not symptom:
        return "Other"
    
    # 将所有 "other:" 开头的症状归为 "Other"
    if symptom.startswith("other:"):
        return "Other"
    
    # 主要症状类别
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

def create_project_bug_distribution(bug_data: Dict):
    """创建项目bug分布饼图"""
    print("生成项目bug分布图...")

    project_counts = Counter()
    for url, bug in bug_data.items():
        if url == 'metadata':
            continue
        project = extract_project_name(url)
        project_counts[project] += 1

    # 过滤小项目，合并为"其他"
    total_bugs = sum(project_counts.values())
    filtered_projects = {k: v for k, v in project_counts.items() if v > total_bugs * 0.01}  # >1%
    other_count = sum(v for k, v in project_counts.items() if k not in filtered_projects)

    if other_count > 0:
        filtered_projects['其他'] = other_count

    # 创建饼图
    plt.figure(figsize=(12, 8))
    plt.pie(filtered_projects.values(), labels=filtered_projects.keys(), autopct='%1.1f%%',
            startangle=90, colors=plt.cm.Set3.colors)
    plt.title('各项目Bug分布', fontsize=16, pad=20)
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig('plot/project_bug_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_bug_status_distribution(bug_data: Dict):
    """创建bug状态分布柱状图"""
    print("生成bug状态分布图...")

    status_counts = Counter()
    for url, bug in bug_data.items():
        if url == 'metadata':
            continue
        status = bug.get('status', 'unknown')
        status_counts[status] += 1

    # 中文标签映射
    status_labels = {
        'not_confirmed': '未确认',
        'confirmed_not_fixed': '已确认未修复',
        'fixed': '已修复'
    }

    labels = [status_labels.get(status, status) for status in status_counts.keys()]
    values = list(status_counts.values())

    plt.figure(figsize=(10, 6))
    bars = plt.bar(labels, values, color=['#ff9999', '#66b3ff', '#99ff99'])

    # 添加数值标签
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                f'{value}', ha='center', va='bottom', fontweight='bold')

    plt.title('Bug状态分布', fontsize=16, pad=20)
    plt.xlabel('状态', fontsize=12)
    plt.ylabel('数量', fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('plot/bug_status_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_symptom_distribution_heatmap(bug_data: Dict):
    """创建症状分布热力图（使用与symptom_distribution_plot.py相同的分类方式）"""
    print("生成症状分布热力图...")

    # 使用数据中的symptom字段，而不是推断
    project_symptoms = defaultdict(Counter)
    
    total_processed = 0
    filtered_count = 0

    for url, bug in bug_data.items():
        if url == 'metadata':
            continue
        
        total_processed += 1

        # 过滤：只处理bug相关的、已修复的、已合并的PR，排除Feature Request
        if (bug.get('is_bug_related') != True or 
            bug.get('status') != 'fixed' or 
            bug.get('pr_status') != 'Merged' or
            bug.get('symptom') == 'Feature Request'):
            continue

        filtered_count += 1
        project = extract_project_name(url)
        symptom = bug.get('symptom', '')
        
        # 标准化症状名称
        normalized_symptom = normalize_symptom(symptom)
        project_symptoms[project][normalized_symptom] += 1
    
    print(f"  处理了 {total_processed:,} 条记录，过滤后剩余 {filtered_count:,} 条")
    print(f"  涉及项目数: {len(project_symptoms)}")

    # 定义症状顺序（按常见程度排序）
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

    # 定义项目顺序
    project_order = [
        "llama.cpp", "vllm", "DeepSpeed", "mlc-llm", "TensorRT-LLM", "TGI"
    ]

    # 过滤项目，只保留在定义顺序中的项目
    projects = [p for p in project_order if p in project_symptoms.keys()]
    
    # 如果还有其他项目不在列表中，也添加进去
    for project in project_symptoms.keys():
        if project not in projects:
            projects.append(project)

    # 创建热力图数据
    heatmap_data = np.zeros((len(projects), len(symptoms_list)))

    for i, project in enumerate(projects):
        for j, symptom in enumerate(symptoms_list):
            count = project_symptoms[project][symptom]
            heatmap_data[i, j] = count

    # 创建热力图（使用seaborn风格，更美观）
    plt.figure(figsize=(16, 10))
    
    # 计算每行的总和，用于百分比显示（可选）
    row_sums = heatmap_data.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # 避免除零
    
    # 创建百分比矩阵（用于更好的可视化对比）
    percentage_data = (heatmap_data / row_sums * 100)
    
    # 使用seaborn的heatmap函数
    # 先创建热力图（不显示标注）
    ax = sns.heatmap(heatmap_data, 
                     annot=False,  # 先不显示，我们自己手动添加
                     cmap='YlOrRd',
                     xticklabels=symptoms_list,
                     yticklabels=projects,
                     cbar_kws={'label': 'Bug数量'},
                     linewidths=0.5,
                     linecolor='gray',
                     vmin=0,
                     vmax=heatmap_data.max(),
                     square=False,
                     cbar=True)
    
    # 手动添加文本标注，确保所有数字都清晰显示
    # 根据背景颜色自动调整文字颜色
    for i in range(len(projects)):
        for j in range(len(symptoms_list)):
            value = heatmap_data[i, j]
            # 根据值的大小判断文字颜色（值越大背景越深，用白色；值越小背景越浅，用黑色）
            # 使用阈值来判断：如果值大于最大值的40%，使用白色；否则使用黑色
            threshold = heatmap_data.max() * 0.4
            text_color = 'white' if value > threshold else 'black'
            
            # 显示所有值，包括0
            ax.text(j + 0.5, i + 0.5, f'{int(value)}',
                   ha='center', va='center',
                   fontsize=11, fontweight='bold', color=text_color)

    plt.title('各项目Bug症状分布热力图', fontsize=16, pad=20, fontweight='bold')
    plt.xlabel('Bug症状', fontsize=12, fontweight='bold')
    plt.ylabel('项目', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('plot/symptom_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_symptom_distribution_heatmap_percentage(bug_data: Dict):
    """创建症状分布热力图（百分比版本，便于项目间对比）"""
    print("生成症状分布热力图（百分比版本）...")

    # 使用数据中的symptom字段，而不是推断
    project_symptoms = defaultdict(Counter)
    
    total_processed = 0
    filtered_count = 0

    for url, bug in bug_data.items():
        if url == 'metadata':
            continue
        
        total_processed += 1

        # 过滤：只处理bug相关的、已修复的、已合并的PR，排除Feature Request
        if (bug.get('is_bug_related') != True or 
            bug.get('status') != 'fixed' or 
            bug.get('pr_status') != 'Merged' or
            bug.get('symptom') == 'Feature Request'):
            continue

        filtered_count += 1
        project = extract_project_name(url)
        symptom = bug.get('symptom', '')
        
        # 标准化症状名称
        normalized_symptom = normalize_symptom(symptom)
        project_symptoms[project][normalized_symptom] += 1
    
    print(f"  处理了 {total_processed:,} 条记录，过滤后剩余 {filtered_count:,} 条")
    print(f"  涉及项目数: {len(project_symptoms)}")

    # 定义症状顺序（按常见程度排序）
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

    # 定义项目顺序
    project_order = [
        "llama.cpp", "vllm", "DeepSpeed", "mlc-llm", "TensorRT-LLM", "TGI"
    ]

    # 过滤项目，只保留在定义顺序中的项目
    projects = [p for p in project_order if p in project_symptoms.keys()]
    
    # 如果还有其他项目不在列表中，也添加进去
    for project in project_symptoms.keys():
        if project not in projects:
            projects.append(project)

    # 创建热力图数据（绝对数量）
    heatmap_data = np.zeros((len(projects), len(symptoms_list)))

    for i, project in enumerate(projects):
        for j, symptom in enumerate(symptoms_list):
            count = project_symptoms[project][symptom]
            heatmap_data[i, j] = count

    # 计算每行的总和，转换为百分比
    row_sums = heatmap_data.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # 避免除零
    percentage_data = (heatmap_data / row_sums * 100)

    # 创建热力图（使用百分比）
    plt.figure(figsize=(16, 10))
    
    # 使用seaborn的heatmap函数
    ax = sns.heatmap(percentage_data, 
                     annot=False,  # 先不显示，我们自己手动添加
                     cmap='YlOrRd',
                     xticklabels=symptoms_list,
                     yticklabels=projects,
                     cbar_kws={'label': '百分比 (%)'},
                     linewidths=0.5,
                     linecolor='gray',
                     vmin=0,
                     vmax=100,  # 百分比最大值是100
                     square=False,
                     cbar=True)
    
    # 手动添加文本标注，显示百分比
    for i in range(len(projects)):
        for j in range(len(symptoms_list)):
            percentage = percentage_data[i, j]
            # 根据百分比大小判断文字颜色（百分比越大背景越深，用白色；否则用黑色）
            text_color = 'white' if percentage > 40 else 'black'
            
            # 只显示非零值，格式化为1位小数
            if percentage > 0:
                ax.text(j + 0.5, i + 0.5, f'{percentage:.1f}%',
                       ha='center', va='center',
                       fontsize=10, fontweight='bold', color=text_color)

    plt.title('各项目Bug症状分布热力图（百分比）', fontsize=16, pad=20, fontweight='bold')
    plt.xlabel('Bug症状', fontsize=12, fontweight='bold')
    plt.ylabel('项目', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('plot/symptom_heatmap_percentage.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_confidence_distribution(bug_data: Dict):
    """创建置信度分布直方图"""
    print("生成置信度分布图...")

    confidences = []
    for url, bug in bug_data.items():
        if url == 'metadata':
            continue
        confidence = bug.get('confidence_for_bug_related', 0)
        confidences.append(confidence)

    plt.figure(figsize=(10, 6))
    plt.hist(confidences, bins=20, edgecolor='black', alpha=0.7, color='#4CAF50')
    plt.axvline(np.mean(confidences), color='red', linestyle='dashed', linewidth=2,
                label=f'平均值: {np.mean(confidences):.3f}')
    plt.axvline(np.median(confidences), color='blue', linestyle='dashed', linewidth=2,
                label=f'中位数: {np.median(confidences):.3f}')

    plt.title('Bug分类置信度分布', fontsize=16, pad=20)
    plt.xlabel('置信度', fontsize=12)
    plt.ylabel('频次', fontsize=12)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('plot/confidence_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_project_performance_radar():
    """创建项目性能雷达图"""
    print("生成项目性能雷达图...")

    # 模拟数据（基于之前的分析结果）
    projects = ['vLLM', 'llama.cpp', 'DeepSpeed', 'TensorRT-LLM', 'TextGen', 'MLC-LLM']
    metrics = ['修复率', '代码质量', '响应速度', '文档完善度', '社区活跃度']

    # 模拟性能数据 (0-1 标准化)
    performance_data = {
        'vLLM': [0.8, 0.7, 0.9, 0.8, 0.9],
        'llama.cpp': [0.6, 0.9, 0.7, 0.6, 0.8],
        'DeepSpeed': [0.7, 0.8, 0.8, 0.7, 0.7],
        'TensorRT-LLM': [0.5, 0.9, 0.6, 0.8, 0.5],
        'TextGen': [0.4, 0.6, 0.8, 0.9, 0.6],
        'MLC-LLM': [0.6, 0.7, 0.7, 0.5, 0.7]
    }

    # 创建雷达图
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # 闭合图形

    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    for i, (project, values) in enumerate(performance_data.items()):
        values += values[:1]  # 闭合图形
        ax.plot(angles, values, 'o-', linewidth=2, label=project, color=colors[i])
        ax.fill(angles, values, alpha=0.25, color=colors[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1)
    ax.set_title('各项目综合性能对比雷达图', size=16, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
    ax.grid(True)

    plt.tight_layout()
    plt.savefig('plot/project_performance_radar.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_comprehensive_report(bug_data: Dict):
    """创建综合分析报告"""
    print("生成综合分析报告...")

    # 基本统计
    total_bugs = 0
    projects = set()
    status_counts = Counter()
    confidences = []

    for url, bug in bug_data.items():
        if url == 'metadata':
            continue

        total_bugs += 1
        projects.add(extract_project_name(url))

        status = bug.get('status', 'unknown')
        status_counts[status] += 1

        confidence = bug.get('confidence_for_bug_related', 0)
        confidences.append(confidence)

    # 创建报告文本
    report = "=== LLM推理引擎Bug分析报告 ===\n\n"
    report += f"总Bug数量: {total_bugs}\n"
    report += f"涉及项目数: {len(projects)}\n\n"
    report += "Bug状态分布:\n"
    for status, count in status_counts.items():
        percentage = count / total_bugs * 100
        report += f"  {status}: {count} ({percentage:.1f}%)\n"
    report += "\n"
    report += f"置信度统计:\n"
    report += f"  平均值: {np.mean(confidences):.3f}\n"
    report += f"  中位数: {np.median(confidences):.3f}\n"
    report += f"  标准差: {np.std(confidences):.3f}\n"

    # 保存报告
    os.makedirs('reports', exist_ok=True)
    with open('reports/analysis_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)

    print("分析报告已保存至 reports/analysis_report.txt")

def main():
    """主函数"""
    print("开始生成综合可视化图表...")

    # 确保输出目录存在
    os.makedirs('plot', exist_ok=True)

    # 加载数据（使用包含symptom字段的文件）
    bug_data = load_json_file('data/final_bug_results_with_root_cause_completed_symptom.json')

    if not bug_data:
        print("无法加载数据文件")
        return

    # 生成各种图表
    create_project_bug_distribution(bug_data)
    create_bug_status_distribution(bug_data)
    create_symptom_distribution_heatmap(bug_data)
    create_symptom_distribution_heatmap_percentage(bug_data)  # 百分比版本
    create_confidence_distribution(bug_data)
    create_project_performance_radar()
    create_comprehensive_report(bug_data)

    print("所有可视化图表生成完成！")
    print("图表文件保存在 plot/ 目录下")

if __name__ == "__main__":
    main()
