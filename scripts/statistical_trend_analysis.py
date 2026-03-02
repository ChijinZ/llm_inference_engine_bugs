#!/usr/bin/env python3
"""
统计趋势分析脚本
分析每个引擎的每种bug症状类型随时间是否有显著变化趋势
生成包含p值和趋势方向的表格
"""

import json
import re
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import linregress

# 十类症状定义
SYMPTOM_CATEGORIES = [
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

# 项目列表
PROJECTS = ['llama.cpp', 'vllm', 'DeepSpeed', 'mlc-llm', 'TensorRT-LLM', 'TGI']

# 显著性水平配置（可调整）
SIGNIFICANCE_LEVELS = {
    'highly_significant': 0.001,  # 极显著
    'significant': 0.05,           # 显著
    'marginally_significant': 0.10 # 边缘显著（可选）
}


def extract_project_name(url):
    """Extract project name from URL."""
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
    return "Unknown"


def normalize_symptom(symptom):
    """Normalize symptom to one of the 10 categories."""
    if not symptom:
        return "Other"
    
    if symptom in SYMPTOM_CATEGORIES:
        return symptom
    
    symptom_lower = symptom.lower()
    
    if "incorrect" in symptom_lower or "inaccuracy" in symptom_lower or "wrong output" in symptom_lower:
        return "Incorrect/Inaccuracy Output"
    elif "build" in symptom_lower or "compilation" in symptom_lower or "compile" in symptom_lower:
        return "Build/Compilation Error"
    elif "crash" in symptom_lower or "runtime" in symptom_lower:
        return "Runtime Crash"
    elif "performance" in symptom_lower or "memory" in symptom_lower:
        return "Performance/Memory Issue"
    elif "api" in symptom_lower or "argument" in symptom_lower or "parsing" in symptom_lower:
        return "API/argument parsing Error"
    elif "hardware" in symptom_lower or "backend" in symptom_lower or "compatibility" in symptom_lower:
        return "Hardware/Backend Compatibility Issue"
    elif "loading" in symptom_lower or "model loading" in symptom_lower:
        return "Model Loading Error"
    elif "distributed" in symptom_lower or "parallelism" in symptom_lower or "sharding" in symptom_lower:
        return "Distributed Parallelism/Sharding Bug"
    elif "security" in symptom_lower or "vulnerability" in symptom_lower:
        return "Security Vulnerability"
    else:
        return "Other"


def parse_timestamp(timestamp_str):
    """Parse ISO timestamp string to datetime."""
    try:
        return datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
    except:
        return None


def load_and_merge_data(bug_file, timestamp_file):
    """Load bug data and merge with timestamps."""
    print("正在加载数据文件...")
    
    # Load bug data
    with open(bug_file, 'r', encoding='utf-8') as f:
        bug_data = json.load(f)
    
    bugs = bug_data.get('bugs', {})
    print(f"加载了 {len(bugs):,} 个bug记录")
    
    # Load timestamp data
    timestamps = {}
    if timestamp_file.exists():
        with open(timestamp_file, 'r', encoding='utf-8') as f:
            timestamp_data = json.load(f)
        
        for url, info in timestamp_data.items():
            if 'timestamp' in info:
                timestamps[url] = info['timestamp']
        print(f"加载了 {len(timestamps):,} 个时间戳记录")
    
    # Merge data
    merged_data = []
    for url, bug_info in bugs.items():
        entry = bug_info.copy()
        entry['url'] = url
        entry['project'] = extract_project_name(url)
        entry['symptom_normalized'] = normalize_symptom(bug_info.get('symptom', ''))
        
        # Add timestamp if available
        if url in timestamps:
            entry['timestamp'] = timestamps[url]
            entry['datetime'] = parse_timestamp(timestamps[url])
        else:
            entry['timestamp'] = None
            entry['datetime'] = None
        
        merged_data.append(entry)
    
    # Filter out entries without timestamps
    data_with_time = [d for d in merged_data if d['datetime'] is not None]
    print(f"有时间戳的记录: {len(data_with_time):,}")
    
    return data_with_time


def mann_kendall_test(y):
    """
    Mann-Kendall趋势检验
    返回: (统计量, p值)
    """
    n = len(y)
    if n < 3:
        return None, 1.0
    
    # 计算S统计量
    s = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            s += np.sign(y[j] - y[i])
    
    # 计算方差
    var_s = n * (n - 1) * (2 * n + 5) / 18
    
    # 标准化
    if s > 0:
        z = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / np.sqrt(var_s)
    else:
        z = 0
    
    # 计算p值（双尾检验）
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    
    return z, p_value


def linear_trend_test(x, y):
    """
    线性回归趋势检验
    返回: (斜率, p值, 趋势方向)
    """
    if len(y) < 3 or np.var(y) == 0:
        return 0, 1.0, "→"
    
    # 线性回归
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    
    # 判断趋势方向（使用可配置的显著性水平）
    alpha_high = SIGNIFICANCE_LEVELS['highly_significant']
    alpha_sig = SIGNIFICANCE_LEVELS['significant']
    
    if p_value < alpha_high:
        if slope > 0:
            trend = "↗"
        else:
            trend = "↘"
    elif p_value < alpha_sig:
        if slope > 0:
            trend = "↗"
        else:
            trend = "↘"
    else:
        trend = "→"
    
    return slope, p_value, trend


def analyze_trend_for_symptom(data, project, symptom, min_samples=3):
    """
    分析特定项目和症状的趋势
    返回: (p值, 趋势方向, 样本数)
    """
    # 过滤数据
    project_symptom_data = [
        d for d in data 
        if d.get('project') == project and d.get('symptom_normalized') == symptom
    ]
    
    if len(project_symptom_data) < min_samples:
        return None, "→", len(project_symptom_data)
    
    # 按月份聚合
    monthly_counts = defaultdict(int)
    for entry in project_symptom_data:
        dt = entry['datetime']
        if dt:
            month_key = dt.strftime('%Y-%m')
            monthly_counts[month_key] += 1
    
    if len(monthly_counts) < min_samples:
        return None, "→", len(project_symptom_data)
    
    # 准备时间序列数据
    sorted_months = sorted(monthly_counts.keys())
    counts = [monthly_counts[m] for m in sorted_months]
    
    # 转换为数值时间（月份序号）
    x = np.arange(len(sorted_months))
    y = np.array(counts)
    
    # 使用线性回归检验趋势
    slope, p_value, trend = linear_trend_test(x, y)
    
    # 也可以使用Mann-Kendall检验作为补充
    # mk_z, mk_p = mann_kendall_test(y)
    
    return p_value, trend, len(project_symptom_data)


def format_p_value(p_value):
    """格式化p值显示（使用可配置的显著性水平）"""
    if p_value is None:
        return "N/A"
    
    alpha_high = SIGNIFICANCE_LEVELS['highly_significant']
    alpha_sig = SIGNIFICANCE_LEVELS['significant']
    
    if p_value < alpha_high:
        return f"< {alpha_high}"
    elif p_value < 0.01:
        return f"{p_value:.3f}"
    elif p_value < alpha_sig:
        return f"{p_value:.3f}"
    else:
        return f"{p_value:.2f}"


def create_trend_table(data):
    """创建趋势分析表格"""
    print("\n正在分析各项目和症状的趋势...")
    
    results = []
    
    for project in PROJECTS:
        for symptom in SYMPTOM_CATEGORIES:
            p_value, trend, sample_size = analyze_trend_for_symptom(data, project, symptom)
            
            results.append({
                'Project': project,
                'Symptom': symptom,
                'p_value': p_value,
                'Trend': trend,
                'Sample_Size': sample_size
            })
    
    # 创建DataFrame
    df = pd.DataFrame(results)
    
    # 过滤掉样本数太少的行
    df = df[df['Sample_Size'] >= 3]
    
    return df


def print_table(df):
    """打印表格"""
    print("\n" + "=" * 100)
    print("Bug症状时间趋势统计表")
    print("=" * 100)
    
    # 按项目分组打印
    for project in PROJECTS:
        project_df = df[df['Project'] == project]
        if len(project_df) == 0:
            continue
        
        print(f"\n{project}:")
        print("-" * 100)
        print(f"{'Symptom':<50} {'p value':<15} {'Trend':<10} {'Sample':<10}")
        print("-" * 100)
        
        for _, row in project_df.iterrows():
            symptom = row['Symptom']
            p_val = format_p_value(row['p_value'])
            trend = row['Trend']
            sample = row['Sample_Size']
            
            print(f"{symptom:<50} {p_val:<15} {trend:<10} {sample:<10}")
    
    alpha_high = SIGNIFICANCE_LEVELS['highly_significant']
    alpha_sig = SIGNIFICANCE_LEVELS['significant']
    
    print("\n" + "=" * 100)
    print("说明:")
    print(f"  p value < {alpha_high}: 极显著趋势")
    print(f"  p value < {alpha_sig}: 显著趋势")
    print(f"  p value >= {alpha_sig}: 无显著趋势")
    print("  ↗: 上升趋势")
    print("  ↘: 下降趋势")
    print("  →: 无显著变化")
    print(f"\n注意: 显著性水平是可配置的（当前: 极显著={alpha_high}, 显著={alpha_sig}）")
    print("=" * 100)


def save_table_to_csv(df, output_file):
    """保存表格到CSV文件"""
    # 格式化p值列
    df_display = df.copy()
    df_display['p_value'] = df_display['p_value'].apply(format_p_value)
    
    # 重命名列
    df_display = df_display.rename(columns={
        'Project': 'Engine',
        'Symptom': 'Bug Type',
        'p_value': 'p value',
        'Trend': 'Trend',
        'Sample_Size': 'Sample Size'
    })
    
    # 保存
    df_display.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n表格已保存到: {output_file}")


def save_table_to_latex(df, output_file):
    """保存表格到LaTeX格式"""
    # 格式化p值列
    df_display = df.copy()
    df_display['p_value'] = df_display['p_value'].apply(format_p_value)
    
    # 重命名列
    df_display = df_display.rename(columns={
        'Project': 'Engine',
        'Symptom': 'Bug Type',
        'p_value': 'p value',
        'Trend': 'Trend',
        'Sample_Size': 'Sample Size'
    })
    
    # 转换为LaTeX
    latex_str = df_display.to_latex(index=False, escape=False, longtable=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(latex_str)
    
    print(f"LaTeX表格已保存到: {output_file}")


def main():
    """Main function."""
    # File paths
    bug_file = Path("data/filtered_bugs_chart_criteria.json")
    timestamp_file = Path("data/analysis_cache_with_timestamp.json")
    output_dir = Path("reports")
    output_dir.mkdir(exist_ok=True)
    
    # Load data
    data = load_and_merge_data(bug_file, timestamp_file)
    
    if len(data) == 0:
        print("错误: 没有找到带时间戳的数据")
        return
    
    # Analyze trends
    df = create_trend_table(data)
    
    # Print table
    print_table(df)
    
    # Save to files
    save_table_to_csv(df, output_dir / "symptom_trends_statistics.csv")
    save_table_to_latex(df, output_dir / "symptom_trends_statistics.tex")
    
    # Summary statistics
    alpha_high = SIGNIFICANCE_LEVELS['highly_significant']
    alpha_sig = SIGNIFICANCE_LEVELS['significant']
    
    print(f"\n统计摘要:")
    print(f"  总分析项: {len(df)}")
    print(f"  显著趋势 (p < {alpha_sig}): {len(df[df['p_value'] < alpha_sig])}")
    print(f"  极显著趋势 (p < {alpha_high}): {len(df[df['p_value'] < alpha_high])}")
    print(f"  上升趋势: {len(df[df['Trend'] == '↗'])}")
    print(f"  下降趋势: {len(df[df['Trend'] == '↘'])}")
    print(f"  无显著变化: {len(df[df['Trend'] == '→'])}")
    print(f"\n使用的显著性水平:")
    print(f"  极显著阈值: {alpha_high}")
    print(f"  显著阈值: {alpha_sig}")
    
    print("\n分析完成！")


if __name__ == "__main__":
    main()
