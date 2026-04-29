#!/usr/bin/env python3
"""
分析Bug症状变化趋势脚本
基于filtered_bugs_chart_criteria.json中的8,847个bug，分析十类症状的时间变化趋势
"""

import json
import argparse
import re
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.dates as mdates
from matplotlib.dates import MonthLocator, YearLocator, DateFormatter

# 十类症状定义（与图表一致）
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

# 症状颜色配置（与图表一致）
SYMPTOM_COLORS = {
    "Incorrect/Inaccuracy Output": "#FF6B6B",
    "Build/Compilation Error": "#4ECDC4",
    "Runtime Crash": "#FFB347",
    "Performance/Memory Issue": "#98D8C8",
    "API/argument parsing Error": "#F7DC6F",
    "Hardware/Backend Compatibility Issue": "#BB8FCE",
    "Model Loading Error": "#85C1E9",
    "Distributed Parallelism/Sharding Bug": "#F8BBD9",
    "Security Vulnerability": "cyan",
    "Other": "#BDC3C7"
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
    
    # Check if it's already a main category
    if symptom in SYMPTOM_CATEGORIES:
        return symptom
    
    # Group variations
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
    
    if isinstance(bug_data, dict) and 'bugs' in bug_data and isinstance(bug_data.get('bugs'), dict):
        bugs = bug_data.get('bugs', {})
    else:
        bugs = bug_data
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
    else:
        print(f"警告: 时间戳文件 {timestamp_file} 不存在，将无法进行时间趋势分析")
    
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
    data_without_time = len(merged_data) - len(data_with_time)
    
    print(f"有时间戳的记录: {len(data_with_time):,}")
    print(f"无时间戳的记录: {data_without_time:,}")
    
    return data_with_time


def analyze_trends_by_time_period(data, period='month', project_filter=None):
    """Analyze symptom trends by time period (month or quarter)."""
    trends = defaultdict(lambda: defaultdict(int))
    
    for entry in data:
        dt = entry['datetime']
        if dt is None:
            continue
        
        # Filter by project if specified
        if project_filter and entry.get('project') != project_filter:
            continue
        
        symptom = entry['symptom_normalized']
        
        if period == 'month':
            time_key = dt.strftime('%Y-%m')
        elif period == 'quarter':
            quarter = (dt.month - 1) // 3 + 1
            time_key = f"{dt.year}-Q{quarter}"
        else:
            time_key = dt.strftime('%Y')
        
        trends[time_key][symptom] += 1
    
    return dict(trends)


def create_trend_plot(trends_data, output_file, period='month', title_suffix=''):
    """Create trend visualization."""
    # Prepare data for plotting
    time_periods = sorted(trends_data.keys())
    
    # Calculate cumulative counts for each symptom
    symptom_totals = {symptom: [] for symptom in SYMPTOM_CATEGORIES}
    
    for time_period in time_periods:
        period_data = trends_data[time_period]
        for symptom in SYMPTOM_CATEGORIES:
            count = period_data.get(symptom, 0)
            symptom_totals[symptom].append(count)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 5, figsize=(20, 10))
    axes = axes.flatten()
    
    # Plot each symptom trend
    for idx, symptom in enumerate(SYMPTOM_CATEGORIES):
        ax = axes[idx]
        counts = symptom_totals[symptom]
        
        # Convert time periods to datetime for plotting
        if period == 'month':
            dates = [datetime.strptime(tp, '%Y-%m') for tp in time_periods]
        elif period == 'quarter':
            dates = []
            for tp in time_periods:
                year, quarter = tp.split('-Q')
                month = (int(quarter) - 1) * 3 + 1
                dates.append(datetime(int(year), month, 1))
        else:
            dates = [datetime.strptime(tp, '%Y') for tp in time_periods]
        
        ax.plot(dates, counts, marker='o', linewidth=2, 
                color=SYMPTOM_COLORS.get(symptom, '#BDC3C7'),
                markersize=4)
        ax.fill_between(dates, counts, alpha=0.3, 
                        color=SYMPTOM_COLORS.get(symptom, '#BDC3C7'))
        
        ax.set_title(symptom, fontsize=10, fontweight='bold', pad=5)
        ax.set_xlabel('Time', fontsize=8)
        ax.set_ylabel('Count', fontsize=8)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # Format x-axis
        if period == 'month':
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        elif period == 'quarter':
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        else:
            ax.xaxis.set_major_locator(mdates.YearLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    title = f'Bug Symptom Trends Over Time{title_suffix}'
    plt.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"趋势图已保存: {output_file}")


def create_stacked_area_plot(trends_data, output_file, period='month', title_suffix='', total_bugs=None):
    """Create stacked area chart showing all symptoms together."""
    time_periods = sorted(trends_data.keys())
    
    # Prepare data matrix
    symptom_matrix = []
    for symptom in SYMPTOM_CATEGORIES:
        counts = []
        for time_period in time_periods:
            counts.append(trends_data[time_period].get(symptom, 0))
        symptom_matrix.append(counts)
    
    # Convert time periods to datetime
    if period == 'month':
        dates = [datetime.strptime(tp, '%Y-%m') for tp in time_periods]
    elif period == 'quarter':
        dates = []
        for tp in time_periods:
            year, quarter = tp.split('-Q')
            month = (int(quarter) - 1) * 3 + 1
            dates.append(datetime(int(year), month, 1))
    else:
        dates = [datetime.strptime(tp, '%Y') for tp in time_periods]
    
    # Create stacked area plot
    fig, ax = plt.subplots(figsize=(16, 8))
    
    colors = [SYMPTOM_COLORS.get(symptom, '#BDC3C7') for symptom in SYMPTOM_CATEGORIES]
    ax.stackplot(dates, *symptom_matrix, labels=SYMPTOM_CATEGORIES, 
                 colors=colors, alpha=0.7)
    
    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Bug Count', fontsize=12)
    
    if total_bugs:
        title = f'Bug Symptom Trends - Stacked Area Chart{title_suffix} (Total: {total_bugs:,} bugs)'
    else:
        title = f'Bug Symptom Trends - Stacked Area Chart{title_suffix}'
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=9)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Format x-axis
    if period == 'month':
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    elif period == 'quarter':
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    else:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    plt.tight_layout()
    
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"堆叠面积图已保存: {output_file}")


def print_trend_statistics(trends_data, project_name=None):
    """Print trend statistics."""
    print("\n" + "=" * 80)
    if project_name:
        print(f"症状趋势统计 - {project_name}")
    else:
        print("症状趋势统计")
    print("=" * 80)
    
    time_periods = sorted(trends_data.keys())
    if not time_periods:
        print("  无数据")
        return
    
    print(f"\n时间范围: {time_periods[0]} 到 {time_periods[-1]}")
    print(f"时间周期数: {len(time_periods)}")
    
    # Calculate totals for each symptom
    symptom_totals = {symptom: 0 for symptom in SYMPTOM_CATEGORIES}
    for period_data in trends_data.values():
        for symptom in SYMPTOM_CATEGORIES:
            symptom_totals[symptom] += period_data.get(symptom, 0)
    
    total_all = sum(symptom_totals.values())
    if total_all == 0:
        print("  无数据")
        return
    
    print(f"\n各症状总计数:")
    for symptom, total in sorted(symptom_totals.items(), key=lambda x: x[1], reverse=True):
        if total > 0:
            percentage = total / total_all * 100
            print(f"  {symptom}: {total:,} ({percentage:.1f}%)")
    
    # Find peak periods for each symptom
    print(f"\n各症状的高峰期:")
    for symptom in SYMPTOM_CATEGORIES:
        period_counts = [(tp, trends_data[tp].get(symptom, 0)) 
                        for tp in time_periods]
        if period_counts:
            max_period, max_count = max(period_counts, key=lambda x: x[1])
            if max_count > 0:
                print(f"  {symptom}: {max_period} ({max_count}个)")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Analyze symptom trends over time")
    parser.add_argument(
        "--input-file",
        default="data/filtered_bugs_chart_criteria.json",
        help="Path to bug dataset JSON"
    )
    parser.add_argument(
        "--timestamp-file",
        default="data/analysis_cache_with_timestamp.json",
        help="Path to timestamp cache JSON"
    )
    parser.add_argument(
        "--output-dir",
        default="plot",
        help="Output directory for generated plots"
    )
    parser.add_argument(
        "--output-prefix",
        default="",
        help="Optional prefix added before each output filename"
    )
    args = parser.parse_args()

    # File paths
    bug_file = Path(args.input_file)
    timestamp_file = Path(args.timestamp_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    prefix = args.output_prefix
    
    # Load and merge data
    data = load_and_merge_data(bug_file, timestamp_file)
    
    if len(data) == 0:
        print("错误: 没有找到带时间戳的数据，无法进行趋势分析")
        return
    
    # Get project list
    projects = ['llama.cpp', 'vllm', 'DeepSpeed', 'mlc-llm', 'TensorRT-LLM', 'TGI']
    
    # Analyze overall trends
    print("\n正在分析整体月度趋势...")
    trends_monthly_all = analyze_trends_by_time_period(data, period='month')
    print_trend_statistics(trends_monthly_all)
    
    # Create overall visualizations
    print("\n正在生成整体趋势图表...")
    create_trend_plot(trends_monthly_all, 
                output_dir / f"{prefix}symptom_trends_individual.png", 
                     period='month', title_suffix=' (All Projects)')
    create_stacked_area_plot(trends_monthly_all, 
                    output_dir / f"{prefix}symptom_trends_stacked.png", 
                            period='month', title_suffix=' (All Projects)', 
                            total_bugs=len(data))
    
    # Analyze by quarter for broader view
    print("\n正在分析整体季度趋势...")
    trends_quarterly_all = analyze_trends_by_time_period(data, period='quarter')
    create_stacked_area_plot(trends_quarterly_all, 
                            output_dir / f"{prefix}symptom_trends_quarterly.png", 
                            period='quarter', title_suffix=' (All Projects)',
                            total_bugs=len(data))
    
    # Analyze trends for each project
    print("\n" + "=" * 80)
    print("开始分析各项目的症状趋势")
    print("=" * 80)
    
    for project in projects:
        print(f"\n{'='*80}")
        print(f"分析项目: {project}")
        print(f"{'='*80}")
        
        # Count bugs for this project
        project_data = [d for d in data if d.get('project') == project]
        project_count = len(project_data)
        
        if project_count == 0:
            print(f"  项目 {project} 无数据，跳过")
            continue
        
        print(f"  项目 {project} 的bug数量: {project_count:,}")
        
        # Analyze monthly trends
        trends_monthly = analyze_trends_by_time_period(project_data, period='month', project_filter=project)
        print_trend_statistics(trends_monthly, project_name=project)
        
        # Create visualizations for this project
        project_safe_name = project.replace('/', '_').replace('.', '_')
        
        # Individual symptom trends
        create_trend_plot(trends_monthly, 
                         output_dir / f"{prefix}symptom_trends_individual_{project_safe_name}.png", 
                         period='month', 
                         title_suffix=f' - {project}')
        
        # Stacked area chart
        create_stacked_area_plot(trends_monthly, 
                                output_dir / f"{prefix}symptom_trends_stacked_{project_safe_name}.png", 
                                period='month', 
                                title_suffix=f' - {project}',
                                total_bugs=project_count)
        
        # Quarterly trends
        trends_quarterly = analyze_trends_by_time_period(project_data, period='quarter', project_filter=project)
        create_stacked_area_plot(trends_quarterly, 
                                output_dir / f"{prefix}symptom_trends_quarterly_{project_safe_name}.png", 
                                period='quarter', 
                                title_suffix=f' - {project}',
                                total_bugs=project_count)
    
    print("\n" + "=" * 80)
    print("所有分析完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()
