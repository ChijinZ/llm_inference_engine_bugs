#!/usr/bin/env python3
"""
生成Markdown格式的趋势统计表格
"""

import pandas as pd
from pathlib import Path

def main():
    # 读取CSV文件
    csv_file = Path("reports/symptom_trends_statistics.csv")
    if not csv_file.exists():
        print(f"错误: 找不到文件 {csv_file}")
        return
    
    df = pd.read_csv(csv_file, encoding='utf-8-sig')
    
    # 创建Markdown表格
    projects = ['llama.cpp', 'vllm', 'DeepSpeed', 'mlc-llm', 'TensorRT-LLM', 'TGI']
    symptoms = [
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
    
    # 创建表格内容
    markdown_content = "# Bug症状时间趋势统计表\n\n"
    markdown_content += "本表格展示了各LLM推理引擎的bug症状类型随时间推移的统计显著性变化趋势。\n\n"
    markdown_content += "**说明:**\n"
    markdown_content += "- p value < 0.001: 极显著趋势\n"
    markdown_content += "- p value < 0.05: 显著趋势\n"
    markdown_content += "- p value >= 0.05: 无显著趋势\n"
    markdown_content += "- ↗: 上升趋势\n"
    markdown_content += "- ↘: 下降趋势\n"
    markdown_content += "- →: 无显著变化\n\n"
    
    # 为每个项目创建表格
    for project in projects:
        project_df = df[df['Engine'] == project]
        if len(project_df) == 0:
            continue
        
        markdown_content += f"## {project}\n\n"
        markdown_content += "| Bug Type | p value | Trend | Sample Size |\n"
        markdown_content += "|----------|---------|-------|-------------|\n"
        
        for symptom in symptoms:
            symptom_row = project_df[project_df['Bug Type'] == symptom]
            if len(symptom_row) > 0:
                row = symptom_row.iloc[0]
                p_val = row['p value']
                trend = row['Trend']
                sample = int(row['Sample Size'])
                markdown_content += f"| {symptom} | {p_val} | {trend} | {sample} |\n"
            else:
                markdown_content += f"| {symptom} | N/A | → | 0 |\n"
        
        markdown_content += "\n"
    
    # 保存Markdown文件
    output_file = Path("reports/symptom_trends_statistics.md")
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(markdown_content)
    
    print(f"Markdown表格已保存到: {output_file}")
    
    # 创建汇总表格（所有项目在一个表格中）
    markdown_summary = "# Bug症状时间趋势统计表（汇总）\n\n"
    markdown_summary += "| Engine | Bug Type | p value | Trend | Sample Size |\n"
    markdown_summary += "|--------|----------|---------|-------|-------------|\n"
    
    for project in projects:
        project_df = df[df['Engine'] == project]
        for symptom in symptoms:
            symptom_row = project_df[project_df['Bug Type'] == symptom]
            if len(symptom_row) > 0:
                row = symptom_row.iloc[0]
                p_val = row['p value']
                trend = row['Trend']
                sample = int(row['Sample Size'])
                markdown_summary += f"| {project} | {symptom} | {p_val} | {trend} | {sample} |\n"
            else:
                markdown_summary += f"| {project} | {symptom} | N/A | → | 0 |\n"
    
    output_summary = Path("reports/symptom_trends_statistics_summary.md")
    with open(output_summary, 'w', encoding='utf-8') as f:
        f.write(markdown_summary)
    
    print(f"汇总表格已保存到: {output_summary}")


if __name__ == "__main__":
    main()
