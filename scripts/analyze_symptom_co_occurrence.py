#!/usr/bin/env python3
"""
统计故障症状之间的共现关系
基于项目维度：统计在同一个项目中，不同symptom同时出现的频率
"""

import json
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, Set, List
from datetime import datetime
import sys

# 设置UTF-8编码
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

def extract_project_name(url: str) -> str:
    """从URL中提取项目名称"""
    if 'github.com/' in url:
        parts = url.split('github.com/')
        if len(parts) > 1:
            repo_part = parts[1].split('/')
            if len(repo_part) >= 2:
                owner = repo_part[0]
                # 标准化项目名称
                project_map = {
                    "ggml-org": "ggml-org",
                    "ggerganov": "ggml-org",
                    "vllm-project": "vllm-project",
                    "deepspeedai": "deepspeedai",
                    "microsoft": "deepspeedai",
                    "mlc-ai": "mlc-ai",
                    "NVIDIA": "NVIDIA",
                    "huggingface": "huggingface"
                }
                return project_map.get(owner, owner)
    return "unknown"

def analyze_symptom_co_occurrence(input_file: str, output_file: str):
    """分析故障症状之间的共现关系"""
    print("正在加载数据...")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    bugs = data.get('bugs', {})
    print(f"总bug数: {len(bugs):,}")
    
    # 按项目分组symptom
    project_symptoms: Dict[str, Set[str]] = defaultdict(set)
    symptom_counts = Counter()
    
    # 收集每个项目的所有symptom
    for url, bug_info in bugs.items():
        symptom = bug_info.get('symptom')
        if not symptom or symptom.startswith("other:"):
            continue
        
        project = extract_project_name(url)
        project_symptoms[project].add(symptom)
        symptom_counts[symptom] += 1
    
    # 统计symptom共现（在同一个项目中同时出现）
    symptom_co_occurrence: Dict[tuple, int] = defaultdict(int)
    
    for project, symptoms in project_symptoms.items():
        symptom_list = sorted(list(symptoms))
        # 统计两两组合
        for i, s1 in enumerate(symptom_list):
            for s2 in symptom_list[i+1:]:
                # 使用排序后的元组作为key，确保 (A, B) 和 (B, A) 是同一个
                pair = tuple(sorted([s1, s2]))
                symptom_co_occurrence[pair] += 1
    
    # 转换为字典格式，key为 "symptom1+symptom2"
    co_occurrence_dict = {}
    for (s1, s2), count in symptom_co_occurrence.items():
        key = f"{s1}+{s2}"
        co_occurrence_dict[key] = count
    
    # 准备输出数据
    output_data = {
        "metadata": {
            "description": "故障症状共现关系统计",
            "generated_at": datetime.now().isoformat(),
            "total_projects": len(project_symptoms),
            "total_symptom_pairs": len(co_occurrence_dict),
            "method": "基于项目维度：统计在同一个项目中同时出现的symptom对"
        },
        "symptom_frequency": dict(symptom_counts),
        "symptom_co_occurrence": co_occurrence_dict,
        "project_symptom_distribution": {
            project: sorted(list(symptoms)) 
            for project, symptoms in sorted(project_symptoms.items())
        }
    }
    
    # 保存结果
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*80}")
    print("故障症状共现关系统计结果")
    print(f"{'='*80}")
    print(f"\n📊 基本统计:")
    print(f"  总项目数: {len(project_symptoms):,}")
    print(f"  总symptom对数: {len(co_occurrence_dict):,}")
    print(f"  总symptom类型数: {len(symptom_counts):,}")
    
    print(f"\n📈 Symptom频率 (Top 10):")
    for symptom, count in symptom_counts.most_common(10):
        print(f"  {symptom:50s}: {count:6,}")
    
    print(f"\n🔗 Symptom共现关系 (Top 20):")
    sorted_pairs = sorted(co_occurrence_dict.items(), key=lambda x: x[1], reverse=True)
    for pair_key, count in sorted_pairs[:20]:
        s1, s2 = pair_key.split('+', 1)
        print(f"  {s1:40s} + {s2:40s}: {count:4,}")
    
    print(f"\n✅ 详细结果已保存到: {output_file}")
    print("="*80)

if __name__ == "__main__":
    input_file = "data/filtered_bugs_with_diffs.json"
    output_file = "data/symptom_co_occurrence.json"
    
    analyze_symptom_co_occurrence(input_file, output_file)