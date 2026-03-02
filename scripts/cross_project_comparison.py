#!/usr/bin/env python3
"""
跨项目比较分析脚本
比较不同LLM引擎的bug模式、识别强弱项
"""

import json
import os
from collections import defaultdict, Counter
from typing import Dict, List, Any, Tuple
import numpy as np

def load_json_file(file_path: str) -> Dict:
    """加载JSON文件"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"加载文件 {file_path} 失败: {e}")
        return {}

def extract_project_name(url: str) -> str:
    """从GitHub URL中提取项目名"""
    try:
        if 'github.com' not in url:
            return 'unknown'
        parts = url.split('github.com/')[1].split('/')
        if len(parts) >= 2:
            return f"{parts[0]}/{parts[1]}"
    except:
        pass
    return 'unknown'

def get_project_category(project_name: str) -> str:
    """获取项目分类"""
    categories = {
        'C/C++ Native': ['ggml-org/llama.cpp'],
        'Python Framework': ['vllm-project/vllm', 'deepspeedai/DeepSpeed', 'mlc-ai/mlc-llm'],
        'Enterprise/Commercial': ['NVIDIA/TensorRT-LLM'],
        'Research/HuggingFace': ['huggingface/text-generation-inference']
    }

    for category, projects in categories.items():
        if project_name in projects:
            return category
    return 'Other'

def analyze_project_profiles(bug_data: Dict) -> Dict:
    """分析各项目的特征"""
    profiles = defaultdict(lambda: {
        'total_bugs': 0,
        'symptoms': Counter(),
        'status_distribution': Counter(),
        'confidence_scores': [],
        'fix_rate': 0,
        'avg_confidence': 0,
        'root_causes_count': 0,
        'category': ''
    })

    for url, bug in bug_data.items():
        if url == 'metadata':
            continue

        project = extract_project_name(url)
        profiles[project]['total_bugs'] += 1
        profiles[project]['category'] = get_project_category(project)

        # 状态分布
        status = bug.get('status', 'unknown')
        profiles[project]['status_distribution'][status] += 1

        # 置信度
        confidence = bug.get('confidence_for_bug_related', 0)
        profiles[project]['confidence_scores'].append(confidence)

        # 根因数量
        if 'root_causes' in bug and bug['root_causes']:
            profiles[project]['root_causes_count'] += 1

    # 计算汇总统计
    for project, profile in profiles.items():
        # 修复率
        fixed = profile['status_distribution'].get('fixed', 0)
        total = profile['total_bugs']
        profile['fix_rate'] = fixed / total if total > 0 else 0

        # 平均置信度
        profile['avg_confidence'] = np.mean(profile['confidence_scores']) if profile['confidence_scores'] else 0

        # 根因覆盖率
        profile['root_cause_coverage'] = profile['root_causes_count'] / total if total > 0 else 0

    return dict(profiles)

def analyze_project_symptoms(bug_data: Dict, symptom_data: Dict) -> Dict:
    """分析各项目的症状分布"""
    project_symptoms = defaultdict(Counter)

    # 如果有详细的症状数据，使用它
    if symptom_data and 'symptom_details' in symptom_data:
        detailed_symptoms = symptom_data['symptom_details']
        for url, symptoms in detailed_symptoms.items():
            project = extract_project_name(url)
            for symptom in symptoms:
                project_symptoms[project][symptom] += 1
    else:
        # 从bug数据中推断症状
        for url, bug in bug_data.items():
            if url == 'metadata':
                continue

            project = extract_project_name(url)
            title_desc = (bug.get('title', '') + ' ' + bug.get('description', '')).lower()

            # 简单的症状推断
            if 'crash' in title_desc or 'error' in title_desc:
                project_symptoms[project]['Runtime Crash or Error'] += 1
            elif 'memory' in title_desc:
                project_symptoms[project]['Performance/Memory Issue'] += 1
            elif 'build' in title_desc or 'compile' in title_desc:
                project_symptoms[project]['Build/Compilation Error'] += 1
            else:
                project_symptoms[project]['Other'] += 1

    return dict(project_symptoms)

def calculate_project_strengths_weaknesses(profiles: Dict, symptoms: Dict) -> Dict:
    """计算各项目的强弱项"""
    analysis = {}

    # 计算基准值（所有项目的平均值）
    all_projects = list(profiles.keys())
    avg_fix_rate = np.mean([p['fix_rate'] for p in profiles.values()])
    avg_confidence = np.mean([p['avg_confidence'] for p in profiles.values()])
    avg_root_cause_coverage = np.mean([p['root_cause_coverage'] for p in profiles.values()])

    for project, profile in profiles.items():
        analysis[project] = {
            'strengths': [],
            'weaknesses': [],
            'category': profile['category'],
            'metrics': {
                'fix_rate_vs_avg': profile['fix_rate'] - avg_fix_rate,
                'confidence_vs_avg': profile['avg_confidence'] - avg_confidence,
                'root_cause_vs_avg': profile['root_cause_coverage'] - avg_root_cause_coverage
            }
        }

        # 修复率强弱分析
        if profile['fix_rate'] > avg_fix_rate + 0.1:
            analysis[project]['strengths'].append('修复率高于平均水平')
        elif profile['fix_rate'] < avg_fix_rate - 0.1:
            analysis[project]['weaknesses'].append('修复率低于平均水平')

        # 置信度强弱分析
        if profile['avg_confidence'] > avg_confidence + 0.05:
            analysis[project]['strengths'].append('Bug识别准确率高')
        elif profile['avg_confidence'] < avg_confidence - 0.05:
            analysis[project]['weaknesses'].append('Bug识别准确率待提高')

        # 根因分析覆盖率
        if profile['root_cause_coverage'] > avg_root_cause_coverage + 0.1:
            analysis[project]['strengths'].append('根因分析完善')
        elif profile['root_cause_coverage'] < avg_root_cause_coverage - 0.1:
            analysis[project]['weaknesses'].append('根因分析覆盖不足')

        # 症状分布特殊性分析
        if project in symptoms:
            project_symptom_dist = symptoms[project]
            total_bugs = sum(project_symptom_dist.values())

            if total_bugs > 0:
                # 检查是否某些症状特别突出
                for symptom, count in project_symptom_dist.items():
                    percentage = count / total_bugs
                    if percentage > 0.3:  # 某个症状超过30%
                        analysis[project]['weaknesses'].append(f'{symptom}问题突出 ({percentage:.1%})')

    return analysis

def analyze_category_patterns(profiles: Dict, symptoms: Dict) -> Dict:
    """分析不同类别项目的模式"""
    categories = defaultdict(lambda: {
        'projects': [],
        'avg_fix_rate': 0,
        'avg_confidence': 0,
        'total_bugs': 0,
        'common_symptoms': Counter()
    })

    # 按类别分组
    for project, profile in profiles.items():
        category = profile['category']
        categories[category]['projects'].append(project)
        categories[category]['total_bugs'] += profile['total_bugs']

    # 计算类别平均值
    for category, cat_data in categories.items():
        if cat_data['projects']:
            cat_profiles = [profiles[p] for p in cat_data['projects']]
            cat_data['avg_fix_rate'] = np.mean([p['fix_rate'] for p in cat_profiles])
            cat_data['avg_confidence'] = np.mean([p['avg_confidence'] for p in cat_profiles])

            # 合并症状数据
            for project in cat_data['projects']:
                if project in symptoms:
                    for symptom, count in symptoms[project].items():
                        cat_data['common_symptoms'][symptom] += count

    return dict(categories)

def print_cross_project_comparison(profiles: Dict, symptoms: Dict, strengths_weaknesses: Dict, categories: Dict):
    """打印跨项目比较结果"""
    print("=== 跨项目比较分析 ===\n")

    print("[PROJECTS] 项目概览:")
    print("<15")
    print("-" * 75)

    sorted_projects = sorted(profiles.items(), key=lambda x: x[1]['total_bugs'], reverse=True)
    for project, profile in sorted_projects:
        fix_rate = profile['fix_rate']
        confidence = profile['avg_confidence']
        root_cause_cov = profile['root_cause_coverage']
        category = profile['category']

        print("<15"
              "<12"
              "<8.1%"
              "<8.2f"
              "<8.1%")

    print(f"\n[CATEGORIES] 项目类别分析:")
    for category, cat_data in categories.items():
        if cat_data['projects']:
            print(f"\n{category} ({len(cat_data['projects'])}个项目):")
            print(f"  总bug数: {cat_data['total_bugs']}")
            print(f"  平均修复率: {cat_data['avg_fix_rate']:.1%}")
            print(f"  平均置信度: {cat_data['avg_confidence']:.3f}")

            # 最常见症状
            if cat_data['common_symptoms']:
                top_symptom = cat_data['common_symptoms'].most_common(1)[0]
                print(f"  最常见问题: {top_symptom[0]} ({top_symptom[1]}次)")

    print(f"\n[STRENGTHS_WEAKNESSES] 各项目强弱项分析:")
    for project, analysis in strengths_weaknesses.items():
        print(f"\n{project} ({analysis['category']}):")

        if analysis['strengths']:
            print("  优势:")
            for strength in analysis['strengths']:
                print(f"    + {strength}")

        if analysis['weaknesses']:
            print("  劣势:")
            for weakness in analysis['weaknesses']:
                print(f"    - {weakness}")

        if not analysis['strengths'] and not analysis['weaknesses']:
            print("  表现均衡")

def print_competition_insights(profiles: Dict, categories: Dict):
    """打印竞争洞察"""
    print("\n=== [INSIGHTS] 竞争格局洞察 ===\n")

    # 项目规模排名
    scale_ranking = sorted(profiles.items(), key=lambda x: x[1]['total_bugs'], reverse=True)
    print("[1] 项目规模排名:")
    for i, (project, profile) in enumerate(scale_ranking[:3], 1):
        print(f"   {i}. {project}: {profile['total_bugs']}个bug")

    # 修复效率排名
    fix_ranking = sorted(profiles.items(), key=lambda x: x[1]['fix_rate'], reverse=True)
    print(f"\n[2] 修复效率Top 3:")
    for i, (project, profile) in enumerate(fix_ranking[:3], 1):
        print(f"   {i}. {project}: {profile['fix_rate']:.1%}修复率")

    # 类别对比
    print(f"\n[3] 类别对比:")
    category_comparison = []
    for category, cat_data in categories.items():
        if cat_data['projects']:
            category_comparison.append((category, cat_data['avg_fix_rate'], len(cat_data['projects'])))

    category_comparison.sort(key=lambda x: x[1], reverse=True)
    for category, avg_fix_rate, project_count in category_comparison:
        print(f"   {category}: {avg_fix_rate:.1%}平均修复率 ({project_count}个项目)")

    # 发现领先者和落后者
    best_performer = max(profiles.items(), key=lambda x: x[1]['fix_rate'])
    worst_performer = min(profiles.items(), key=lambda x: x[1]['fix_rate'])

    print(f"\n[4] 性能对比:")
    print(f"   最佳表现: {best_performer[0]} ({best_performer[1]['fix_rate']:.1%}修复率)")
    print(f"   待改进: {worst_performer[0]} ({worst_performer[1]['fix_rate']:.1%}修复率)")

def main():
    """主分析函数"""
    print("开始进行跨项目比较分析...")

    # 加载数据
    bug_data = load_json_file('data/final_bug_results_with_root_cause_completed.json')
    symptom_data = load_json_file('data/bug_symptoms_20250816_175653.json')

    if not bug_data:
        print("无法加载bug数据文件")
        return

    # 分析项目特征
    profiles = analyze_project_profiles(bug_data)

    # 分析症状分布
    symptoms = analyze_project_symptoms(bug_data, symptom_data)

    # 计算强弱项
    strengths_weaknesses = calculate_project_strengths_weaknesses(profiles, symptoms)

    # 分析类别模式
    categories = analyze_category_patterns(profiles, symptoms)

    # 打印分析结果
    print_cross_project_comparison(profiles, symptoms, strengths_weaknesses, categories)
    print_competition_insights(profiles, categories)

    print("\n=== 跨项目比较分析完成 ===")

if __name__ == "__main__":
    main()
