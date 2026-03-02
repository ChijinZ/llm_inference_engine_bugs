#!/usr/bin/env python3
"""
对比bug_diffs.json和missing_bug_diffs.json的筛选条件差异
"""

import json
from pathlib import Path

def main():
    print("=" * 80)
    print("Diff文件对比分析")
    print("=" * 80)
    
    # 加载数据
    bug_diffs_file = Path("data/bug_diffs.json")
    missing_diffs_file = Path("data/missing_bug_diffs.json")
    filtered_bugs_file = Path("data/filtered_bugs_chart_criteria.json")
    
    print("\n正在加载文件...")
    
    # 加载bug_diffs.json
    if bug_diffs_file.exists():
        with open(bug_diffs_file, 'r', encoding='utf-8') as f:
            bug_diffs = json.load(f)
        print(f"bug_diffs.json: {len(bug_diffs):,} 条记录")
    else:
        print("bug_diffs.json 不存在")
        bug_diffs = {}
    
    # 加载missing_bug_diffs.json
    if missing_diffs_file.exists():
        with open(missing_diffs_file, 'r', encoding='utf-8') as f:
            missing_diffs = json.load(f)
        print(f"missing_bug_diffs.json: {len(missing_diffs):,} 条记录")
    else:
        print("missing_bug_diffs.json 不存在")
        missing_diffs = {}
    
    # 加载filtered_bugs_chart_criteria.json（8,847个bug）
    if filtered_bugs_file.exists():
        with open(filtered_bugs_file, 'r', encoding='utf-8') as f:
            filtered_data = json.load(f)
        filtered_bugs = filtered_data.get('bugs', {})
        print(f"filtered_bugs_chart_criteria.json: {len(filtered_bugs):,} 条记录")
    else:
        print("filtered_bugs_chart_criteria.json 不存在")
        filtered_bugs = {}
    
    print("\n" + "=" * 80)
    print("文件说明")
    print("=" * 80)
    
    print("""
1. bug_diffs.json:
   - 由 analyze_root_cause.py 生成
   - 筛选条件: status == "fixed" AND pr_status == "Merged"
   - 包含: 已修复且已合并的bug的代码diff内容
   - 记录数: {:,}

2. missing_bug_diffs.json:
   - 由 complete_missing_analysis.py 生成
   - 筛选条件: status == "fixed" AND pr_status == "Merged" 
              AND (没有root_causes OR diff内容>5000字符)
   - 包含: 缺失根因分析的bug的代码diff内容
   - 记录数: {:,}

3. filtered_bugs_chart_criteria.json:
   - 由 export_filtered_bugs.py 生成
   - 筛选条件: is_bug_related == True 
              AND status == "fixed" 
              AND pr_status == "Merged"
              AND symptom != "Feature Request"
   - 包含: 所有满足图表统计条件的bug（完整数据）
   - 记录数: {:,}
""".format(len(bug_diffs), len(missing_diffs), len(filtered_bugs)))
    
    # 检查重叠
    print("\n" + "=" * 80)
    print("文件关系分析")
    print("=" * 80)
    
    bug_diffs_urls = set(bug_diffs.keys())
    missing_diffs_urls = set(missing_diffs.keys())
    filtered_bugs_urls = set(filtered_bugs.keys())
    
    print(f"\nURL重叠情况:")
    print(f"  bug_diffs 和 missing_diffs 重叠: {len(bug_diffs_urls & missing_diffs_urls)} 个")
    print(f"  bug_diffs 和 filtered_bugs 重叠: {len(bug_diffs_urls & filtered_bugs_urls)} 个")
    print(f"  missing_diffs 和 filtered_bugs 重叠: {len(missing_diffs_urls & filtered_bugs_urls)} 个")
    
    # 检查filtered_bugs中有多少没有diff
    no_diff_in_bug_diffs = filtered_bugs_urls - bug_diffs_urls
    no_diff_in_missing = filtered_bugs_urls - missing_diffs_urls
    no_diff_at_all = filtered_bugs_urls - bug_diffs_urls - missing_diffs_urls
    
    print(f"\nfiltered_bugs (8,847个) 中:")
    print(f"  在bug_diffs.json中: {len(bug_diffs_urls & filtered_bugs_urls)} 个")
    print(f"  在missing_bug_diffs.json中: {len(missing_diffs_urls & filtered_bugs_urls)} 个")
    print(f"  两个文件中都没有: {len(no_diff_at_all)} 个")
    print(f"  总计有diff: {len((bug_diffs_urls | missing_diffs_urls) & filtered_bugs_urls)} 个")
    
    # 分析原因
    print("\n" + "=" * 80)
    print("为什么missing_bug_diffs.json只有3,000多条？")
    print("=" * 80)
    
    print("""
原因分析:

1. missing_bug_diffs.json 只包含"缺失根因分析"的bug:
   - 这些是 complete_missing_analysis.py 识别出的需要补充分析的bug
   - 不包括已经分析过的bug

2. bug_diffs.json 包含所有已分析的bug:
   - 由 analyze_root_cause.py 生成
   - 包含所有 status="fixed" AND pr_status="Merged" 的bug的diff

3. 两个文件的关系:
   - bug_diffs.json: 第一次分析时生成（9,211条）
   - missing_bug_diffs.json: 补充分析时生成（3,011条）
   - 可能有重叠，因为有些bug需要重新分析（diff>5000字符）

4. 为什么不是8,847条？
   - 不是所有bug都能获取到PR diff（可能PR已删除、权限问题等）
   - 不是所有bug都需要根因分析（有些可能没有有效的diff内容）
   - missing_bug_diffs.json 只包含"缺失"的部分，不包括已分析的

5. 如果要获取所有8,847个bug的diff:
   - 需要从 filtered_bugs_chart_criteria.json 中的每个bug URL获取
   - 可能需要运行 analyze_root_cause.py 或 complete_missing_analysis.py
   - 或者创建一个新的脚本来提取所有bug的diff
""")
    
    print("\n" + "=" * 80)
    print("建议")
    print("=" * 80)
    print("""
如果你需要所有8,847个bug的代码diff，可以：
1. 检查 filtered_bugs_chart_criteria.json 中哪些bug缺少diff
2. 创建一个新脚本从GitHub API获取这些bug的PR diff
3. 或者运行 analyze_root_cause.py 来补充缺失的diff
""")

if __name__ == "__main__":
    main()



