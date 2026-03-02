#!/usr/bin/env python3
"""
重新划分变更规模数据集 (Change Size Reclassification)
划分区间: <=10, 11-30, 31-70, 71-150, 151-310, 311-600, >600
"""

import json
import re
from pathlib import Path
from collections import Counter, defaultdict

def get_line_counts(diff_content):
    if not diff_content or diff_content == "no_diff_available":
        return None
    
    # 统计行数 (排除 --- 和 +++ 行)
    added = len(re.findall(r'^\+(?!\+{3})(.*)', diff_content, re.MULTILINE))
    removed = len(re.findall(r'^\-(?!\-{3})(.*)', diff_content, re.MULTILINE))
    return added + removed

def classify_size(total_lines):
    if total_lines <= 10:
        return "1. ≤10 lines"
    elif total_lines <= 30:
        return "2. 11-30 lines"
    elif total_lines <= 70:
        return "3. 31-70 lines"
    elif total_lines <= 150:
        return "4. 71-150 lines"
    elif total_lines <= 310:
        return "5. 151-310 lines"
    elif total_lines <= 600:
        return "6. 311-600 lines"
    else:
        return "7. >600 lines"

def main():
    import sys
    if sys.platform == 'win32':
        import codecs
        sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
        sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

    input_file = Path("data/filtered_bugs_with_diffs.json")
    output_file = Path("data/change_size_reclassified.json")
    
    if not input_file.exists():
        print(f"错误: 找不到输入文件 {input_file}")
        return

    print(f"正在读取 {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    bugs = data.get('bugs', {})
    stats = Counter()
    results = defaultdict(list)
    
    print("正在处理数据并重新分类...")
    for url, bug_info in bugs.items():
        diff = bug_info.get('diff')
        total_lines = get_line_counts(diff)
        
        if total_lines is not None:
            category = classify_size(total_lines)
            stats[category] += 1
            # 记录基础信息，方便后续分析
            results[category].append({
                'url': url,
                'total_lines': total_lines,
                'project': url.split('github.com/')[1].split('/')[0] if 'github.com/' in url else 'unknown',
                'symptom': bug_info.get('symptom', 'unknown')
            })

    # 打印结果
    print("\n" + "="*40)
    print("重新划分后的变更规模分布:")
    print("="*40)
    total_valid = sum(stats.values())
    for cat in sorted(stats.keys()):
        count = stats[cat]
        percentage = (count / total_valid) * 100
        print(f"{cat:20s}: {count:5d} ({percentage:5.1f}%)")
    
    # 保存详细数据集
    output_data = {
        'distribution': dict(stats),
        'total_bugs_with_diff': total_valid,
        'detailed_data': dict(results)
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ 重新划分的数据集已保存到: {output_file}")

if __name__ == "__main__":
    main()

