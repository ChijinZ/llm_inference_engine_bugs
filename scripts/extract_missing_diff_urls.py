#!/usr/bin/env python3
"""
提取缺失diff的42个bug链接
"""

import json
from pathlib import Path

def main():
    input_file = Path("data/filtered_bugs_with_diffs.json")
    
    print("正在加载数据文件...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    bugs = data.get('bugs', {})
    print(f"总bug数: {len(bugs):,}")
    
    # 找出没有diff的bug
    missing_diffs = []
    for url, bug_info in bugs.items():
        diff = bug_info.get('diff')
        if not diff or diff is None:
            missing_diffs.append({
                'url': url,
                'title': bug_info.get('title', 'N/A'),
                'project': url.split('github.com/')[1].split('/')[0] + '/' + url.split('github.com/')[1].split('/')[1] if 'github.com/' in url else 'Unknown',
                'status': bug_info.get('status', 'N/A'),
                'pr_status': bug_info.get('pr_status', 'N/A')
            })
    
    print(f"\n缺失diff的bug数: {len(missing_diffs):,}")
    
    # 保存到JSON文件
    output_json = Path("data/missing_diff_urls.json")
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump({
            'total': len(missing_diffs),
            'bugs': missing_diffs
        }, f, ensure_ascii=False, indent=2)
    
    print(f"已保存到: {output_json}")
    
    # 保存到文本文件（纯URL列表）
    output_txt = Path("data/missing_diff_urls.txt")
    with open(output_txt, 'w', encoding='utf-8') as f:
        f.write("缺失diff的bug链接列表\n")
        f.write("=" * 80 + "\n\n")
        for i, bug in enumerate(missing_diffs, 1):
            f.write(f"{i}. {bug['url']}\n")
            f.write(f"   标题: {bug['title']}\n")
            f.write(f"   项目: {bug['project']}\n")
            f.write(f"   状态: {bug['status']} / {bug['pr_status']}\n\n")
    
    print(f"已保存到: {output_txt}")
    
    # 保存纯URL列表（方便复制）
    output_urls_only = Path("data/missing_diff_urls_only.txt")
    with open(output_urls_only, 'w', encoding='utf-8') as f:
        for bug in missing_diffs:
            f.write(f"{bug['url']}\n")
    
    print(f"纯URL列表已保存到: {output_urls_only}")
    
    # 打印到控制台
    print("\n" + "=" * 80)
    print("缺失diff的bug链接列表:")
    print("=" * 80)
    for i, bug in enumerate(missing_diffs, 1):
        print(f"\n{i}. {bug['url']}")
        print(f"   标题: {bug['title']}")
        print(f"   项目: {bug['project']}")
        print(f"   状态: {bug['status']} / {bug['pr_status']}")
    
    print("\n" + "=" * 80)
    print("所有链接已保存到以下文件:")
    print(f"  - {output_json} (JSON格式，包含详细信息)")
    print(f"  - {output_txt} (文本格式，包含详细信息)")
    print(f"  - {output_urls_only} (纯URL列表，方便复制)")
    print("=" * 80)

if __name__ == "__main__":
    main()


