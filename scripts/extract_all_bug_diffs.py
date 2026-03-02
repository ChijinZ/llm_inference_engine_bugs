#!/usr/bin/env python3
"""
提取所有8,847个bug的diff内容
基于filtered_bugs_chart_criteria.json，为每个bug添加diff字段
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, Any, Optional
from common import GitHubAPIClient
from urllib.parse import urlparse
import time

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/extract_all_diffs.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def parse_pr_url(url: str) -> Optional[tuple]:
    """
    从GitHub URL解析PR信息
    返回: (owner, repo, pr_number) 或 None
    """
    try:
        parsed = urlparse(url)
        if parsed.hostname != 'github.com':
            return None
        
        path_parts = parsed.path.strip('/').split('/')
        if len(path_parts) >= 4 and path_parts[2] in ['pull', 'issues']:
            owner = path_parts[0]
            repo = path_parts[1]
            pr_number = path_parts[3]
            return (owner, repo, pr_number)
    except Exception as e:
        logger.debug(f"Failed to parse URL {url}: {e}")
    return None


def get_diff_content(github_client: GitHubAPIClient, url: str) -> Optional[str]:
    """
    获取PR的diff内容
    """
    try:
        # 使用GitHubAPIClient的方法获取diff
        diff_content = github_client.get_pull_request_diff(url)
        if diff_content:
            return diff_content
    except Exception as e:
        logger.debug(f"Failed to get diff for {url}: {e}")
    return None


def load_existing_diffs() -> Dict[str, str]:
    """
    加载已有的diff数据
    从bug_diffs.json和missing_bug_diffs.json中合并
    """
    all_diffs = {}
    
    # 加载bug_diffs.json
    bug_diffs_file = Path("data/bug_diffs.json")
    if bug_diffs_file.exists():
        try:
            with open(bug_diffs_file, 'r', encoding='utf-8') as f:
                bug_diffs = json.load(f)
            all_diffs.update(bug_diffs)
            logger.info(f"从bug_diffs.json加载了 {len(bug_diffs):,} 条diff")
        except Exception as e:
            logger.warning(f"加载bug_diffs.json失败: {e}")
    
    # 加载missing_bug_diffs.json
    missing_diffs_file = Path("data/missing_bug_diffs.json")
    if missing_diffs_file.exists():
        try:
            with open(missing_diffs_file, 'r', encoding='utf-8') as f:
                missing_diffs = json.load(f)
            all_diffs.update(missing_diffs)
            logger.info(f"从missing_bug_diffs.json加载了 {len(missing_diffs):,} 条diff")
        except Exception as e:
            logger.warning(f"加载missing_bug_diffs.json失败: {e}")
    
    logger.info(f"总共加载了 {len(all_diffs):,} 条已有的diff")
    return all_diffs


def extract_all_diffs(input_file: str, output_file: str, fetch_missing: bool = False):
    """
    提取所有bug的diff内容
    
    Args:
        input_file: 输入的filtered_bugs_chart_criteria.json文件
        output_file: 输出的JSON文件路径
        fetch_missing: 是否从GitHub API获取缺失的diff
    """
    logger.info("=" * 80)
    logger.info("开始提取所有bug的diff内容")
    logger.info("=" * 80)
    
    # 加载输入数据
    logger.info(f"正在加载 {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        input_data = json.load(f)
    
    bugs = input_data.get('bugs', {})
    logger.info(f"加载了 {len(bugs):,} 个bug记录")
    
    # 加载已有的diff
    existing_diffs = load_existing_diffs()
    
    # 初始化GitHub客户端（如果需要获取缺失的diff）
    github_client = None
    if fetch_missing:
        github_client = GitHubAPIClient()
        logger.info("已初始化GitHub API客户端，将尝试获取缺失的diff")
    
    # 处理每个bug，添加diff字段
    output_bugs = {}
    stats = {
        'total': len(bugs),
        'has_existing_diff': 0,
        'fetched_new_diff': 0,
        'no_diff_available': 0,
        'fetch_failed': 0
    }
    
    logger.info("\n正在处理bug数据...")
    
    for idx, (url, bug_info) in enumerate(bugs.items(), 1):
        if idx % 100 == 0:
            logger.info(f"处理进度: {idx}/{len(bugs)} ({idx/len(bugs)*100:.1f}%)")
        
        # 复制bug信息
        bug_with_diff = bug_info.copy()
        
        # 检查是否已有diff
        if url in existing_diffs:
            bug_with_diff['diff'] = existing_diffs[url]
            stats['has_existing_diff'] += 1
        elif fetch_missing and github_client:
            # 尝试从GitHub API获取
            logger.debug(f"尝试获取 {url} 的diff...")
            diff_content = get_diff_content(github_client, url)
            if diff_content:
                bug_with_diff['diff'] = diff_content
                stats['fetched_new_diff'] += 1
                # 添加到existing_diffs以便后续使用
                existing_diffs[url] = diff_content
            else:
                bug_with_diff['diff'] = None
                stats['fetch_failed'] += 1
        else:
            bug_with_diff['diff'] = None
            stats['no_diff_available'] += 1
        
        output_bugs[url] = bug_with_diff
    
    # 创建输出数据结构
    output_data = {
        'metadata': {
            'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'description': 'All bugs from filtered_bugs_chart_criteria.json with diff content added',
            'source_file': input_file,
            'total_bugs': len(bugs),
            'statistics': stats
        },
        'bugs': output_bugs
    }
    
    # 保存输出文件
    logger.info(f"\n正在保存到 {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    # 打印统计信息
    logger.info("\n" + "=" * 80)
    logger.info("提取完成统计")
    logger.info("=" * 80)
    logger.info(f"总bug数: {stats['total']:,}")
    logger.info(f"已有diff: {stats['has_existing_diff']:,} ({stats['has_existing_diff']/stats['total']*100:.1f}%)")
    if fetch_missing:
        logger.info(f"新获取diff: {stats['fetched_new_diff']:,}")
        logger.info(f"获取失败: {stats['fetch_failed']:,}")
    logger.info(f"无diff可用: {stats['no_diff_available']:,} ({stats['no_diff_available']/stats['total']*100:.1f}%)")
    logger.info(f"有diff的bug: {stats['has_existing_diff'] + stats['fetched_new_diff']:,} ({(stats['has_existing_diff'] + stats['fetched_new_diff'])/stats['total']*100:.1f}%)")
    
    logger.info(f"\n输出文件已保存: {output_file}")
    file_size = Path(output_file).stat().st_size / 1024 / 1024
    logger.info(f"文件大小: {file_size:.2f} MB")
    
    return output_data


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='提取所有bug的diff内容')
    parser.add_argument('--input', default='data/filtered_bugs_chart_criteria.json',
                       help='输入文件路径')
    parser.add_argument('--output', default='data/filtered_bugs_with_diffs.json',
                       help='输出文件路径')
    parser.add_argument('--fetch-missing', action='store_true',
                       help='是否从GitHub API获取缺失的diff（需要GITHUB_TOKEN）')
    
    args = parser.parse_args()
    
    extract_all_diffs(args.input, args.output, args.fetch_missing)


if __name__ == "__main__":
    main()



