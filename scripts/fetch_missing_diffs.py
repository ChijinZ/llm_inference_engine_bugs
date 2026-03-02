#!/usr/bin/env python3
"""
尝试从GitHub获取缺失的42个bug的diff内容
"""

import json
import logging
from pathlib import Path
from common import GitHubAPIClient
from urllib.parse import urlparse
import time

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/fetch_missing_diffs.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def identify_missing_diffs(input_file: str):
    """识别缺失diff的bug"""
    logger.info("正在加载数据文件...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    bugs = data.get('bugs', {})
    logger.info(f"总bug数: {len(bugs):,}")
    
    # 找出没有diff的bug
    missing_diffs = []
    for url, bug_info in bugs.items():
        diff = bug_info.get('diff')
        if not diff or diff is None:
            missing_diffs.append((url, bug_info))
    
    logger.info(f"缺失diff的bug数: {len(missing_diffs):,}")
    return missing_diffs, bugs


def analyze_missing_reasons(missing_diffs):
    """分析缺失diff的原因"""
    logger.info("\n分析缺失diff的原因...")
    
    reasons = {
        'is_issue_not_pr': 0,
        'pr_urls': 0,
        'other': 0
    }
    
    issue_urls = []
    pr_urls = []
    
    for url, bug_info in missing_diffs:
        if '/issues/' in url:
            reasons['is_issue_not_pr'] += 1
            issue_urls.append((url, bug_info))
        elif '/pull/' in url:
            reasons['pr_urls'] += 1
            pr_urls.append((url, bug_info))
        else:
            reasons['other'] += 1
    
    logger.info(f"  是Issue（不是PR）: {reasons['is_issue_not_pr']} 个")
    logger.info(f"  是PR URL: {reasons['pr_urls']} 个")
    logger.info(f"  其他格式: {reasons['other']} 个")
    
    return issue_urls, pr_urls


def get_issue_related_pr(github_client: GitHubAPIClient, issue_url: str):
    """
    尝试从Issue获取关联的PR
    """
    try:
        parsed = urlparse(issue_url)
        path_parts = parsed.path.strip('/').split('/')
        if len(path_parts) >= 4:
            owner = path_parts[0]
            repo = path_parts[1]
            issue_number = path_parts[3]
            
            # 获取issue信息
            api_url = f"https://api.github.com/repos/{owner}/{repo}/issues/{issue_number}"
            response = github_client.api_get(api_url)
            
            if response and response.status_code == 200:
                issue_data = response.json()
                
                # 检查是否有关联的PR
                if 'pull_request' in issue_data and issue_data['pull_request']:
                    pr_url = issue_data['pull_request']['html_url']
                    return pr_url
                
                # 检查issue body中是否有PR链接
                body = issue_data.get('body', '')
                if body:
                    # 查找PR链接
                    import re
                    pr_pattern = r'https://github\.com/[^/]+/[^/]+/pull/\d+'
                    matches = re.findall(pr_pattern, body)
                    if matches:
                        return matches[0]  # 返回第一个找到的PR链接
    except Exception as e:
        logger.debug(f"获取Issue关联PR失败 {issue_url}: {e}")
    
    return None


def fetch_missing_diffs(missing_diffs, output_file: str):
    """尝试从GitHub获取缺失的diff"""
    logger.info("\n" + "=" * 80)
    logger.info("开始尝试获取缺失的diff")
    logger.info("=" * 80)
    
    github_client = GitHubAPIClient()
    
    # 分析缺失原因
    issue_urls, pr_urls = analyze_missing_reasons(missing_diffs)
    
    fetched_diffs = {}
    stats = {
        'total_missing': len(missing_diffs),
        'issues': len(issue_urls),
        'prs': len(pr_urls),
        'fetched_from_pr': 0,
        'fetched_from_issue': 0,
        'failed': 0
    }
    
    # 先处理PR URLs
    logger.info(f"\n处理 {len(pr_urls)} 个PR URLs...")
    for url, bug_info in pr_urls:
        try:
            logger.info(f"尝试获取PR diff: {url}")
            diff_content = github_client.get_pull_request_diff(url)
            if diff_content and len(diff_content.strip()) > 0:
                fetched_diffs[url] = diff_content
                stats['fetched_from_pr'] += 1
                logger.info(f"  成功获取diff ({len(diff_content)} 字符)")
            else:
                stats['failed'] += 1
                logger.warning(f"  无法获取diff内容")
        except Exception as e:
            stats['failed'] += 1
            logger.warning(f"  获取失败: {e}")
        
        # 速率限制
        time.sleep(0.1)
    
    # 处理Issue URLs - 尝试找到关联的PR
    logger.info(f"\n处理 {len(issue_urls)} 个Issue URLs...")
    for url, bug_info in issue_urls:
        try:
            logger.info(f"尝试从Issue获取关联PR: {url}")
            pr_url = get_issue_related_pr(github_client, url)
            
            if pr_url:
                logger.info(f"  找到关联PR: {pr_url}")
                try:
                    diff_content = github_client.get_pull_request_diff(pr_url)
                    if diff_content and len(diff_content.strip()) > 0:
                        fetched_diffs[url] = diff_content
                        stats['fetched_from_issue'] += 1
                        logger.info(f"  成功获取diff ({len(diff_content)} 字符)")
                    else:
                        stats['failed'] += 1
                        logger.warning(f"  无法获取diff内容")
                except Exception as e:
                    stats['failed'] += 1
                    logger.warning(f"  获取PR diff失败: {e}")
            else:
                stats['failed'] += 1
                logger.warning(f"  未找到关联的PR")
        except Exception as e:
            stats['failed'] += 1
            logger.warning(f"  处理Issue失败: {e}")
        
        # 速率限制
        time.sleep(0.1)
    
    # 保存结果
    if fetched_diffs:
        logger.info(f"\n成功获取了 {len(fetched_diffs)} 个diff")
        logger.info(f"保存到: {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(fetched_diffs, f, ensure_ascii=False, indent=2)
    else:
        logger.warning("未能获取任何新的diff")
    
    # 打印统计
    logger.info("\n" + "=" * 80)
    logger.info("获取结果统计")
    logger.info("=" * 80)
    logger.info(f"总缺失数: {stats['total_missing']}")
    logger.info(f"  - Issues: {stats['issues']}")
    logger.info(f"  - PRs: {stats['prs']}")
    logger.info(f"成功获取:")
    logger.info(f"  - 从PR直接获取: {stats['fetched_from_pr']}")
    logger.info(f"  - 从Issue关联PR获取: {stats['fetched_from_issue']}")
    logger.info(f"失败: {stats['failed']}")
    
    return fetched_diffs


def update_main_file(main_file: str, fetched_diffs: dict):
    """更新主文件，添加新获取的diff"""
    logger.info(f"\n正在更新主文件 {main_file}...")
    
    with open(main_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    bugs = data.get('bugs', {})
    updated_count = 0
    
    for url, diff_content in fetched_diffs.items():
        if url in bugs:
            bugs[url]['diff'] = diff_content
            updated_count += 1
    
    # 更新统计
    if 'metadata' in data:
        total_bugs = len(bugs)
        bugs_with_diff = sum(1 for b in bugs.values() if b.get('diff'))
        data['metadata']['statistics']['has_existing_diff'] = bugs_with_diff
        data['metadata']['statistics']['no_diff_available'] = total_bugs - bugs_with_diff
    
    # 保存更新后的文件
    with open(main_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    logger.info(f"已更新 {updated_count} 个bug的diff")
    logger.info(f"现在有diff的bug: {sum(1 for b in bugs.values() if b.get('diff')):,} 个")


def main():
    """主函数"""
    input_file = "data/filtered_bugs_with_diffs.json"
    output_file = "data/missing_diffs_fetched.json"
    
    # 识别缺失的diff
    missing_diffs, all_bugs = identify_missing_diffs(input_file)
    
    if not missing_diffs:
        logger.info("所有bug都有diff，无需获取")
        return
    
    # 打印缺失的bug列表
    logger.info("\n缺失diff的bug列表:")
    for url, bug_info in missing_diffs[:10]:  # 只显示前10个
        logger.info(f"  {url}")
    if len(missing_diffs) > 10:
        logger.info(f"  ... 还有 {len(missing_diffs) - 10} 个")
    
    # 尝试获取缺失的diff
    fetched_diffs = fetch_missing_diffs(missing_diffs, output_file)
    
    # 更新主文件
    if fetched_diffs:
        update_main_file(input_file, fetched_diffs)
    
    logger.info("\n处理完成！")


if __name__ == "__main__":
    main()


