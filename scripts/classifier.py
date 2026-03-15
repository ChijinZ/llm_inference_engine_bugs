#!/usr/bin/env python3
"""
Script to classify bug symptoms using OpenAI GPT analysis

This script:
1. Reads final_bug_results_with_root_cause_completed.json
2. Filters bugs with status="fixed" and pr_status="Merged"
3. Uses OpenAI GPT-5-nano to classify each bug into predefined symptom categories
4. Preserves all other bug data and adds symptom field
5. Saves results in JSON format

Usage:
    python classifier.py
    python classifier.py --clear-cache
    python classifier.py --help

Requirements:
    - OPENAI_API_KEY environment variable
    - .env file with OPENAI_API_KEY (optional)

Output:
    - final_bug_results_with_root_cause_completed_symptom_new_gpt.json
    - data/classifier_classification.log
"""

import argparse
import json
import logging
import os
import pickle
import sys
import time
from typing import Dict, Any, List, Optional

# Load .env file if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from openai import OpenAI

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/classifier_classification.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Predefined symptom categories (order reflects priority: Security first, Feature Request last)
PRE_CALCULATED_SYMPTOMS = [
    "Security vulnerability",
    "Runtime Crash",
    "Incorrect/Inaccuracy Output",
    "Build/Compilation Error",
    "Model Loading Error",
    "Hardware/Backend Compatibility Issue",
    "Performance/Memory Issue",
    "Distributed Parallelism/Sharding Bug",
    "API/argument parsing Error",
    "Feature Request"
]

# System prompt: category definitions and priority rules (from symptom_classification_explanation.md)
SYSTEM_PROMPT = """You are an expert software bug analyst specializing in categorizing software defects and issues. Your task is to classify bugs into predefined symptom categories based on their technical characteristics.

CATEGORY DEFINITIONS (strict boundaries; exclusion rules override):
1. Security vulnerability: Security implications (injection, data leakage, exploitable flaws). Overrides others when security risk exists.
2. Runtime Crash: Abnormal termination after execution started (segfault, core dump, assertion failure, SIGABRT, fatal CUDA errors). Excludes: build/load failures, OOM→Performance/Memory.
3. Incorrect/Inaccuracy Output: [LOWEST PRIORITY—use only when NO other category fits] Strict scope: wrong MODEL INFERENCE output only. Must satisfy ALL: (a) program completes without crash; (b) "results" = logits/tokens/decoded text produced by inference; (c) NOT config parsing, override validation, CLI handling, or internal API return values. In-scope: wrong logits, wrong token IDs, wrong decoded strings, token string misnames (e.g. special tokens shown as [PAD]). Out-of-scope: crashes, config/override parsing, CLI handling, internal return values.
4. Build/Compilation Error: Pre-runtime failures (compiler, CMake, NVCC, deps). Excludes: post-install import unless build-related.
5. Model Loading Error: Failures during model init, before inference. Excludes: errors after inference started.
6. Hardware/Backend Compatibility Issue: Hardware-specific (CUDA version, ROCm, MPS, Metal, TensorRT). Excludes: generic OOM/crashes without hardware dependency.
7. Performance/Memory Issue: Latency, throughput, leak, OOM. OOM-terminated belongs here if resource exhaustion is primary.
8. Distributed Parallelism/Sharding Bug: Multi-device only (NCCL, sync mismatch, shard). Excludes: single-device issues.
9. API/argument parsing Error: Interface-layer failures: invalid CLI args, config/override parsing, try_override return value, default config, --help handling. Excludes: build and deep runtime errors.
10. Feature Request: Enhancements, not defects. Exclude from bug analysis.

CLASSIFICATION PRIORITY (check in this order):
1. First: rule out Runtime Crash (any crash/assertion?), API/argument parsing (config/CLI/interface?), Model Loading, Build, Hardware, Performance, Distributed.
2. Last: Incorrect/Inaccuracy Output—only when the bug is clearly wrong inference output (logits/tokens/decoded text) and no other category applies.

OUTPUT RULES:
- If the bug fits one of the 10 categories above: output that category name EXACTLY (no prefix, no "other:")
- Only if the bug fits NONE of the 10 categories: output "other: [your brief suggestion]"
- Do NOT use "other:" when a category fits - just output the category name directly

Guidelines:
- Focus on the technical symptom, not the root cause
- Apply exclusion rules strictly; when in doubt, prefer the more specific category
- Security vulnerability overrides all others when the issue has exploitable security implications
- Incorrect/Inaccuracy Output has LOWEST priority: use it only when the bug is clearly wrong inference output and all other categories have been ruled out
- Copy category names EXACTLY as provided (including spacing/punctuation)
- Be consistent in your classifications"""

# User prompt template for individual bugs
SYMPTOM_CLASSIFICATION_PROMPT = """Classify this bug into the BEST category from this list:

{symptoms}

Bug details:
Title: {title}
Description: {description}
ReasoningForThisBug: {reasoning}

Output ONE of the following:
- If a category fits: output that category name exactly (e.g. "Build/Compilation Error")
- If none fit: output "other: [brief suggestion]"

Category:"""


class SymptomClassifier:
    """
    Classifies bug symptoms using OpenAI GPT analysis.
    Structure mirrors RootCauseAnalyzer (analyze_root_cause.py).
    """

    def __init__(self, openai_api_key: Optional[str] = None):
        """
        Initialize the classifier with OpenAI client.

        Args:
            openai_api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
        """
        self.openai_client = OpenAI(
            api_key=openai_api_key or os.getenv('OPENAI_API_KEY'),
            timeout=120.0  # 120 seconds for slow networks/proxy
        )

        # Rate limiting
        self.openai_delay = 1.0
        self.max_retries = 2  # Retry on timeout

        # Cache paths (classifier-specific, separate from analyze_symptom.py)
        self.cache_dir = 'cache'
        self.progress_cache_file = os.path.join(self.cache_dir, 'classifier_progress.pkl')
        self.results_cache_file = os.path.join(self.cache_dir, 'classifier_results.pkl')

        os.makedirs(self.cache_dir, exist_ok=True)

    def save_cache(self, results: Dict[str, Any], processed_urls: set):
        """Save current progress to cache files"""
        try:
            with open(self.results_cache_file, 'wb') as f:
                pickle.dump(results, f)
            with open(self.progress_cache_file, 'wb') as f:
                pickle.dump(processed_urls, f)
            logger.info(f"Cache saved: {len(processed_urls)} bugs processed")
        except Exception as e:
            logger.error(f"Failed to save cache: {e}")

    def load_cache(self) -> tuple[Dict[str, Any], set]:
        """Load cached progress and results"""
        try:
            if os.path.exists(self.results_cache_file):
                with open(self.results_cache_file, 'rb') as f:
                    results = pickle.load(f)
            else:
                results = {}

            if os.path.exists(self.progress_cache_file):
                with open(self.progress_cache_file, 'rb') as f:
                    processed_urls = pickle.load(f)
            else:
                processed_urls = set()

            logger.info(f"Cache loaded: {len(processed_urls)} bugs already processed")
            return results, processed_urls
        except Exception as e:
            logger.error(f"Failed to load cache: {e}")
            return {}, set()

    def clear_cache(self):
        """Clear all cache files"""
        try:
            for cache_file in [self.results_cache_file, self.progress_cache_file]:
                if os.path.exists(cache_file):
                    os.remove(cache_file)
            logger.info("Cache cleared")
        except Exception as e:
            logger.error(f"Failed to clear cache: {e}")

    def load_bug_data(self, filepath: str) -> Dict[str, Any]:
        """Load bug data from JSON file"""
        logger.info(f"Loading bug data from {filepath}")
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)

    def filter_fixed_merged_bugs(self, bug_data: Dict[str, Any]) -> List[tuple]:
        """
        Filter bugs that are fixed and have merged PR status.

        Returns:
            List of tuples (url, bug_info)
        """
        fixed_merged_bugs = []
        for url, bug_info in bug_data.items():
            if (bug_info.get('status') == 'fixed' and
                    bug_info.get('pr_status') == 'Merged'):
                fixed_merged_bugs.append((url, bug_info))
        logger.info(f"Found {len(fixed_merged_bugs)} fixed and merged bugs")
        return fixed_merged_bugs

    def classify_symptom_with_openai(
            self, title: str, description: str, reasoning: str) -> str:
        """
        Use OpenAI to classify bug symptom from title, description, reasoning.

        Returns:
            Symptom category name (exact match from list) or "other: [suggestion]"
        """
        symptoms_str = '\n'.join([f"{i+1}. {s}" for i, s in enumerate(PRE_CALCULATED_SYMPTOMS)])
        user_prompt = SYMPTOM_CLASSIFICATION_PROMPT.format(
            symptoms=symptoms_str,
            title=title,
            description=description,
            reasoning=reasoning
        )

        for attempt in range(self.max_retries + 1):
            try:
                time.sleep(self.openai_delay)

                response = self.openai_client.chat.completions.create(
                    model="gpt-5-nano",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt}
                    ]
                )

                result_text = response.choices[0].message.content.strip()
                result_text = result_text.replace('"', '').replace("'", "").strip()

                # If model said "other: xxx", check if xxx matches a predefined category
                if result_text.lower().startswith("other:"):
                    suffix = result_text[6:].strip().strip("[]")
                    for symptom in PRE_CALCULATED_SYMPTOMS:
                        if symptom.lower() == suffix.lower():
                            return symptom
                    return result_text

                # Exact match (case-insensitive)
                for symptom in PRE_CALCULATED_SYMPTOMS:
                    if symptom.lower() == result_text.lower():
                        return symptom

                # Partial match
                for symptom in PRE_CALCULATED_SYMPTOMS:
                    if (symptom.lower() in result_text.lower() or
                            result_text.lower() in symptom.lower()):
                        return symptom

                return f"other: {result_text}"

            except Exception as e:
                err_str = str(e).lower()
                is_timeout = "timeout" in err_str or "timed out" in err_str
                if is_timeout and attempt < self.max_retries:
                    wait = 5 * (attempt + 1)
                    logger.warning(
                        f"Request timed out (attempt {attempt + 1}/{self.max_retries + 1}), retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    logger.error(f"Error calling OpenAI API: {e}")
                    return "other: classification_error"

    def run_analysis(
            self,
            input_file: str,
            output_file: str,
            max_bugs: Optional[int] = None):
        """
        Run the complete symptom classification.

        Args:
            input_file: Path to final_bug_results_with_root_cause_completed.json
            output_file: Path to save results (same format as input, with symptom added)
            max_bugs: Maximum number of bugs to classify (for testing)
        """
        logger.info("Starting symptom classification")

        # Load bug data
        bug_data = self.load_bug_data(input_file)

        # Load cached progress
        cached_results, processed_urls = self.load_cache()

        # Copy original data, restore cached results
        result_data = bug_data.copy()
        for url, cached_entry in cached_results.items():
            if url in result_data and isinstance(cached_entry, dict) and 'symptom' in cached_entry:
                result_data[url]['symptom'] = cached_entry['symptom']

        # Filter fixed and merged bugs
        fixed_merged_bugs = self.filter_fixed_merged_bugs(bug_data)

        # Skip already processed
        remaining_bugs = [(url, bug_info) for url, bug_info in fixed_merged_bugs
                         if url not in processed_urls]

        if processed_urls:
            logger.info(f"Resuming from cache: {len(processed_urls)} done, {len(remaining_bugs)} remaining")
        else:
            logger.info(f"Starting fresh: {len(remaining_bugs)} bugs to process")

        if max_bugs:
            remaining_bugs = remaining_bugs[:max_bugs]
            logger.info(f"Limited to {max_bugs} bugs for testing")

        classified_count = len(processed_urls)
        failed_count = 0

        for i, (url, bug_info) in enumerate(remaining_bugs):
            logger.info(f"Processing {i+1}/{len(remaining_bugs)} (total: {len(processed_urls) + i + 1}/{len(fixed_merged_bugs)})")

            title = bug_info.get('title', '')
            description = bug_info.get('description', '')
            reasoning = bug_info.get('reasoning_for_bug_related', '')

            symptom = self.classify_symptom_with_openai(
                title=title,
                description=description,
                reasoning=reasoning
            )

            result_data[url]['symptom'] = symptom
            classified_count += 1
            logger.info(f"Classified {url}: {symptom}")

            processed_urls.add(url)

            if (i + 1) % 10 == 0:
                self.save_cache(result_data, processed_urls)
                logger.info(f"Processed {i+1}/{len(remaining_bugs)}, {classified_count} total")

        self.save_cache(result_data, processed_urls)

        logger.info(f"Saving results to {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Classification complete! {classified_count} classified, {failed_count} failed")
        logger.info(f"Results saved to {output_file}")

        self.clear_cache()
        logger.info("Cache cleared after completion")


def main():
    """Main function"""
    if '--clear-cache' in sys.argv:
        classifier = SymptomClassifier()
        classifier.clear_cache()
        print("Cache cleared successfully")
        return 0
    if '--help' in sys.argv:
        print("Usage:")
        print("  python classifier.py              # Run classification")
        print("  python classifier.py --clear-cache   # Clear cache (run this first to start fresh)")
        print("  python classifier.py --help          # Show this help")
        print()
        print("Input:  data/final_bug_results_with_root_cause_completed.json")
        print("Output: data/final_bug_results_with_root_cause_completed_symptom_new_gpt.json")
        return 0

    if not os.getenv('OPENAI_API_KEY'):
        logger.error("OPENAI_API_KEY environment variable not set")
        return 1

    classifier = SymptomClassifier()

    input_file = 'data/final_bug_results_with_root_cause_completed.json'
    output_file = 'data/final_bug_results_with_root_cause_completed_symptom_new_gpt.json'

    classifier.run_analysis(input_file, output_file)

    return 0


if __name__ == "__main__":
    exit(main())
