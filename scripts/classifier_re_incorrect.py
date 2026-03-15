#!/usr/bin/env python3
"""
Re-classify bugs with symptom "Incorrect/Inaccuracy Output" for verification.

This script:
1. Reads final_bug_results_with_root_cause_completed_symptom.json
2. Filters bugs with symptom == "Incorrect/Inaccuracy Output"
3. Re-classifies each using OpenAI GPT-5-nano
4. Outputs to final_bug_results_with_root_cause_completed_symptom_new.json
   (copy of input with updated symptoms for re-classified bugs only)

Usage:
    python classifier_re_incorrect.py
    python classifier_re_incorrect.py --dry-run
    python classifier_re_incorrect.py --help

Requirements:
    - OPENAI_API_KEY environment variable
"""

import json
import logging
import os
import pickle
import sys
import time
from typing import Dict, Any, List, Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from openai import OpenAI

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/classifier_re_incorrect.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

TARGET_SYMPTOM = "Incorrect/Inaccuracy Output"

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


class IncorrectReClassifier:
    """Re-classify bugs that were marked as Incorrect/Inaccuracy Output."""

    def __init__(self, openai_api_key: Optional[str] = None):
        self.openai_client = OpenAI(
            api_key=openai_api_key or os.getenv('OPENAI_API_KEY'),
            timeout=120.0
        )
        self.openai_delay = 1.0
        self.max_retries = 3

        self.cache_dir = 'cache'
        self.progress_file = os.path.join(self.cache_dir, 'classifier_re_incorrect_progress.pkl')
        os.makedirs(self.cache_dir, exist_ok=True)

    def load_progress(self) -> set:
        try:
            if os.path.exists(self.progress_file):
                with open(self.progress_file, 'rb') as f:
                    return pickle.load(f)
        except Exception as e:
            logger.error(f"Failed to load progress: {e}")
        return set()

    def save_progress(self, processed: set):
        try:
            with open(self.progress_file, 'wb') as f:
                pickle.dump(processed, f)
            logger.info(f"Progress saved: {len(processed)} re-classified")
        except Exception as e:
            logger.error(f"Failed to save progress: {e}")

    def classify_symptom_with_openai(
            self, title: str, description: str, reasoning: str) -> str:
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

                if result_text.lower().startswith("other:"):
                    suffix = result_text[6:].strip().strip("[]")
                    for symptom in PRE_CALCULATED_SYMPTOMS:
                        if symptom.lower() == suffix.lower():
                            return symptom
                    return result_text

                for symptom in PRE_CALCULATED_SYMPTOMS:
                    if symptom.lower() == result_text.lower():
                        return symptom

                for symptom in PRE_CALCULATED_SYMPTOMS:
                    if (symptom.lower() in result_text.lower() or
                            result_text.lower() in symptom.lower()):
                        return symptom

                return f"other: {result_text}"

            except Exception as e:
                err_str = str(e).lower()
                is_timeout = "timeout" in err_str or "timed out" in err_str
                is_conn = "connection" in err_str or "connect" in err_str
                if (is_timeout or is_conn) and attempt < self.max_retries:
                    wait = 8 * (attempt + 1)
                    logger.warning(
                        f"Request failed (attempt {attempt + 1}/{self.max_retries + 1}), retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    logger.error(f"Error calling OpenAI API: {e}")
                    return "other: classification_error"

    def run_reclassification(
            self,
            input_file: str,
            output_file: str,
            dry_run: bool = False):
        """
        Re-classify bugs with symptom == "Incorrect/Inaccuracy Output".
        """
        logger.info(f"Loading data from {input_file}")
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        to_reclassify = [
            (url, info) for url, info in data.items()
            if info.get('symptom') == TARGET_SYMPTOM
        ]

        logger.info(f"Found {len(to_reclassify)} bugs with '{TARGET_SYMPTOM}' to re-classify")

        if dry_run:
            logger.info("Dry run: no changes made")
            return

        if not to_reclassify:
            logger.info("Nothing to re-classify")
            return

        done_urls = self.load_progress()
        remaining = [(url, info) for url, info in to_reclassify if url not in done_urls]

        if done_urls:
            logger.info(f"Resuming: {len(done_urls)} already done, {len(remaining)} remaining")
        else:
            logger.info(f"Starting: {len(remaining)} bugs to re-classify")

        result_data = data.copy()

        for i, (url, bug_info) in enumerate(remaining):
            logger.info(f"Re-classifying {i+1}/{len(remaining)}: {url}")

            title = bug_info.get('title', '')
            description = bug_info.get('description', '')
            reasoning = bug_info.get('reasoning_for_bug_related', '')

            new_symptom = self.classify_symptom_with_openai(
                title=title,
                description=description,
                reasoning=reasoning
            )

            result_data[url]['symptom'] = new_symptom
            done_urls.add(url)

            logger.info(f"  {TARGET_SYMPTOM} -> {new_symptom}")

            if (i + 1) % 10 == 0:
                self.save_progress(done_urls)
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(result_data, f, indent=2, ensure_ascii=False)
                logger.info(f"Checkpoint: saved to {output_file}")

        self.save_progress(done_urls)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Re-classification complete!")
        logger.info(f"  Results saved to {output_file}")

        if os.path.exists(self.progress_file):
            os.remove(self.progress_file)
            logger.info("Progress cache cleared")


def main():
    if '--help' in sys.argv:
        print("Usage:")
        print("  python classifier_re_incorrect.py              # Re-classify Incorrect/Inaccuracy Output bugs")
        print("  python classifier_re_incorrect.py --dry-run    # Count only, no changes")
        print("  python classifier_re_incorrect.py --help       # Show this help")
        print()
        print("Input:  data/final_bug_results_with_root_cause_completed_symptom.json")
        print("Output: data/final_bug_results_with_root_cause_completed_symptom_new.json")
        return 0

    if not os.getenv('OPENAI_API_KEY'):
        logger.error("OPENAI_API_KEY environment variable not set")
        return 1

    input_file = 'data/final_bug_results_with_root_cause_completed_symptom.json'
    output_file = 'data/final_bug_results_with_root_cause_completed_symptom_new.json'

    if not os.path.exists(input_file):
        logger.error(f"File not found: {input_file}")
        return 1

    dry_run = '--dry-run' in sys.argv

    reclassifier = IncorrectReClassifier()
    reclassifier.run_reclassification(input_file, output_file, dry_run=dry_run)

    return 0


if __name__ == "__main__":
    exit(main())
