import json
import re
from collections import Counter
from pathlib import Path

FILES = [
    "data/final_bug_results_with_root_cause_completed_symptom.json",
    "data/final_bug_results_with_root_cause_completed_symptom_new.json",
]

MAIN = {
    "Incorrect/Inaccuracy Output",
    "Build/Compilation Error",
    "Runtime Crash",
    "Performance/Memory Issue",
    "API/argument parsing Error",
    "Hardware/Backend Compatibility Issue",
    "Model Loading Error",
    "Distributed Parallelism/Sharding Bug",
    "Security Vulnerability",
}

PROJECT_MAP = {
    "vllm-project/vllm": "vllm",
    "ggml-org/llama.cpp": "llama.cpp",
    "deepspeedai/DeepSpeed": "DeepSpeed",
    "NVIDIA/TensorRT-LLM": "TensorRT-LLM",
    "huggingface/text-generation-inference": "TGI",
    "mlc-ai/mlc-llm": "mlc-llm",
}


def project_name(url: str) -> str:
    m = re.search(r"github\.com/([^/]+/[^/]+)", url)
    if not m:
        return "Unknown"
    org_repo = m.group(1)
    return PROJECT_MAP.get(org_repo, org_repo.split("/")[-1])


def normalize(symptom: str) -> str:
    if symptom.startswith("other:"):
        return "Other"
    if symptom == "Security vulnerability":
        return "Security Vulnerability"
    if symptom in MAIN:
        return symptom
    return "Other"


for fp in FILES:
    with Path(fp).open("r", encoding="utf-8-sig") as f:
        data = json.load(f)

    filtered = {
        k: v
        for k, v in data.items()
        if v.get("is_bug_related") is True
        and v.get("status") == "fixed"
        and v.get("pr_status") == "Merged"
        and v.get("symptom") != "Feature Request"
    }

    pcount = Counter()
    other_source = Counter()

    for url, bug in filtered.items():
        s = bug.get("symptom", "")
        ns = normalize(s)
        pcount[project_name(url)] += 1

        if ns == "Other":
            if s.startswith("other:"):
                other_source["from_other_prefix"] += 1
            elif s in {
                "Maintenance&Infrastructure",
                "Maintenance&Infrastructure [docs]",
                "Insufficient Information",
            }:
                other_source["from_new_categories"] += 1
            else:
                other_source["from_non_main_labels"] += 1

    order = ["llama.cpp", "vllm", "DeepSpeed", "mlc-llm", "TensorRT-LLM", "TGI"]
    print(f"\nFILE={fp}")
    print("project_n=" + str({k: pcount[k] for k in order}))
    print("other_sources=" + str(dict(other_source)))
