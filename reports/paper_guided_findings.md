# 基于论文RQ框架的项目数据发现（自动统计）

- 生成时间：2025-12-15 19:01:31
- 数据来源：`data/filtered_bugs_status_chart.json`、`data/filtered_bugs_with_diffs.json`、`data/bug_file_distribution_weighted_alpha0.8*_by_project.json`

## 数据集概览（本项目）

- 全量 bug 相关记录（排除 Feature Request）：**24,795**
- 已修复且合并（并具备 diff 的子集）：**8,847**
- diff 覆盖率（在已修复且合并子集中）：**8,805/8,847**
- root cause 文件可映射率：**8,774/8,798**（未映射 24）

## RQ1：症状（Symptoms）

说明：这里的 `symptom` 来自本项目的 LLM 分类（10+ 类），与论文的 6 类症状不完全一致。

### 已修复且合并（8,847）子集的症状 Top 10

| symptom | count | share |
| --- | --- | --- |
| Incorrect/Inaccuracy Output | 2529 | 0.2859 |
| Build/Compilation Error | 1220 | 0.1379 |
| Runtime Crash | 1140 | 0.1289 |
| Performance/Memory Issue | 870 | 0.0983 |
| API/argument parsing Error | 846 | 0.0956 |
| Hardware/Backend Compatibility Issue | 691 | 0.0781 |
| Distributed Parallelism/Sharding Bug | 583 | 0.0659 |
| Model Loading Error | 491 | 0.0555 |
| Security vulnerability | 84 | 0.0095 |
| other: Bug fix | 6 | 0.0007 |

### 各项目（已修复且合并子集）概览

| project | fixed_merged_bugs | root_cause_present_rate |
| --- | --- | --- |
| vllm | 3609 | 0.9989 |
| llama.cpp | 2264 | 1 |
| DeepSpeed | 1104 | 0.9973 |
| TensorRT-LLM | 967 | 0.9586 |
| mlc-llm | 476 | 1 |
| TGI | 427 | 0.9953 |

## RQ2：根因（Root Causes）——以“根因位置/热点文件”作为代理

说明：本项目的 `root_causes` 是从 PR diff 中抽取的 (file, function) 位置；因此这里分析的是“根因最常落在哪些文件/目录/文件类型”。

### 全局热点文件（按 alpha=0.8 加权）Top 15

| file_path | weighted_bug_sum | raw_bug_count |
| --- | --- | --- |
| llama.cpp | 146.3141 | 217 |
| vllm/config.py | 119.162 | 225 |
| examples/server/server.cpp | 117.7085 | 163 |
| CMakeLists.txt | 83.9343 | 145 |
| ggml-cuda.cu | 81.1019 | 102 |
| deepspeed/runtime/engine.py | 78.3784 | 135 |
| ggml.c | 65.5385 | 104 |
| vllm/engine/arg_utils.py | 57.0171 | 127 |
| src/llama.cpp | 51.886 | 78 |
| vllm/engine/llm_engine.py | 51.7853 | 111 |
| setup.py | 50.6357 | 86 |
| convert_hf_to_gguf.py | 50.202 | 71 |
| vllm/utils.py | 50.1631 | 101 |
| Makefile | 48.9794 | 93 |
| vllm/entrypoints/openai/api_server.py | 46.9412 | 91 |

### 各项目热点集中度（按加权分布）

| project | bugs_with_diff | file_count | top10_share | top50_share |
| --- | --- | --- | --- | --- |
| ggml-org/llama.cpp | 2264 | 950 | 0.3059 | 0.5938 |
| deepspeedai/DeepSpeed | 1103 | 734 | 0.2959 | 0.5713 |
| huggingface/text-generation-inference | 426 | 430 | 0.269 | 0.6195 |
| mlc-ai/mlc-llm | 476 | 493 | 0.2539 | 0.5469 |
| NVIDIA/TensorRT-LLM | 928 | 1133 | 0.2118 | 0.4348 |
| vllm-project/vllm | 3608 | 2150 | 0.1367 | 0.3255 |

## RQ3：共性（Commonality）

我们用 Pearson 相关系数衡量跨项目分布相似性（越高越相似）。

### 症状分布相关（按项目；已修复且合并子集）

- pair 数：15
- r（min/median/mean/max）：0.899 / 0.944 / 0.943 / 0.984
- 最相似：llama.cpp vs mlc-llm (r=0.984)
- 最不相似：DeepSpeed vs llama.cpp (r=0.899)

| pair | r |
| --- | --- |
| llama.cpp vs mlc-llm | 0.9837 |
| TGI vs vllm | 0.9814 |
| DeepSpeed vs vllm | 0.9663 |
| TensorRT-LLM vs vllm | 0.9656 |
| mlc-llm vs vllm | 0.9629 |

### 根因位置的“文件类型分布”相关（按项目；加权）

- r（min/median/mean/max）：0.152 / 0.886 / 0.687 / 0.997

| pair | r |
| --- | --- |
| deepspeedai/DeepSpeed vs vllm-project/vllm | 0.9966 |
| NVIDIA/TensorRT-LLM vs deepspeedai/DeepSpeed | 0.9864 |
| NVIDIA/TensorRT-LLM vs vllm-project/vllm | 0.9836 |
| huggingface/text-generation-inference vs vllm-project/vllm | 0.9413 |
| deepspeedai/DeepSpeed vs huggingface/text-generation-inference | 0.9386 |

### 根因位置的“顶层目录分布”相关（按项目；加权）

- r（min/median/mean/max）：-0.048 / -0.012 / 0.003 / 0.194

| pair | r |
| --- | --- |
| NVIDIA/TensorRT-LLM vs mlc-ai/mlc-llm | 0.1939 |
| ggml-org/llama.cpp vs huggingface/text-generation-inference | 0.0397 |
| NVIDIA/TensorRT-LLM vs vllm-project/vllm | 0.034 |
| ggml-org/llama.cpp vs vllm-project/vllm | 0.0234 |
| NVIDIA/TensorRT-LLM vs deepspeedai/DeepSpeed | 0.0176 |

## 局限性与解释边界

- 本项目的 symptom/root_cause 定义与论文不同：论文是人工 open coding（症状 6 类 + 根因 28 类），这里是 LLM 自动分类 + 根因位置抽取。
- 当前相关性分析基于“已修复且合并”子集（更接近论文对修复 bug 的分析口径），但仍可能受各项目工作流/PR 粒度影响。
