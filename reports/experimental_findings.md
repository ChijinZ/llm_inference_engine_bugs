# 基于实验数据的发现（不依赖论文taxonomy）

- 生成时间：2025-12-15 19:37:57
- 输入：`C:/Users/nian/Desktop/llm_inference_engine_bugs/data/filtered_bugs_status_chart.json` + `data/filtered_bugs_chart_criteria.json` + `data/bug_file_distribution_weighted_alpha0.8.json` + `data/bug_file_distribution_weighted_alpha0.8_by_project.json` + `data/analysis_cache_with_timestamp.json`

## 1) 数据与状态结构

- 总记录数（排除 Feature Request）：**24,795**
- 已修复且合并子集（symptom 主要来源）：**8,847**

### 全量状态分布

| status_category | count | share |
| --- | --- | --- |
| Not Confirmed | 11983 | 0.4833 |
| Confirmed and Fixed | 8847 | 0.3568 |
| Confirmed and Ongoing Fixing | 3965 | 0.1599 |

### 分项目状态分布（含修复占比）

| project | total | fixed | fixed_share | not_confirmed_share | ongoing_share |
| --- | --- | --- | --- | --- | --- |
| vllm | 7986 | 3609 | 0.4519 | 0.2822 | 0.2658 |
| llama.cpp | 6386 | 2264 | 0.3545 | 0.5345 | 0.111 |
| DeepSpeed | 3936 | 1104 | 0.2805 | 0.6222 | 0.0973 |
| TensorRT-LLM | 3327 | 967 | 0.2907 | 0.5528 | 0.1566 |
| TGI | 1663 | 427 | 0.2568 | 0.65 | 0.0932 |
| mlc-llm | 1497 | 476 | 0.318 | 0.6326 | 0.0494 |

## 2) 症状（Symptom）视角：已修复且合并子集

说明：当前数据流水线的 `symptom` 标签主要针对“已修复且合并”子集生成，因此不直接用于全量的“难修/易修”比较。

- symptom 覆盖（相对于全量）：**8,847/24,795 = 0.3568**
- symptom 在 fixed 子集内的缺失率：**0/8,847 = 0.0000**

### Top 症状（按出现次数，fixed 子集内占比）

| symptom | count | share_in_fixed |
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
| other: Testing/QA issue | 3 | 0.0003 |
| other: [Documentation issue] | 2 | 0.0002 |

## 3) 跨项目相似性

### 症状分布相关（Pearson r，越高越相似）Top 8

| pair | r |
| --- | --- |
| llama.cpp vs mlc-llm | 0.9837 |
| TGI vs vllm | 0.9814 |
| DeepSpeed vs vllm | 0.9663 |
| TensorRT-LLM vs vllm | 0.9656 |
| mlc-llm vs vllm | 0.9629 |
| DeepSpeed vs TensorRT-LLM | 0.9591 |
| TGI vs mlc-llm | 0.9499 |
| llama.cpp vs vllm | 0.9444 |

## 4) 时间趋势（可选，基于 issue/PR 创建时间）

- 能匹配到 timestamp 的记录数：**24,795/24,795**

### 最近季度趋势（数量 & 修复占比）

| quarter | count | fixed_share |
| --- | --- | --- |
| 2022-Q4 | 166 | 0.3554 |
| 2023-Q1 | 456 | 0.3487 |
| 2023-Q2 | 1125 | 0.3333 |
| 2023-Q3 | 1297 | 0.3786 |
| 2023-Q4 | 1892 | 0.2283 |
| 2024-Q1 | 2196 | 0.3037 |
| 2024-Q2 | 2417 | 0.3384 |
| 2024-Q3 | 2124 | 0.4364 |
| 2024-Q4 | 1799 | 0.4325 |
| 2025-Q1 | 3209 | 0.3309 |
| 2025-Q2 | 4490 | 0.3811 |
| 2025-Q3 | 2449 | 0.3998 |

### 分项目的最近季度趋势（数量 & 修复占比，最近 8 个季度）

#### DeepSpeed

| quarter | count | fixed_share |
| --- | --- | --- |
| 2023-Q4 | 262 | 0.2557 |
| 2024-Q1 | 285 | 0.2912 |
| 2024-Q2 | 218 | 0.2248 |
| 2024-Q3 | 164 | 0.2988 |
| 2024-Q4 | 206 | 0.2233 |
| 2025-Q1 | 143 | 0.2517 |
| 2025-Q2 | 141 | 0.3546 |
| 2025-Q3 | 51 | 0.3529 |

#### TGI

| quarter | count | fixed_share |
| --- | --- | --- |
| 2023-Q4 | 170 | 0.1235 |
| 2024-Q1 | 151 | 0.2517 |
| 2024-Q2 | 238 | 0.2521 |
| 2024-Q3 | 209 | 0.3493 |
| 2024-Q4 | 138 | 0.3406 |
| 2025-Q1 | 127 | 0.2913 |
| 2025-Q2 | 63 | 0.2381 |
| 2025-Q3 | 15 | 0.1333 |

#### TensorRT-LLM

| quarter | count | fixed_share |
| --- | --- | --- |
| 2023-Q4 | 463 | 0.0173 |
| 2024-Q1 | 383 | 0.0339 |
| 2024-Q2 | 317 | 0.041 |
| 2024-Q3 | 229 | 0.048 |
| 2024-Q4 | 213 | 0.061 |
| 2025-Q1 | 208 | 0.2163 |
| 2025-Q2 | 877 | 0.5815 |
| 2025-Q3 | 636 | 0.5566 |

#### llama.cpp

| quarter | count | fixed_share |
| --- | --- | --- |
| 2023-Q4 | 637 | 0.2653 |
| 2024-Q1 | 837 | 0.3262 |
| 2024-Q2 | 901 | 0.2786 |
| 2024-Q3 | 698 | 0.3625 |
| 2024-Q4 | 590 | 0.3288 |
| 2025-Q1 | 802 | 0.318 |
| 2025-Q2 | 903 | 0.3488 |
| 2025-Q3 | 392 | 0.352 |

#### mlc-llm

| quarter | count | fixed_share |
| --- | --- | --- |
| 2023-Q4 | 219 | 0.3699 |
| 2024-Q1 | 275 | 0.3527 |
| 2024-Q2 | 247 | 0.4494 |
| 2024-Q3 | 162 | 0.3333 |
| 2024-Q4 | 58 | 0.1724 |
| 2025-Q1 | 58 | 0.2414 |
| 2025-Q2 | 40 | 0.1 |
| 2025-Q3 | 18 | 0.1667 |

#### vllm

| quarter | count | fixed_share |
| --- | --- | --- |
| 2023-Q4 | 141 | 0.6099 |
| 2024-Q1 | 265 | 0.6151 |
| 2024-Q2 | 496 | 0.6734 |
| 2024-Q3 | 662 | 0.7356 |
| 2024-Q4 | 594 | 0.7879 |
| 2025-Q1 | 1871 | 0.3608 |
| 2025-Q2 | 2466 | 0.3313 |
| 2025-Q3 | 1337 | 0.347 |


## 5) 文件相关：根因位置热点、类别结构与跨项目共性

### 全局热点文件 Top 12（alpha=0.8 加权）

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

### 热点集中度指标（全局，加权分布）

| file_count | top10_share | top50_share | top200_share | gini |
| --- | --- | --- | --- | --- |
| 5847 | 0.0969 | 0.2399 | 0.4462 | 0.7766 |

### 文件类别结构（全局，加权占比）

| category | weighted_share | weighted_sum |
| --- | --- | --- |
| Python(Other) | 0.242 | 2130.5481 |
| Core/Backend | 0.2345 | 2065.07 |
| Runtime/Engine(Python) | 0.175 | 1540.5285 |
| Config/Entrypoint | 0.1139 | 1003.0131 |
| Tests/Bench | 0.1046 | 920.9566 |
| Other | 0.0641 | 564.3775 |
| Build/Packaging | 0.0423 | 372.6673 |
| Docs | 0.0236 | 207.839 |

### 文件扩展名（Top 12，加权占比）

| ext | weighted_share |
| --- | --- |
| .py | 0.5993 |
| .cpp | 0.1334 |
| .txt | 0.0366 |
| .cu | 0.0325 |
| .h | 0.0225 |
| .c | 0.0191 |
| .yml | 0.0178 |
| .md | 0.0164 |
| .cc | 0.0155 |
| (no_ext) | 0.0153 |
| .sh | 0.0118 |
| .rs | 0.0097 |

### 顶层目录（Top 12，加权占比）

| top_dir | weighted_share |
| --- | --- |
| vllm | 0.2823 |
| (root) | 0.1176 |
| tests | 0.0819 |
| deepspeed | 0.0806 |
| examples | 0.0593 |
| ggml | 0.053 |
| tensorrt_llm | 0.0438 |
| cpp | 0.0376 |
| server | 0.0275 |
| csrc | 0.0251 |
| python | 0.0215 |
| src | 0.0212 |

### 分项目热点集中度对比（加权）

| project | bugs_with_diff | file_count | top10_share | top50_share | gini |
| --- | --- | --- | --- | --- | --- |
| llama.cpp | 2264 | 950 | 0.3059 | 0.5938 | 0.8214 |
| DeepSpeed | 1103 | 734 | 0.2959 | 0.5713 | 0.7748 |
| TGI | 426 | 430 | 0.269 | 0.6195 | 0.7398 |
| mlc-llm | 476 | 493 | 0.2539 | 0.5469 | 0.7096 |
| TensorRT-LLM | 928 | 1133 | 0.2118 | 0.4348 | 0.7484 |
| vllm | 3608 | 2150 | 0.1367 | 0.3255 | 0.7458 |

### 分项目：热点文件类别（Top 8 类别加权占比）

| project | category | weighted_share |
| --- | --- | --- |
| llama.cpp | Core/Backend | 0.6475 |
| llama.cpp | Config/Entrypoint | 0.0897 |
| llama.cpp | Python(Other) | 0.0869 |
| llama.cpp | Build/Packaging | 0.0829 |
| llama.cpp | Other | 0.0593 |
| llama.cpp | Tests/Bench | 0.0248 |
| llama.cpp | Docs | 0.009 |
| vllm | Python(Other) | 0.3003 |
| vllm | Runtime/Engine(Python) | 0.2777 |
| vllm | Config/Entrypoint | 0.1324 |
| vllm | Tests/Bench | 0.1285 |
| vllm | Other | 0.0709 |
| vllm | Core/Backend | 0.0396 |
| vllm | Build/Packaging | 0.0302 |
| vllm | Docs | 0.0204 |
| DeepSpeed | Python(Other) | 0.3495 |
| DeepSpeed | Runtime/Engine(Python) | 0.3431 |
| DeepSpeed | Tests/Bench | 0.08 |
| DeepSpeed | Core/Backend | 0.0718 |
| DeepSpeed | Docs | 0.0615 |
| DeepSpeed | Other | 0.0528 |
| DeepSpeed | Build/Packaging | 0.0214 |
| DeepSpeed | Config/Entrypoint | 0.0198 |
| mlc-llm | Python(Other) | 0.4037 |
| mlc-llm | Core/Backend | 0.3242 |
| mlc-llm | Runtime/Engine(Python) | 0.0889 |
| mlc-llm | Other | 0.0504 |
| mlc-llm | Docs | 0.0419 |
| mlc-llm | Config/Entrypoint | 0.0396 |
| mlc-llm | Tests/Bench | 0.0312 |
| mlc-llm | Build/Packaging | 0.02 |
| TensorRT-LLM | Tests/Bench | 0.2982 |
| TensorRT-LLM | Python(Other) | 0.2806 |
| TensorRT-LLM | Core/Backend | 0.1666 |
| TensorRT-LLM | Runtime/Engine(Python) | 0.1269 |
| TensorRT-LLM | Other | 0.0631 |
| TensorRT-LLM | Config/Entrypoint | 0.0241 |
| TensorRT-LLM | Build/Packaging | 0.0207 |
| TensorRT-LLM | Docs | 0.0198 |
| TGI | Config/Entrypoint | 0.6082 |

### 跨项目热点文件名模式（每项目 Top80 文件中，出现在 >=3 个项目）

| basename | project_count | projects |
| --- | --- | --- |
| utils.py | 4 | DeepSpeed, TGI, mlc-llm, vllm |
| linear.py | 4 | DeepSpeed, TGI, TensorRT-LLM, vllm |
| conftest.py | 4 | DeepSpeed, TGI, TensorRT-LLM, vllm |
| README.md | 4 | DeepSpeed, TGI, llama.cpp, mlc-llm |
| CMakeLists.txt | 4 | TensorRT-LLM, llama.cpp, mlc-llm, vllm |
| llama.py | 3 | DeepSpeed, mlc-llm, vllm |
| layers.py | 3 | DeepSpeed, TGI, vllm |
| convert.py | 3 | TGI, TensorRT-LLM, llama.cpp |
| Makefile | 3 | TGI, TensorRT-LLM, llama.cpp |
| Dockerfile | 3 | DeepSpeed, TGI, vllm |

## 6) 解释边界

- `symptom` 来自 LLM 自动分类，可能存在类别噪声；建议把结论用于宏观趋势与优先级，而非单条 bug 的归因。
- 文件热点/集中度是基于 PR diff + root_cause 文件映射的代理指标，更适用于“定位/测试优先级”而非语义根因 taxonomy。
- `categorize_file()` 是基于路径规则的粗分类，用于工程解释；如果你有更贴近各项目架构的分区规则，我可以替换成更精确的分类器。
