# 按项目划分的根因层次分布及其与外显表现的联系

- 生成时间：2026-04-01 14:17:15
- 输入：`data/final_bug_results_with_root_cause_completed_symptom.json`

口径：fixed+merged 且具备 symptom+root_causes，并排除 Feature Request；每个 bug 对 root_causes 均分计权。

- 总记录数：**9,254**；纳入统计：**8,754**

## 0) 项目概览

| project | included_bugs | top_layer |
| --- | --- | --- |
| vllm | 3580 | Scheduler/Runtime |
| llama.cpp | 2264 | Operators/Backend |
| DeepSpeed | 1092 | Scheduler/Runtime |
| TensorRT-LLM | 925 | Hardware Adaptation |
| mlc-llm | 474 | Scheduler/Runtime |
| TGI | 419 | Scheduler/Runtime |

## vllm

- 纳入统计 bug 数：**3,580**

### 1) 根因层次分布（该项目）

| layer | weighted_share | weighted_sum |
| --- | --- | --- |
| Scheduler/Runtime | 0.563 | 2015.6667 |
| Config/Entrypoint | 0.1405 | 502.8333 |
| Tests/Bench | 0.0984 | 352.3333 |
| Other | 0.0468 | 167.5 |
| Compiler/Optimization | 0.0442 | 158.3333 |
| Hardware Adaptation | 0.0441 | 158 |
| Build/Release | 0.0286 | 102.3333 |
| Operators/Backend | 0.0177 | 63.5 |
| Docs | 0.0166 | 59.5 |

### 2) 根因层次与 symptom 的关联强度（该项目）

- Cramer's V：**0.304**（chi-square=2653.6）

### 3) 该项目内最强的层次偏好（lift>=1.25，symptom样本>=30，Top 12）

| symptom | layer | lift | symptom_bug_count |
| --- | --- | --- | --- |
| Maintenance&Infrastructure [docs] | Docs | 21.5527 | 67 |
| Build/Compilation Error | Build/Release | 7.5699 | 352 |
| Build/Compilation Error | Other | 4.6956 | 352 |
| Maintenance&Infrastructure | Tests/Bench | 3.9797 | 80 |
| Security vulnerability | Other | 3.4604 | 35 |
| Hardware/Backend Compatibility Issue | Hardware Adaptation | 3.3281 | 337 |
| Maintenance&Infrastructure | Other | 3.1169 | 80 |
| Build/Compilation Error | Docs | 2.7349 | 352 |
| Build/Compilation Error | Operators/Backend | 2.6694 | 352 |
| Hardware/Backend Compatibility Issue | Compiler/Optimization | 2.6278 | 337 |
| API/argument parsing Error | Config/Entrypoint | 2.5617 | 403 |
| Insufficient Information | Other | 2.1373 | 30 |

## llama.cpp

- 纳入统计 bug 数：**2,264**

### 1) 根因层次分布（该项目）

| layer | weighted_share | weighted_sum |
| --- | --- | --- |
| Operators/Backend | 0.4726 | 1070 |
| Hardware Adaptation | 0.1913 | 433 |
| Scheduler/Runtime | 0.0893 | 202.1667 |
| Config/Entrypoint | 0.089 | 201.5 |
| Build/Release | 0.0799 | 180.8333 |
| Other | 0.0515 | 116.5 |
| Tests/Bench | 0.0175 | 39.6667 |
| Docs | 0.0062 | 14 |
| Compiler/Optimization | 0.0028 | 6.3333 |

### 2) 根因层次与 symptom 的关联强度（该项目）

- Cramer's V：**0.325**（chi-square=1918.8）

### 3) 该项目内最强的层次偏好（lift>=1.25，symptom样本>=30，Top 12）

| symptom | layer | lift | symptom_bug_count |
| --- | --- | --- | --- |
| Model Loading Error | Scheduler/Runtime | 5.5357 | 88 |
| Build/Compilation Error | Build/Release | 3.9887 | 486 |
| API/argument parsing Error | Docs | 3.7034 | 131 |
| Build/Compilation Error | Other | 2.9323 | 486 |
| Hardware/Backend Compatibility Issue | Hardware Adaptation | 2.8167 | 211 |
| API/argument parsing Error | Compiler/Optimization | 2.7288 | 131 |
| API/argument parsing Error | Config/Entrypoint | 2.716 | 131 |
| API/argument parsing Error | Tests/Bench | 2.3963 | 131 |
| Build/Compilation Error | Docs | 1.6637 | 486 |
| Performance/Memory Issue | Tests/Bench | 1.5709 | 218 |
| Incorrect/Inaccuracy Output | Compiler/Optimization | 1.4784 | 806 |
| Incorrect/Inaccuracy Output | Scheduler/Runtime | 1.35 | 806 |

## DeepSpeed

- 纳入统计 bug 数：**1,092**

### 1) 根因层次分布（该项目）

| layer | weighted_share | weighted_sum |
| --- | --- | --- |
| Scheduler/Runtime | 0.6877 | 751 |
| Operators/Backend | 0.0586 | 64 |
| Tests/Bench | 0.0575 | 62.8333 |
| Docs | 0.0566 | 61.8333 |
| Other | 0.0449 | 49 |
| Hardware Adaptation | 0.0321 | 35 |
| Compiler/Optimization | 0.0249 | 27.1667 |
| Config/Entrypoint | 0.0195 | 21.3333 |
| Build/Release | 0.0182 | 19.8333 |

### 2) 根因层次与 symptom 的关联强度（该项目）

- Cramer's V：**0.349**（chi-square=1062.5）

### 3) 该项目内最强的层次偏好（lift>=1.25，symptom样本>=30，Top 12）

| symptom | layer | lift | symptom_bug_count |
| --- | --- | --- | --- |
| Maintenance&Infrastructure [docs] | Docs | 13.8624 | 31 |
| Build/Compilation Error | Build/Release | 6.1654 | 128 |
| Build/Compilation Error | Other | 4.2366 | 128 |
| API/argument parsing Error | Config/Entrypoint | 4.0717 | 88 |
| Hardware/Backend Compatibility Issue | Hardware Adaptation | 2.8962 | 79 |
| Hardware/Backend Compatibility Issue | Compiler/Optimization | 2.8833 | 79 |
| Build/Compilation Error | Hardware Adaptation | 2.6406 | 128 |
| Hardware/Backend Compatibility Issue | Other | 2.2568 | 79 |
| Hardware/Backend Compatibility Issue | Build/Release | 2.0908 | 79 |
| Hardware/Backend Compatibility Issue | Tests/Bench | 1.9066 | 79 |
| Build/Compilation Error | Compiler/Optimization | 1.7795 | 128 |
| API/argument parsing Error | Tests/Bench | 1.7774 | 88 |

## TensorRT-LLM

- 纳入统计 bug 数：**925**

### 1) 根因层次分布（该项目）

| layer | weighted_share | weighted_sum |
| --- | --- | --- |
| Hardware Adaptation | 0.5847 | 540.8333 |
| Tests/Bench | 0.2645 | 244.6667 |
| Other | 0.0521 | 48.1667 |
| Scheduler/Runtime | 0.0364 | 33.6667 |
| Config/Entrypoint | 0.0274 | 25.3333 |
| Build/Release | 0.0141 | 13 |
| Docs | 0.0123 | 11.3333 |
| Compiler/Optimization | 0.0086 | 8 |

### 2) 根因层次与 symptom 的关联强度（该项目）

- Cramer's V：**0.342**（chi-square=756.1）

### 3) 该项目内最强的层次偏好（lift>=1.25，symptom样本>=30，Top 12）

| symptom | layer | lift | symptom_bug_count |
| --- | --- | --- | --- |
| Build/Compilation Error | Build/Release | 12.067 | 57 |
| Build/Compilation Error | Other | 4.8853 | 57 |
| Build/Compilation Error | Compiler/Optimization | 4.057 | 57 |
| API/argument parsing Error | Config/Entrypoint | 3.5435 | 79 |
| Maintenance&Infrastructure | Other | 3.2921 | 70 |
| API/argument parsing Error | Scheduler/Runtime | 2.7823 | 79 |
| Build/Compilation Error | Scheduler/Runtime | 2.6511 | 57 |
| Model Loading Error | Compiler/Optimization | 2.4601 | 47 |
| Maintenance&Infrastructure | Tests/Bench | 2.4304 | 70 |
| Hardware/Backend Compatibility Issue | Other | 1.829 | 63 |
| Model Loading Error | Docs | 1.7365 | 47 |
| Runtime Crash | Build/Release | 1.4824 | 48 |

## mlc-llm

- 纳入统计 bug 数：**474**

### 1) 根因层次分布（该项目）

| layer | weighted_share | weighted_sum |
| --- | --- | --- |
| Scheduler/Runtime | 0.52 | 246.5 |
| Operators/Backend | 0.2099 | 99.5 |
| Compiler/Optimization | 0.0823 | 39 |
| Docs | 0.0527 | 25 |
| Config/Entrypoint | 0.0471 | 22.3333 |
| Other | 0.0443 | 21 |
| Tests/Bench | 0.0225 | 10.6667 |
| Build/Release | 0.0148 | 7 |
| Hardware Adaptation | 0.0063 | 3 |

### 2) 根因层次与 symptom 的关联强度（该项目）

- Cramer's V：**0.274**（chi-square=283.8）

### 3) 该项目内最强的层次偏好（lift>=1.25，symptom样本>=30，Top 12）

| symptom | layer | lift | symptom_bug_count |
| --- | --- | --- | --- |
| Build/Compilation Error | Build/Release | 5.8519 | 81 |
| API/argument parsing Error | Config/Entrypoint | 2.9478 | 60 |
| Build/Compilation Error | Other | 2.5079 | 81 |
| Build/Compilation Error | Hardware Adaptation | 1.9506 | 81 |
| Build/Compilation Error | Docs | 1.8726 | 81 |
| Incorrect/Inaccuracy Output | Tests/Bench | 1.6258 | 164 |
| Performance/Memory Issue | Config/Entrypoint | 1.4149 | 35 |
| API/argument parsing Error | Other | 1.3794 | 60 |
| Performance/Memory Issue | Tests/Bench | 1.2696 | 35 |
| Runtime Crash | Scheduler/Runtime | 1.2651 | 38 |

## TGI

- 纳入统计 bug 数：**419**

### 1) 根因层次分布（该项目）

| layer | weighted_share | weighted_sum |
| --- | --- | --- |
| Scheduler/Runtime | 0.5561 | 233 |
| Other | 0.2327 | 97.5 |
| Config/Entrypoint | 0.0724 | 30.3333 |
| Build/Release | 0.0553 | 23.1667 |
| Tests/Bench | 0.035 | 14.6667 |
| Hardware Adaptation | 0.031 | 13 |
| Docs | 0.0127 | 5.3333 |
| Compiler/Optimization | 0.0048 | 2 |

### 2) 根因层次与 symptom 的关联强度（该项目）

- Cramer's V：**0.365**（chi-square=391.4）

### 3) 该项目内最强的层次偏好（lift>=1.25，symptom样本>=30，Top 12）

| symptom | layer | lift | symptom_bug_count |
| --- | --- | --- | --- |
| Build/Compilation Error | Build/Release | 6.3379 | 39 |
| Hardware/Backend Compatibility Issue | Hardware Adaptation | 5.6702 | 36 |
| API/argument parsing Error | Docs | 4.2631 | 43 |
| Hardware/Backend Compatibility Issue | Build/Release | 2.512 | 36 |
| Performance/Memory Issue | Config/Entrypoint | 2.4301 | 36 |
| Build/Compilation Error | Hardware Adaptation | 2.2038 | 39 |
| Hardware/Backend Compatibility Issue | Compiler/Optimization | 1.9398 | 36 |
| Incorrect/Inaccuracy Output | Compiler/Optimization | 1.8705 | 112 |
| Performance/Memory Issue | Tests/Bench | 1.5871 | 36 |
| Model Loading Error | Scheduler/Runtime | 1.4786 | 60 |
| Incorrect/Inaccuracy Output | Tests/Bench | 1.4454 | 112 |
| API/argument parsing Error | Other | 1.4325 | 43 |

