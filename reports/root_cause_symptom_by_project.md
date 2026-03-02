# 按项目划分的根因层次分布及其与外显表现的联系

- 生成时间：2025-12-16 20:10:08
- 输入：`data/final_bug_results_with_root_cause_completed_symptom.json`

口径：fixed+merged 且具备 symptom+root_causes，并排除 Feature Request；每个 bug 对 root_causes 均分计权。

- 总记录数：**25,361**；纳入统计：**8,798**

## 0) 项目概览

| project | included_bugs | top_layer |
| --- | --- | --- |
| vllm | 3605 | Scheduler/Runtime |
| llama.cpp | 2264 | Operators/Backend |
| DeepSpeed | 1101 | Scheduler/Runtime |
| TensorRT-LLM | 927 | Hardware Adaptation |
| mlc-llm | 476 | Scheduler/Runtime |
| TGI | 425 | Scheduler/Runtime |

## vllm

- 纳入统计 bug 数：**3,605**

### 1) 根因层次分布（该项目）

| layer | weighted_share | weighted_sum |
| --- | --- | --- |
| Scheduler/Runtime | 0.5633 | 2030.6667 |
| Config/Entrypoint | 0.141 | 508.1667 |
| Tests/Bench | 0.098 | 353.3333 |
| Other | 0.0473 | 170.5 |
| Compiler/Optimization | 0.0442 | 159.3333 |
| Hardware Adaptation | 0.0437 | 157.6667 |
| Build/Release | 0.0284 | 102.3333 |
| Operators/Backend | 0.0176 | 63.5 |
| Docs | 0.0165 | 59.5 |

### 2) 根因层次与 symptom 的关联强度（该项目）

- Cramer's V：**0.314**（chi-square=2845.0）

### 3) 该项目内最强的层次偏好（lift>=1.25，symptom样本>=30，Top 12）

| symptom | layer | lift | symptom_bug_count |
| --- | --- | --- | --- |
| Build/Compilation Error | Build/Release | 6.0694 | 415 |
| Build/Compilation Error | Other | 3.8211 | 415 |
| Security vulnerability | Other | 3.4233 | 35 |
| Hardware/Backend Compatibility Issue | Hardware Adaptation | 2.7382 | 302 |
| API/argument parsing Error | Config/Entrypoint | 2.6035 | 411 |
| Hardware/Backend Compatibility Issue | Compiler/Optimization | 2.4474 | 302 |
| Build/Compilation Error | Docs | 2.3359 | 415 |
| Build/Compilation Error | Operators/Backend | 2.3256 | 415 |
| Build/Compilation Error | Hardware Adaptation | 2.0294 | 415 |
| Build/Compilation Error | Compiler/Optimization | 1.8355 | 415 |
| Security vulnerability | Docs | 1.7311 | 35 |
| Runtime Crash | Compiler/Optimization | 1.5951 | 487 |

## llama.cpp

- 纳入统计 bug 数：**2,264**

### 1) 根因层次分布（该项目）

| layer | weighted_share | weighted_sum |
| --- | --- | --- |
| Operators/Backend | 0.4716 | 1067.6667 |
| Hardware Adaptation | 0.1914 | 433.3333 |
| Scheduler/Runtime | 0.09 | 203.8333 |
| Config/Entrypoint | 0.089 | 201.5 |
| Build/Release | 0.0799 | 180.8333 |
| Other | 0.0515 | 116.5 |
| Tests/Bench | 0.0177 | 40 |
| Docs | 0.0062 | 14 |
| Compiler/Optimization | 0.0028 | 6.3333 |

### 2) 根因层次与 symptom 的关联强度（该项目）

- Cramer's V：**0.275**（chi-square=1366.1）

### 3) 该项目内最强的层次偏好（lift>=1.25，symptom样本>=30，Top 12）

| symptom | layer | lift | symptom_bug_count |
| --- | --- | --- | --- |
| Model Loading Error | Scheduler/Runtime | 5.3993 | 72 |
| API/argument parsing Error | Docs | 5.3195 | 152 |
| Build/Compilation Error | Build/Release | 3.8438 | 475 |
| Build/Compilation Error | Other | 2.7616 | 475 |
| API/argument parsing Error | Config/Entrypoint | 2.6365 | 152 |
| Hardware/Backend Compatibility Issue | Hardware Adaptation | 2.4323 | 179 |
| Build/Compilation Error | Docs | 2.0427 | 475 |
| Performance/Memory Issue | Tests/Bench | 1.6566 | 205 |
| Performance/Memory Issue | Hardware Adaptation | 1.5631 | 205 |
| Incorrect/Inaccuracy Output | Compiler/Optimization | 1.5083 | 790 |
| API/argument parsing Error | Scheduler/Runtime | 1.4615 | 152 |
| API/argument parsing Error | Tests/Bench | 1.3033 | 152 |

## DeepSpeed

- 纳入统计 bug 数：**1,101**

### 1) 根因层次分布（该项目）

| layer | weighted_share | weighted_sum |
| --- | --- | --- |
| Scheduler/Runtime | 0.6894 | 759 |
| Operators/Backend | 0.0581 | 64 |
| Tests/Bench | 0.0571 | 62.8333 |
| Docs | 0.0562 | 61.8333 |
| Other | 0.0445 | 49 |
| Hardware Adaptation | 0.0318 | 35 |
| Compiler/Optimization | 0.0247 | 27.1667 |
| Config/Entrypoint | 0.0203 | 22.3333 |
| Build/Release | 0.018 | 19.8333 |

### 2) 根因层次与 symptom 的关联强度（该项目）

- Cramer's V：**0.339**（chi-square=1012.4）

### 3) 该项目内最强的层次偏好（lift>=1.25，symptom样本>=30，Top 12）

| symptom | layer | lift | symptom_bug_count |
| --- | --- | --- | --- |
| Build/Compilation Error | Build/Release | 6.2652 | 127 |
| Build/Compilation Error | Other | 3.5385 | 127 |
| Hardware/Backend Compatibility Issue | Other | 3.5193 | 83 |
| Build/Compilation Error | Hardware Adaptation | 3.0136 | 127 |
| API/argument parsing Error | Config/Entrypoint | 2.9719 | 94 |
| Hardware/Backend Compatibility Issue | Hardware Adaptation | 2.7793 | 83 |
| Build/Compilation Error | Compiler/Optimization | 2.4465 | 127 |
| Hardware/Backend Compatibility Issue | Build/Release | 2.3409 | 83 |
| Hardware/Backend Compatibility Issue | Compiler/Optimization | 2.1159 | 83 |
| Build/Compilation Error | Operators/Backend | 1.8964 | 127 |
| Incorrect/Inaccuracy Output | Docs | 1.8106 | 277 |
| Incorrect/Inaccuracy Output | Config/Entrypoint | 1.5424 | 277 |

## TensorRT-LLM

- 纳入统计 bug 数：**927**

### 1) 根因层次分布（该项目）

| layer | weighted_share | weighted_sum |
| --- | --- | --- |
| Hardware Adaptation | 0.5867 | 543.8333 |
| Tests/Bench | 0.2636 | 244.3333 |
| Other | 0.052 | 48.1667 |
| Scheduler/Runtime | 0.0367 | 34 |
| Config/Entrypoint | 0.0273 | 25.3333 |
| Build/Release | 0.014 | 13 |
| Docs | 0.0122 | 11.3333 |
| Compiler/Optimization | 0.0076 | 7 |

### 2) 根因层次与 symptom 的关联强度（该项目）

- Cramer's V：**0.406**（chi-square=1069.7）

### 3) 该项目内最强的层次偏好（lift>=1.25，symptom样本>=30，Top 12）

| symptom | layer | lift | symptom_bug_count |
| --- | --- | --- | --- |
| Build/Compilation Error | Build/Release | 10.3344 | 69 |
| Build/Compilation Error | Other | 4.7882 | 69 |
| Build/Compilation Error | Compiler/Optimization | 3.8385 | 69 |
| Build/Compilation Error | Scheduler/Runtime | 2.9636 | 69 |
| API/argument parsing Error | Config/Entrypoint | 2.9622 | 70 |
| Model Loading Error | Docs | 2.2721 | 36 |
| Hardware/Backend Compatibility Issue | Other | 1.8043 | 64 |
| Runtime Crash | Compiler/Optimization | 1.5222 | 87 |
| Performance/Memory Issue | Tests/Bench | 1.4561 | 142 |
| Distributed Parallelism/Sharding Bug | Compiler/Optimization | 1.394 | 95 |
| Runtime Crash | Scheduler/Runtime | 1.358 | 87 |
| Model Loading Error | Config/Entrypoint | 1.3553 | 36 |

## mlc-llm

- 纳入统计 bug 数：**476**

### 1) 根因层次分布（该项目）

| layer | weighted_share | weighted_sum |
| --- | --- | --- |
| Scheduler/Runtime | 0.5179 | 246.5 |
| Operators/Backend | 0.209 | 99.5 |
| Compiler/Optimization | 0.0854 | 40.6667 |
| Docs | 0.0525 | 25 |
| Config/Entrypoint | 0.0476 | 22.6667 |
| Other | 0.0441 | 21 |
| Tests/Bench | 0.0224 | 10.6667 |
| Build/Release | 0.0147 | 7 |
| Hardware Adaptation | 0.0063 | 3 |

### 2) 根因层次与 symptom 的关联强度（该项目）

- Cramer's V：**0.228**（chi-square=198.2）

### 3) 该项目内最强的层次偏好（lift>=1.25，symptom样本>=30，Top 12）

| symptom | layer | lift | symptom_bug_count |
| --- | --- | --- | --- |
| Build/Compilation Error | Build/Release | 5.8765 | 81 |
| Build/Compilation Error | Hardware Adaptation | 3.9177 | 81 |
| Build/Compilation Error | Other | 2.5185 | 81 |
| API/argument parsing Error | Config/Entrypoint | 2.0517 | 58 |
| Incorrect/Inaccuracy Output | Tests/Bench | 1.7814 | 167 |
| Build/Compilation Error | Docs | 1.4104 | 81 |
| Incorrect/Inaccuracy Output | Compiler/Optimization | 1.3784 | 167 |
| Runtime Crash | Other | 1.3192 | 63 |
| Build/Compilation Error | Config/Entrypoint | 1.2963 | 81 |

## TGI

- 纳入统计 bug 数：**425**

### 1) 根因层次分布（该项目）

| layer | weighted_share | weighted_sum |
| --- | --- | --- |
| Scheduler/Runtime | 0.5576 | 237 |
| Other | 0.231 | 98.1667 |
| Config/Entrypoint | 0.0722 | 30.6667 |
| Build/Release | 0.0545 | 23.1667 |
| Tests/Bench | 0.0369 | 15.6667 |
| Hardware Adaptation | 0.0306 | 13 |
| Docs | 0.0125 | 5.3333 |
| Compiler/Optimization | 0.0047 | 2 |

### 2) 根因层次与 symptom 的关联强度（该项目）

- Cramer's V：**0.411**（chi-square=502.9）

### 3) 该项目内最强的层次偏好（lift>=1.25，symptom样本>=30，Top 12）

| symptom | layer | lift | symptom_bug_count |
| --- | --- | --- | --- |
| Hardware/Backend Compatibility Issue | Hardware Adaptation | 6.185 | 37 |
| Build/Compilation Error | Build/Release | 5.4357 | 45 |
| Hardware/Backend Compatibility Issue | Build/Release | 2.6444 | 37 |
| Incorrect/Inaccuracy Output | Compiler/Optimization | 1.986 | 107 |
| Incorrect/Inaccuracy Output | Tests/Bench | 1.9437 | 107 |
| Hardware/Backend Compatibility Issue | Compiler/Optimization | 1.9144 | 37 |
| Performance/Memory Issue | Config/Entrypoint | 1.8728 | 37 |
| API/argument parsing Error | Docs | 1.8319 | 58 |
| Runtime Crash | Docs | 1.8111 | 44 |
| Build/Compilation Error | Other | 1.6035 | 45 |
| Runtime Crash | Config/Entrypoint | 1.5749 | 44 |
| Performance/Memory Issue | Tests/Bench | 1.4664 | 37 |

