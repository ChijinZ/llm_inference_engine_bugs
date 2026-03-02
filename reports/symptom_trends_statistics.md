# Bug症状时间趋势统计表

本表格展示了各LLM推理引擎的bug症状类型随时间推移的统计显著性变化趋势。

**说明:**
- p value < 0.001: 极显著趋势
- p value < 0.05: 显著趋势
- p value >= 0.05: 无显著趋势
- ↗: 上升趋势
- ↘: 下降趋势
- →: 无显著变化

## llama.cpp

| Bug Type | p value | Trend | Sample Size |
|----------|---------|-------|-------------|
| Incorrect/Inaccuracy Output | < 0.001 | ↗ | 791 |
| Build/Compilation Error | 0.43 | → | 475 |
| Runtime Crash | 0.06 | → | 315 |
| Performance/Memory Issue | 0.89 | → | 205 |
| API/argument parsing Error | 0.11 | → | 153 |
| Hardware/Backend Compatibility Issue | 0.011 | ↗ | 181 |
| Model Loading Error | 0.75 | → | 72 |
| Distributed Parallelism/Sharding Bug | 0.18 | → | 27 |
| Security Vulnerability | 0.14 | → | 12 |
| Other | 0.56 | → | 33 |

## vllm

| Bug Type | p value | Trend | Sample Size |
|----------|---------|-------|-------------|
| Incorrect/Inaccuracy Output | < 0.001 | ↗ | 926 |
| Build/Compilation Error | < 0.001 | ↗ | 418 |
| Runtime Crash | < 0.001 | ↗ | 489 |
| Performance/Memory Issue | < 0.001 | ↗ | 362 |
| API/argument parsing Error | < 0.001 | ↗ | 412 |
| Hardware/Backend Compatibility Issue | < 0.001 | ↗ | 304 |
| Model Loading Error | < 0.001 | ↗ | 261 |
| Distributed Parallelism/Sharding Bug | < 0.001 | ↗ | 260 |
| Security Vulnerability | 0.09 | → | 35 |
| Other | < 0.001 | ↗ | 142 |

## DeepSpeed

| Bug Type | p value | Trend | Sample Size |
|----------|---------|-------|-------------|
| Incorrect/Inaccuracy Output | 0.24 | → | 279 |
| Build/Compilation Error | 0.59 | → | 128 |
| Runtime Crash | 0.004 | ↗ | 136 |
| Performance/Memory Issue | 0.57 | → | 90 |
| API/argument parsing Error | 0.22 | → | 97 |
| Hardware/Backend Compatibility Issue | 0.018 | ↗ | 85 |
| Model Loading Error | 0.58 | → | 55 |
| Distributed Parallelism/Sharding Bug | 0.06 | → | 172 |
| Security Vulnerability | 0.76 | → | 17 |
| Other | 0.10 | → | 45 |

## mlc-llm

| Bug Type | p value | Trend | Sample Size |
|----------|---------|-------|-------------|
| Incorrect/Inaccuracy Output | 0.08 | → | 167 |
| Build/Compilation Error | 0.024 | ↘ | 81 |
| Runtime Crash | 0.33 | → | 63 |
| Performance/Memory Issue | 0.95 | → | 33 |
| API/argument parsing Error | 0.87 | → | 59 |
| Hardware/Backend Compatibility Issue | 0.45 | → | 25 |
| Model Loading Error | 0.92 | → | 18 |
| Distributed Parallelism/Sharding Bug | 0.76 | → | 17 |
| Security Vulnerability | N/A | → | 0 |
| Other | 0.82 | → | 13 |

## TensorRT-LLM

| Bug Type | p value | Trend | Sample Size |
|----------|---------|-------|-------------|
| Incorrect/Inaccuracy Output | < 0.001 | ↗ | 267 |
| Build/Compilation Error | 0.003 | ↗ | 75 |
| Runtime Crash | 0.007 | ↗ | 95 |
| Performance/Memory Issue | 0.001 | ↗ | 144 |
| API/argument parsing Error | 0.002 | ↗ | 74 |
| Hardware/Backend Compatibility Issue | 0.16 | → | 66 |
| Model Loading Error | 0.07 | → | 40 |
| Distributed Parallelism/Sharding Bug | 0.23 | → | 95 |
| Security Vulnerability | 0.23 | → | 11 |
| Other | 0.004 | ↗ | 100 |

## TGI

| Bug Type | p value | Trend | Sample Size |
|----------|---------|-------|-------------|
| Incorrect/Inaccuracy Output | 0.78 | → | 107 |
| Build/Compilation Error | 0.24 | → | 45 |
| Runtime Crash | 0.16 | → | 44 |
| Performance/Memory Issue | 0.58 | → | 37 |
| API/argument parsing Error | 0.55 | → | 58 |
| Hardware/Backend Compatibility Issue | 0.52 | → | 37 |
| Model Loading Error | 0.85 | → | 45 |
| Distributed Parallelism/Sharding Bug | 0.46 | → | 13 |
| Security Vulnerability | 0.13 | → | 9 |
| Other | 0.69 | → | 32 |

