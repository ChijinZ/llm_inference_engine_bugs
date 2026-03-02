# Bug症状时间趋势统计表（汇总）

| Engine | Bug Type | p value | Trend | Sample Size |
|--------|----------|---------|-------|-------------|
| llama.cpp | Incorrect/Inaccuracy Output | < 0.001 | ↗ | 791 |
| llama.cpp | Build/Compilation Error | 0.43 | → | 475 |
| llama.cpp | Runtime Crash | 0.06 | → | 315 |
| llama.cpp | Performance/Memory Issue | 0.89 | → | 205 |
| llama.cpp | API/argument parsing Error | 0.11 | → | 153 |
| llama.cpp | Hardware/Backend Compatibility Issue | 0.011 | ↗ | 181 |
| llama.cpp | Model Loading Error | 0.75 | → | 72 |
| llama.cpp | Distributed Parallelism/Sharding Bug | 0.18 | → | 27 |
| llama.cpp | Security Vulnerability | 0.14 | → | 12 |
| llama.cpp | Other | 0.56 | → | 33 |
| vllm | Incorrect/Inaccuracy Output | < 0.001 | ↗ | 926 |
| vllm | Build/Compilation Error | < 0.001 | ↗ | 418 |
| vllm | Runtime Crash | < 0.001 | ↗ | 489 |
| vllm | Performance/Memory Issue | < 0.001 | ↗ | 362 |
| vllm | API/argument parsing Error | < 0.001 | ↗ | 412 |
| vllm | Hardware/Backend Compatibility Issue | < 0.001 | ↗ | 304 |
| vllm | Model Loading Error | < 0.001 | ↗ | 261 |
| vllm | Distributed Parallelism/Sharding Bug | < 0.001 | ↗ | 260 |
| vllm | Security Vulnerability | 0.09 | → | 35 |
| vllm | Other | < 0.001 | ↗ | 142 |
| DeepSpeed | Incorrect/Inaccuracy Output | 0.24 | → | 279 |
| DeepSpeed | Build/Compilation Error | 0.59 | → | 128 |
| DeepSpeed | Runtime Crash | 0.004 | ↗ | 136 |
| DeepSpeed | Performance/Memory Issue | 0.57 | → | 90 |
| DeepSpeed | API/argument parsing Error | 0.22 | → | 97 |
| DeepSpeed | Hardware/Backend Compatibility Issue | 0.018 | ↗ | 85 |
| DeepSpeed | Model Loading Error | 0.58 | → | 55 |
| DeepSpeed | Distributed Parallelism/Sharding Bug | 0.06 | → | 172 |
| DeepSpeed | Security Vulnerability | 0.76 | → | 17 |
| DeepSpeed | Other | 0.10 | → | 45 |
| mlc-llm | Incorrect/Inaccuracy Output | 0.08 | → | 167 |
| mlc-llm | Build/Compilation Error | 0.024 | ↘ | 81 |
| mlc-llm | Runtime Crash | 0.33 | → | 63 |
| mlc-llm | Performance/Memory Issue | 0.95 | → | 33 |
| mlc-llm | API/argument parsing Error | 0.87 | → | 59 |
| mlc-llm | Hardware/Backend Compatibility Issue | 0.45 | → | 25 |
| mlc-llm | Model Loading Error | 0.92 | → | 18 |
| mlc-llm | Distributed Parallelism/Sharding Bug | 0.76 | → | 17 |
| mlc-llm | Security Vulnerability | N/A | → | 0 |
| mlc-llm | Other | 0.82 | → | 13 |
| TensorRT-LLM | Incorrect/Inaccuracy Output | < 0.001 | ↗ | 267 |
| TensorRT-LLM | Build/Compilation Error | 0.003 | ↗ | 75 |
| TensorRT-LLM | Runtime Crash | 0.007 | ↗ | 95 |
| TensorRT-LLM | Performance/Memory Issue | 0.001 | ↗ | 144 |
| TensorRT-LLM | API/argument parsing Error | 0.002 | ↗ | 74 |
| TensorRT-LLM | Hardware/Backend Compatibility Issue | 0.16 | → | 66 |
| TensorRT-LLM | Model Loading Error | 0.07 | → | 40 |
| TensorRT-LLM | Distributed Parallelism/Sharding Bug | 0.23 | → | 95 |
| TensorRT-LLM | Security Vulnerability | 0.23 | → | 11 |
| TensorRT-LLM | Other | 0.004 | ↗ | 100 |
| TGI | Incorrect/Inaccuracy Output | 0.78 | → | 107 |
| TGI | Build/Compilation Error | 0.24 | → | 45 |
| TGI | Runtime Crash | 0.16 | → | 44 |
| TGI | Performance/Memory Issue | 0.58 | → | 37 |
| TGI | API/argument parsing Error | 0.55 | → | 58 |
| TGI | Hardware/Backend Compatibility Issue | 0.52 | → | 37 |
| TGI | Model Loading Error | 0.85 | → | 45 |
| TGI | Distributed Parallelism/Sharding Bug | 0.46 | → | 13 |
| TGI | Security Vulnerability | 0.13 | → | 9 |
| TGI | Other | 0.69 | → | 32 |
