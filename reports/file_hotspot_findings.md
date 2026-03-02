# 文件维度的发现（基于实验数据）

- 生成时间：2025-12-15 19:36:20
- 输入：`data/bug_file_distribution_weighted_alpha0.8*.json`、`data/bug_file_weights_per_issue_alpha0.8.json`、`data/filtered_bugs_with_diffs.json`

## 1) 全局热点文件与集中度（alpha=0.8 加权）

| file_count | weight_total | top10_share | top50_share | top200_share | gini |
| --- | --- | --- | --- | --- | --- |
| 5847 | 8805 | 0.0969 | 0.2399 | 0.4462 | 0.7766 |

### 全局 Top 20 热点文件

| rank | file_path | category | weighted_bug_sum | raw_bug_count |
| --- | --- | --- | --- | --- |
| 1 | llama.cpp | cpp_cuda_core | 146.3141 | 217 |
| 2 | vllm/config.py | config_interface | 119.162 | 225 |
| 3 | examples/server/server.cpp | examples_bench | 117.7085 | 163 |
| 4 | CMakeLists.txt | build_packaging | 83.9343 | 145 |
| 5 | ggml-cuda.cu | cpp_cuda_core | 81.1019 | 102 |
| 6 | deepspeed/runtime/engine.py | python_core | 78.3784 | 135 |
| 7 | ggml.c | cpp_cuda_core | 65.5385 | 104 |
| 8 | vllm/engine/arg_utils.py | config_interface | 57.0171 | 127 |
| 9 | src/llama.cpp | cpp_cuda_core | 51.886 | 78 |
| 10 | vllm/engine/llm_engine.py | python_core | 51.7853 | 111 |
| 11 | setup.py | build_packaging | 50.6357 | 86 |
| 12 | convert_hf_to_gguf.py | python_core | 50.202 | 71 |
| 13 | vllm/utils.py | python_core | 50.1631 | 101 |
| 14 | Makefile | build_packaging | 48.9794 | 93 |
| 15 | vllm/entrypoints/openai/api_server.py | config_interface | 46.9412 | 91 |
| 16 | deepspeed/runtime/zero/stage3.py | python_core | 44.4177 | 84 |
| 17 | ggml/src/ggml-vulkan/ggml-vulkan.cpp | cpp_cuda_core | 42.0067 | 58 |
| 18 | common/common.cpp | cpp_cuda_core | 41.7941 | 79 |
| 19 | vllm/v1/worker/gpu_model_runner.py | python_core | 41.3343 | 80 |
| 20 | tests/integration/test_lists/waives.txt | tests | 38.6409 | 115 |

## 2) 全局文件类别与文件扩展名分布（按权重和）

| category | weight | share |
| --- | --- | --- |
| python_core | 3821.4451 | 0.434 |
| cpp_cuda_core | 1620.0783 | 0.184 |
| tests | 765.7575 | 0.087 |
| examples_bench | 618.497 | 0.0702 |
| other | 569.4175 | 0.0647 |
| config_interface | 563.648 | 0.064 |
| build_packaging | 314.576 | 0.0357 |
| docs | 219.2489 | 0.0249 |
| ci_cd | 187.9805 | 0.0213 |
| tooling | 124.3511 | 0.0141 |

Top 扩展名：

| ext | weight | share |
| --- | --- | --- |
| .py | 5276.5401 | 0.5993 |
| .cpp | 1174.2665 | 0.1334 |
| .txt | 322.6042 | 0.0366 |
| .cu | 286.3953 | 0.0325 |
| .h | 197.7375 | 0.0225 |
| .c | 168.4089 | 0.0191 |
| .yml | 156.8117 | 0.0178 |
| .md | 144.1573 | 0.0164 |
| .cc | 136.0972 | 0.0155 |
| (no_ext) | 135.0221 | 0.0153 |
| .sh | 103.7517 | 0.0118 |
| .rs | 85.168 | 0.0097 |

## 3) 各项目热点“集中度”与 Top 目录（按权重和）

| project | bugs_with_diff | file_count | top10_share | top50_share | gini |
| --- | --- | --- | --- | --- | --- |
| ggml-org/llama.cpp | 2264 | 950 | 0.3059 | 0.5938 | 0.8214 |
| deepspeedai/DeepSpeed | 1103 | 734 | 0.2959 | 0.5713 | 0.7748 |
| huggingface/text-generation-inference | 426 | 430 | 0.269 | 0.6195 | 0.7398 |
| mlc-ai/mlc-llm | 476 | 493 | 0.2539 | 0.5469 | 0.7096 |
| NVIDIA/TensorRT-LLM | 928 | 1133 | 0.2118 | 0.4348 | 0.7484 |
| vllm-project/vllm | 3608 | 2150 | 0.1367 | 0.3255 | 0.7458 |

各项目 Top 目录（每项目取前 6）：

| project | top_dir | share_in_project | weight |
| --- | --- | --- | --- |
| ggml-org/llama.cpp | (root) | 0.3404 | 770.5652 |
| ggml-org/llama.cpp | ggml | 0.206 | 466.4437 |
| ggml-org/llama.cpp | examples | 0.1865 | 422.1841 |
| ggml-org/llama.cpp | src | 0.0825 | 186.8618 |
| ggml-org/llama.cpp | common | 0.0551 | 124.7425 |
| ggml-org/llama.cpp | .github | 0.028 | 63.326 |
| vllm-project/vllm | vllm | 0.689 | 2485.8001 |
| vllm-project/vllm | tests | 0.0999 | 360.4837 |
| vllm-project/vllm | (root) | 0.0508 | 183.3131 |
| vllm-project/vllm | csrc | 0.0399 | 144.0761 |
| vllm-project/vllm | benchmarks | 0.0251 | 90.4414 |
| vllm-project/vllm | .buildkite | 0.0205 | 73.849 |
| deepspeedai/DeepSpeed | deepspeed | 0.6434 | 709.6847 |
| deepspeedai/DeepSpeed | tests | 0.0778 | 85.865 |
| deepspeedai/DeepSpeed | csrc | 0.0699 | 77.0508 |
| deepspeedai/DeepSpeed | docs | 0.0494 | 54.4629 |
| deepspeedai/DeepSpeed | op_builder | 0.0486 | 53.6166 |
| deepspeedai/DeepSpeed | .github | 0.0412 | 45.3994 |
| mlc-ai/mlc-llm | python | 0.3978 | 189.3654 |
| mlc-ai/mlc-llm | cpp | 0.3125 | 148.7538 |
| mlc-ai/mlc-llm | mlc_llm | 0.1291 | 61.456 |
| mlc-ai/mlc-llm | docs | 0.0414 | 19.7284 |
| mlc-ai/mlc-llm | android | 0.0279 | 13.3009 |
| mlc-ai/mlc-llm | (root) | 0.0226 | 10.7617 |
| NVIDIA/TensorRT-LLM | tensorrt_llm | 0.4159 | 385.9708 |
| NVIDIA/TensorRT-LLM | tests | 0.2572 | 238.6675 |
| NVIDIA/TensorRT-LLM | cpp | 0.1965 | 182.3563 |
| NVIDIA/TensorRT-LLM | examples | 0.0349 | 32.3784 |
| NVIDIA/TensorRT-LLM | jenkins | 0.0327 | 30.3763 |
| NVIDIA/TensorRT-LLM | docker | 0.0144 | 13.4036 |
| huggingface/text-generation-inference | server | 0.5688 | 242.3072 |
| huggingface/text-generation-inference | router | 0.1386 | 59.0598 |
| huggingface/text-generation-inference | (root) | 0.0714 | 30.4129 |
| huggingface/text-generation-inference | backends | 0.0464 | 19.7849 |
| huggingface/text-generation-inference | launcher | 0.045 | 19.1771 |
| huggingface/text-generation-inference | integration-tests | 0.045 | 19.1615 |

## 4) 跨项目共享热点文件（同名相对路径，出现于 ≥3 个项目）

| file_path | project_count | projects | combined_weight_sum | category |
| --- | --- | --- | --- | --- |
| CMakeLists.txt | 3 | ggml-org/llama.cpp, mlc-ai/mlc-llm, vllm-project/vllm | 83.9343 | build_packaging |
| setup.py | 3 | NVIDIA/TensorRT-LLM, deepspeedai/DeepSpeed, vllm-project/vllm | 50.6357 | build_packaging |
| Dockerfile | 3 | deepspeedai/DeepSpeed, huggingface/text-generation-inference, vllm-project/vllm | 27.2246 | other |
| README.md | 6 | NVIDIA/TensorRT-LLM, deepspeedai/DeepSpeed, ggml-org/llama.cpp, huggingface/text-generation-inference, mlc-ai/mlc-llm, vllm-project/vllm | 20.7823 | docs |
| requirements.txt | 4 | NVIDIA/TensorRT-LLM, deepspeedai/DeepSpeed, ggml-org/llama.cpp, vllm-project/vllm | 14.493 | other |
| pyproject.toml | 4 | NVIDIA/TensorRT-LLM, ggml-org/llama.cpp, mlc-ai/mlc-llm, vllm-project/vllm | 6.6602 | build_packaging |
| .pre-commit-config.yaml | 4 | NVIDIA/TensorRT-LLM, deepspeedai/DeepSpeed, huggingface/text-generation-inference, vllm-project/vllm | 6.1183 | config_interface |
| .gitignore | 5 | NVIDIA/TensorRT-LLM, deepspeedai/DeepSpeed, ggml-org/llama.cpp, huggingface/text-generation-inference, vllm-project/vllm | 5.1102 | other |
| CONTRIBUTING.md | 3 | deepspeedai/DeepSpeed, huggingface/text-generation-inference, vllm-project/vllm | 1.1646 | docs |

## 5) 症状 → 文件：哪些文件最“承载”某类问题？

- 能匹配 symptom 的 per-issue 记录数：**8,805/8,805**
- 统计的症状（按频次 Top6）：Incorrect/Inaccuracy Output, Build/Compilation Error, Runtime Crash, Performance/Memory Issue, API/argument parsing Error, Hardware/Backend Compatibility Issue

### Incorrect/Inaccuracy Output

Top 文件（按权重和）：

| file_path | category | weight_sum | share |
| --- | --- | --- | --- |
| llama.cpp | cpp_cuda_core | 76.6025 | 0.0304 |
| examples/server/server.cpp | examples_bench | 51.808 | 0.0206 |
| src/llama.cpp | cpp_cuda_core | 29.3564 | 0.0117 |
| vllm/config.py | config_interface | 28.9226 | 0.0115 |
| convert_hf_to_gguf.py | python_core | 26.7724 | 0.0106 |
| deepspeed/runtime/engine.py | python_core | 21.2336 | 0.0084 |
| vllm/engine/llm_engine.py | python_core | 20.8282 | 0.0083 |
| src/llama-model.cpp | cpp_cuda_core | 20.7247 | 0.0082 |
| ggml-cuda.cu | cpp_cuda_core | 20.6667 | 0.0082 |
| vllm/v1/worker/gpu_model_runner.py | python_core | 18.9863 | 0.0075 |

类别分布（按权重和）：

| category | weight_sum | share |
| --- | --- | --- |
| python_core | 1111.2688 | 0.4417 |
| cpp_cuda_core | 588.574 | 0.2339 |
| examples_bench | 250.0761 | 0.0994 |
| tests | 193.3259 | 0.0768 |
| config_interface | 140.4435 | 0.0558 |
| other | 107.358 | 0.0427 |

### Build/Compilation Error

Top 文件（按权重和）：

| file_path | category | weight_sum | share |
| --- | --- | --- | --- |
| CMakeLists.txt | build_packaging | 66.2836 | 0.0546 |
| Makefile | build_packaging | 37.9314 | 0.0313 |
| setup.py | build_packaging | 36.2842 | 0.0299 |
| .github/workflows/build.yml | ci_cd | 28.3091 | 0.0233 |
| Dockerfile | other | 18.6232 | 0.0154 |
| op_builder/builder.py | python_core | 18.4211 | 0.0152 |
| ggml.c | cpp_cuda_core | 18.184 | 0.015 |
| ggml-cuda.cu | cpp_cuda_core | 17.1533 | 0.0141 |
| ggml/src/CMakeLists.txt | build_packaging | 16.7537 | 0.0138 |
| docker/Dockerfile | other | 12.072 | 0.01 |

类别分布（按权重和）：

| category | weight_sum | share |
| --- | --- | --- |
| cpp_cuda_core | 245.4323 | 0.2023 |
| build_packaging | 233.3256 | 0.1924 |
| python_core | 219.3989 | 0.1809 |
| other | 205.0319 | 0.169 |
| ci_cd | 100.3461 | 0.0827 |
| tests | 65.1376 | 0.0537 |

### Runtime Crash

Top 文件（按权重和）：

| file_path | category | weight_sum | share |
| --- | --- | --- | --- |
| examples/server/server.cpp | examples_bench | 21.713 | 0.0192 |
| llama.cpp | cpp_cuda_core | 17.8272 | 0.0157 |
| vllm/config.py | config_interface | 14.6556 | 0.0129 |
| ggml-cuda.cu | cpp_cuda_core | 13.3667 | 0.0118 |
| ggml.c | cpp_cuda_core | 12.3741 | 0.0109 |
| deepspeed/runtime/engine.py | python_core | 9.8018 | 0.0087 |
| vllm/engine/llm_engine.py | python_core | 8.4667 | 0.0075 |
| vllm/utils.py | python_core | 8.4 | 0.0074 |
| cpp/llm_chat.cc | cpp_cuda_core | 7.5333 | 0.0067 |
| ggml/src/ggml-vulkan/ggml-vulkan.cpp | cpp_cuda_core | 7.4667 | 0.0066 |

类别分布（按权重和）：

| category | weight_sum | share |
| --- | --- | --- |
| python_core | 559.744 | 0.4945 |
| cpp_cuda_core | 257.0976 | 0.2271 |
| examples_bench | 92.0532 | 0.0813 |
| config_interface | 65.428 | 0.0578 |
| tests | 60.8985 | 0.0538 |
| other | 53.6725 | 0.0474 |

### Performance/Memory Issue

Top 文件（按权重和）：

| file_path | category | weight_sum | share |
| --- | --- | --- | --- |
| llama.cpp | cpp_cuda_core | 21.0532 | 0.0243 |
| ggml-cuda.cu | cpp_cuda_core | 17.9291 | 0.0207 |
| vllm/config.py | config_interface | 14.4562 | 0.0167 |
| vllm/v1/worker/gpu_model_runner.py | python_core | 9.9552 | 0.0115 |
| tests/integration/defs/accuracy/test_llm_api_pytorch.py | tests | 9.6184 | 0.0111 |
| vllm/utils.py | python_core | 8.758 | 0.0101 |
| ggml.c | cpp_cuda_core | 8.7094 | 0.01 |
| deepspeed/runtime/zero/stage3.py | python_core | 8.6285 | 0.0099 |
| examples/server/server.cpp | examples_bench | 8.4963 | 0.0098 |
| ggml-alloc.c | cpp_cuda_core | 8.3 | 0.0096 |

类别分布（按权重和）：

| category | weight_sum | share |
| --- | --- | --- |
| python_core | 390.3653 | 0.4497 |
| cpp_cuda_core | 200.1342 | 0.2306 |
| tests | 106.7014 | 0.1229 |
| examples_bench | 59.2967 | 0.0683 |
| config_interface | 49.3815 | 0.0569 |
| other | 29.2927 | 0.0337 |

### API/argument parsing Error

Top 文件（按权重和）：

| file_path | category | weight_sum | share |
| --- | --- | --- | --- |
| vllm/engine/arg_utils.py | config_interface | 23.3568 | 0.0277 |
| vllm/entrypoints/openai/protocol.py | config_interface | 20.8527 | 0.0247 |
| examples/server/server.cpp | examples_bench | 19.6194 | 0.0233 |
| vllm/config.py | config_interface | 17.8339 | 0.0212 |
| vllm/entrypoints/openai/api_server.py | config_interface | 14.7531 | 0.0175 |
| common/common.cpp | cpp_cuda_core | 11.5333 | 0.0137 |
| vllm/utils.py | python_core | 10.8059 | 0.0128 |
| vllm/entrypoints/openai/serving_chat.py | config_interface | 9.3669 | 0.0111 |
| benchmarks/backend_request_func.py | examples_bench | 9.1017 | 0.0108 |
| vllm/entrypoints/chat_utils.py | config_interface | 8.4667 | 0.01 |

类别分布（按权重和）：

| category | weight_sum | share |
| --- | --- | --- |
| python_core | 350.4326 | 0.4157 |
| config_interface | 165.7389 | 0.1966 |
| examples_bench | 100.634 | 0.1194 |
| tests | 71.6527 | 0.085 |
| cpp_cuda_core | 68.0833 | 0.0808 |
| other | 31.5159 | 0.0374 |

### Hardware/Backend Compatibility Issue

Top 文件（按权重和）：

| file_path | category | weight_sum | share |
| --- | --- | --- | --- |
| vllm/config.py | config_interface | 12.7442 | 0.0185 |
| ggml-cuda.cu | cpp_cuda_core | 9.9667 | 0.0144 |
| setup.py | build_packaging | 9.839 | 0.0143 |
| ggml/src/ggml-vulkan/ggml-vulkan.cpp | cpp_cuda_core | 8.9333 | 0.0129 |
| ggml-sycl.cpp | cpp_cuda_core | 8.9 | 0.0129 |
| vllm/engine/arg_utils.py | config_interface | 7.7749 | 0.0113 |
| vllm/platforms/cuda.py | python_core | 7.522 | 0.0109 |
| vllm/utils.py | python_core | 7.3234 | 0.0106 |
| ggml-metal.m | cpp_cuda_core | 7.1538 | 0.0104 |
| CMakeLists.txt | build_packaging | 6.8453 | 0.0099 |

类别分布（按权重和）：

| category | weight_sum | share |
| --- | --- | --- |
| python_core | 275.8863 | 0.3998 |
| cpp_cuda_core | 142.8267 | 0.207 |
| other | 86.1032 | 0.1248 |
| tests | 56.811 | 0.0823 |
| config_interface | 34.3146 | 0.0497 |
| build_packaging | 33.4713 | 0.0485 |

## 6) 解释边界

- 文件类别是基于路径/扩展名的启发式规则，用于宏观结构洞察与测试优先级，不等价于语义根因 taxonomy。
- symptom 来自 LLM 分类，建议将“症状→热点文件”用于定位/回归测试选点，而不是单条 bug 的确定性归因。
