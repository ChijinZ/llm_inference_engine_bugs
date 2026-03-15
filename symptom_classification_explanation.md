# Bug症状分类方式说明

## 一、实际数据中使用的分类方式

### 1. 分类方法：GPT模型自动分类

实际数据文件 `final_bug_results_with_root_cause_completed_symptom.json` 中的症状分类是通过 **GPT模型（GPT-5-nano）** 自动分类得到的。

**分类代码位置**：`scripts/classifier.py`

### 2. 预定义的10个症状类别

```python
PRE_CALCULATED_SYMPTOMS = [
    "Security vulnerability",           # 安全漏洞
    "Runtime Crash",                    # 运行时崩溃
    "Incorrect/Inaccuracy Output",     # 输出不正确/不准确
    "Build/Compilation Error",         # 编译/构建错误
    "Model Loading Error",             # 模型加载错误
    "Hardware/Backend Compatibility Issue",  # 硬件/后端兼容性问题
    "Performance/Memory Issue",        # 性能/内存问题
    "Distributed Parallelism/Sharding Bug", # 分布式并行/分片bug
    "API/argument parsing Error",      # API/参数解析错误
    "Feature Request"                  # 功能请求（会被过滤）
]
```

### 3. 分类依据和流程

**输入信息**：
- Bug的 `title`（标题）
- Bug的 `description`（描述）
- Bug的 `reasoning_for_bug_related`（为什么是bug的推理）

**分类原则**（来自 `SYSTEM_PROMPT`）：
- **关注技术症状，而非根本原因**（Focus on the technical symptom, not the root cause）
- **严格遵循类别定义与排除规则**（见第四节完整定义）
- 安全漏洞在存在安全风险时优先级最高
- 必须从预定义类别中选择一个，或使用 "other: [suggestion]" 格式
- 保持分类一致性

**分类过程**：
1. 将bug的title、description和reasoning组合成提示词
2. 发送给GPT模型进行分类
3. GPT模型基于对bug技术特征的理解，选择最合适的症状类别
4. 如果预定义类别都不合适，返回 "other: [建议]" 格式

### 4. 统计结果

根据实际数据统计，各症状类别的分布：
- Incorrect/Inaccuracy Output: 2,532 (最多)
- Build/Compilation Error: 1,238
- Runtime Crash: 1,140
- Performance/Memory Issue: 898
- API/argument parsing Error: 852
- Hardware/Backend Compatibility Issue: 697
- Distributed Parallelism/Sharding Bug: 584
- Model Loading Error: 491
- Security vulnerability: 84

---

## 二、您提到的简单关键词分类方式

### 1. 分类方法：关键词匹配

这是一种**简化的关键词匹配方法**，在 `scripts/advanced_symptom_analysis.py` 中的 `infer_symptoms_from_text()` 函数中实现。

**代码位置**：`scripts/advanced_symptom_analysis.py` (第95-135行)

### 2. 分类规则

```python
def infer_symptoms_from_text(text: str) -> List[str]:
    """从文本中推断bug症状"""
    symptoms = []
    
    # 崩溃相关
    if any(word in text for word in ['crash', 'segmentation fault', 'segfault', 'core dump', 'aborted']):
        symptoms.append('Runtime Crash or Error')
    
    # 编译错误
    if any(word in text for word in ['compilation', 'compile', 'build error', 'linking', 'undefined reference']):
        symptoms.append('Build/Compilation Error')
    
    # 内存问题
    if any(word in text for word in ['memory', 'leak', 'out of memory', 'allocation', 'deallocation']):
        symptoms.append('Performance/Memory Issue')
    
    # 输出不正确
    if any(word in text for word in ['incorrect', 'wrong output', 'accuracy', 'precision', 'inaccuracy']):
        symptoms.append('Incorrect/Inaccuracy Output')
    
    # 加载问题
    if any(word in text for word in ['loading', 'load model', 'model loading', 'failed to load']):
        symptoms.append('Model Loading Error')
    
    # API问题
    if any(word in text for word in ['api', 'argument', 'parameter', 'parsing', 'invalid argument']):
        symptoms.append('API/argument parsing Error')
    
    # 硬件兼容性
    if any(word in text for word in ['cuda', 'gpu', 'hardware', 'compatibility', 'backend']):
        symptoms.append('Hardware/Backend Compatibility Issue')
    
    # 分布式
    if any(word in text for word in ['distributed', 'parallel', 'sharding', 'mpi', 'nccl']):
        symptoms.append('Distributed Parallelism/Sharding Bug')
    
    # 如果没有识别到症状，归类为其他
    if not symptoms:
        symptoms.append('Other')
    
    return symptoms
```

### 3. 分类依据

**依据**：简单的关键词匹配
- 在bug的title和description文本中搜索特定关键词
- 如果找到匹配的关键词，就归类到对应的症状类别
- 一个bug可能匹配多个类别（返回列表）

**优点**：
- 快速、简单
- 不需要API调用
- 规则明确，可解释性强

**缺点**：
- 准确性较低（可能误分类）
- 无法理解上下文
- 可能遗漏没有明显关键词的bug

### 4. 使用场景

这种关键词分类方式主要用于：
- **快速分析**：在 `scripts/advanced_symptom_analysis.py` 中用于趋势分析
- **备用方案**：当GPT分类不可用时作为fallback
- **初步筛选**：在正式分类前进行初步判断

---

## 三、两种方式的对比

| 特性 | GPT模型分类 | 关键词匹配分类 |
|------|------------|--------------|
| **准确性** | 高（理解上下文） | 低（简单匹配） |
| **速度** | 慢（需要API调用） | 快（本地处理） |
| **成本** | 高（API费用） | 低（无成本） |
| **可解释性** | 低（黑盒） | 高（规则明确） |
| **实际使用** | ✅ 数据文件中的分类 | ❌ 仅用于分析脚本 |

---

## 四、症状类别完整定义与边界（用于人工审核与标注）

以下定义用于明确各类别的判定标准与排除规则，分类器在 `SYSTEM_PROMPT` 中使用其精简版。

### 1️⃣ Security Vulnerability（安全漏洞）

**English Definition and Boundary**

A Security Vulnerability refers to any defect that introduces a potential security risk to the inference engine or its surrounding system. This includes unauthorized access, privilege escalation, remote code execution, arbitrary file access, injection attacks, sensitive data leakage, or exploitable input validation flaws. The defining characteristic of this category is the presence of a security implication, regardless of whether the issue also causes crashes or incorrect outputs. If an issue can be exploited to compromise confidentiality, integrity, or availability, it must be classified as a Security Vulnerability. This category overrides all others in ambiguous cases. Performance problems, runtime crashes, or incorrect outputs without security implications must not be included here.

**中文定义与边界**

安全漏洞是指任何可能为推理引擎或其运行环境引入安全风险的缺陷，包括未授权访问、权限提升、远程代码执行、任意文件访问、注入攻击、敏感数据泄露或可被利用的输入校验缺陷。该类别的核心判定标准是问题是否具有安全影响，而不论其是否同时导致崩溃或输出错误。只要缺陷可能破坏系统的机密性、完整性或可用性，就必须归入此类。在存在归类歧义时，该类别优先级最高。若问题仅为性能异常或运行错误且不涉及安全风险，则不得归入此类。

---

### 2️⃣ Runtime Crash（运行时崩溃）

**English Definition and Boundary**

A Runtime Crash refers to an abnormal termination of the program after inference execution has started. Typical cases include segmentation faults, core dumps, uncaught exceptions, fatal CUDA runtime errors, or any traceback that leads to process termination. The essential criterion is that the system has already entered the execution phase and then exits unexpectedly. Failures that occur before execution begins, such as compilation errors or model initialization failures, must not be classified here. If termination is caused purely by resource exhaustion, such as out-of-memory conditions, it should instead be classified under Performance or Memory Issues.

**中文定义与边界**

运行时崩溃是指程序在推理执行已经开始之后发生的异常终止，包括段错误、core dump、未捕获异常、致命的 CUDA 运行时错误或任何导致进程退出的异常 traceback。其核心判定标准是系统已进入执行阶段后异常退出。若错误发生在执行前阶段，如编译失败或模型加载失败，则不得归入此类。若终止的根本原因是资源耗尽（如内存溢出），则应归入性能或内存问题类别。

---

### 3️⃣ Incorrect / Inaccuracy Output（输出错误或不准确）

**English Definition and Boundary**

Incorrect or Inaccurate Output refers to cases where the program completes execution without crashing but produces incorrect, inconsistent, logically flawed, or numerically abnormal results. Examples include incorrect logits, unexpected token outputs, silent accuracy degradation, or NaN values that do not terminate the process. The defining feature is that the system runs to completion, yet the results are wrong. This category excludes crashes, performance degradation without correctness issues, and failures explicitly caused by distributed synchronization problems.

**中文定义与边界**

输出错误或不准确是指程序能够完整执行而未崩溃，但产生错误、不一致、逻辑异常或数值异常的结果，例如 logits 错误、token 输出异常、隐性精度下降或未导致进程终止的 NaN 值。其核心特征是系统正常运行但结果不正确。本类别不包括运行时崩溃、不影响结果正确性的性能下降，或明确由分布式同步问题导致的异常。

---

### 4️⃣ Build / Compilation Error（构建或编译错误）

**English Definition and Boundary**

A Build or Compilation Error refers to failures occurring before runtime during the system construction phase. This includes compiler errors, dependency conflicts, installation failures, CMake or NVCC errors, and toolchain incompatibilities that prevent successful build. The defining condition is that inference execution cannot begin due to construction failure. Runtime import errors occurring after installation should not automatically be classified here unless they stem directly from build misconfiguration.

**中文定义与边界**

构建或编译错误是指在系统运行前的构建阶段发生的失败，包括编译错误、依赖冲突、安装失败、CMake 或 NVCC 报错以及工具链不兼容等导致系统无法成功构建的问题。其核心条件是由于构建失败，推理执行无法开始。若为运行后阶段的导入异常，且并非构建配置错误所致，则不应归入此类。

---

### 5️⃣ Model Loading Error（模型加载错误）

**English Definition and Boundary**

A Model Loading Error refers to failures occurring during model initialization after successful build but before inference execution begins. This includes checkpoint incompatibility, tensor shape mismatches, missing keys in state dictionaries, tokenizer loading failures, or corrupted weight files. The boundary condition is that the error occurs strictly during the model loading phase. If inference has already started, the issue must not be categorized here.

**中文定义与边界**

模型加载错误是指在构建成功之后、推理执行开始之前的模型初始化阶段发生的异常，包括 checkpoint 不兼容、张量形状不匹配、state_dict 缺失键、tokenizer 加载失败或权重文件损坏等。其边界条件是错误必须发生在模型加载阶段。一旦推理流程已开始，则不得归入此类。

---

### 6️⃣ Hardware / Backend Compatibility Issue（硬件或后端兼容性问题）

**English Definition and Boundary**

Hardware or Backend Compatibility Issues describe failures strongly associated with specific hardware platforms or execution backends. Examples include CUDA version incompatibility, unsupported GPU architectures, ROCm or MPS backend failures, TensorRT-specific execution errors, or device-dependent anomalies. The defining characteristic is hardware specificity. Pure resource exhaustion or generic runtime crashes without hardware dependency should not be included.

**中文定义与边界**

硬件或后端兼容性问题是指与特定硬件平台或执行后端强相关的异常，例如 CUDA 版本不兼容、不支持的 GPU 架构、ROCm 或 MPS 后端错误、TensorRT 特定执行异常或仅在某类设备上出现的问题。其核心特征是硬件或后端依赖性。若问题不具备设备特定性，则不得归入此类。

---

### 7️⃣ Performance / Memory Issue（性能或内存问题）

**English Definition and Boundary**

Performance or Memory Issues refer to cases where the system remains operational but exhibits abnormal latency, throughput degradation, excessive memory consumption, memory leaks, or out-of-memory conditions. Even if an out-of-memory event eventually terminates execution, it belongs here if resource exhaustion is the primary symptom. Logical defects unrelated to resource usage must not be included.

**中文定义与边界**

性能或内存问题是指系统能够运行但存在明显延迟异常、吞吐下降、资源消耗异常、内存泄漏或内存/显存耗尽等情况。即便内存耗尽最终导致进程退出，只要资源异常是根本症状，仍应归入此类。与资源无关的逻辑缺陷不得归入本类别。

---

### 8️⃣ Distributed Parallelism / Sharding Bug（分布式并行或分片缺陷）

**English Definition and Boundary**

Distributed Parallelism or Sharding Bugs refer to defects specific to multi-device or multi-node execution environments. These include NCCL communication errors, synchronization mismatches across ranks, shard misalignment, tensor parallel inconsistencies, distributed deadlocks, or multi-GPU hangs. The defining feature is that distributed execution characteristics are essential to the failure. If the issue occurs in single-device execution, it must not be classified here.

**中文定义与边界**

分布式并行或分片缺陷是指特定于多设备或多节点执行环境的错误，包括 NCCL 通信异常、rank 同步不一致、分片不匹配、张量并行逻辑错误、分布式死锁或多 GPU 卡死等。其核心特征是问题依赖于分布式执行环境。若在单设备环境下同样发生，则不得归入此类。

---

### 9️⃣ API / Argument Parsing Error（API 或参数解析错误）

**English Definition and Boundary**

API or Argument Parsing Errors occur at the interface layer and arise from incorrect parameter parsing, invalid command-line arguments, improper default configurations, or invocation-level validation failures. The defining condition is that the system fails before entering core execution logic due to interface misuse or design flaws. These issues are distinct from build failures and deeper runtime logic errors.

**中文定义与边界**

API 或参数解析错误是指发生在接口层的问题，源于参数解析错误、命令行参数无效、默认配置不当或调用级别校验失败，导致程序未能正确进入核心执行逻辑。本类别不同于构建失败，也不同于底层运行逻辑错误。

---

### 🔟 Feature Request（功能请求）

**English Definition and Boundary**

Feature Requests represent enhancement proposals or new functionality suggestions rather than observable defects. They must be excluded from bug statistics and empirical analysis.

**中文定义与边界**

功能请求指新增功能或改进建议，而非系统缺陷，应在缺陷统计和实证分析中予以排除。

---

## 五、总结

**实际数据中使用的分类方式**：
- ✅ **GPT模型分类**（`scripts/classifier.py`）
- 基于bug的title、description和reasoning进行智能分类
- 关注技术症状，而非根本原因
- 从10个预定义类别中选择

**您提到的简单分类方式**：
- ❌ **关键词匹配**（`scripts/advanced_symptom_analysis.py`）
- 仅用于分析脚本，不是实际数据中的分类方式
- 通过搜索特定关键词进行简单匹配
- 准确性较低，但速度快

**建议**：
- 如果要查看实际分类结果，应使用数据文件中的 `symptom` 字段
- 如果要进行新的分类，应使用 `scripts/classifier.py` 中的GPT分类方法
- 关键词匹配方式仅适合快速预览或备用方案
