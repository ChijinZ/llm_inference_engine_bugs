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

## 四、总结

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
