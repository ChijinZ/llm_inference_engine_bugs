# Bug 症状分类说明（中文版）

本文档用于解释 `scripts/classifier_old_backup.py` 中的症状分类标准，帮助快速理解“分类种类、适用范围、排除范围、优先级与输出要求”。

## 1. 分类目标

- 面向对象：已确认与 bug 相关的问题描述（通常来自 issue/PR 的标题、描述、分析文本）。
- 分类维度：按“外在技术症状（symptom）”分类，而不是按“根因（root cause）”分类。
- 分类结果：优先映射到预定义的 10 个类别之一；只有都不匹配时才输出 `other: ...`。

## 2. 十大症状类别（定义 + 范围）

### 1) Security vulnerability（安全漏洞）
- 定义：存在安全风险或可利用缺陷，如注入、数据泄露、权限绕过等。
- 适用范围：问题明确具有安全影响。
- 排他规则：一旦确认有安全风险，优先级最高，覆盖其他类别。

### 2) Runtime Crash（运行时崩溃）
- 定义：程序已经启动运行后出现异常终止，如段错误、core dump、fatal CUDA error。
- 适用范围：运行中直接崩溃。
- 排除范围：
  - 编译/构建失败（应归 Build/Compilation Error）
  - 模型加载阶段失败（应归 Model Loading Error）
  - 主要因 OOM 资源耗尽导致（优先归 Performance/Memory Issue）

### 3) Incorrect/Inaccuracy Output（输出错误/不准确）
- 定义：程序能跑完，但结果错误、不一致、NaN 或明显偏差。
- 适用范围：功能完成但结果不正确。
- 排除范围：
  - 运行崩溃
  - 纯性能问题
  - 明确是分布式同步/分片类问题

### 4) Build/Compilation Error（构建/编译错误）
- 定义：运行前失败，例如编译器报错、CMake/NVCC 失败、依赖构建失败。
- 适用范围：构建阶段或安装编译阶段出错。                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          
- 排除范围：纯运行期问题。

### 5) Model Loading Error（模型加载错误）
- 定义：模型初始化/加载阶段失败，尚未进入正常推理流程。
- 适用范围：加载 checkpoint、权重、配置等环节失败。
- 排除范围：推理已经开始后才出现的问题。

### 6) Hardware/Backend Compatibility Issue（硬件/后端兼容性问题）
- 定义：与特定硬件或后端绑定的问题，如 CUDA/ROCm/MPS/TensorRT 版本或兼容性冲突。
- 适用范围：明确受硬件、驱动、后端实现差异影响。
- 排除范围：无硬件依赖的一般崩溃或一般 OOM。

### 7) Performance/Memory Issue（性能/内存问题）
- 定义：延迟高、吞吐低、内存泄漏、显存/内存占用异常、OOM 等。
- 适用范围：资源与效率相关问题。
- 关键规则：若 OOM 的主因是资源耗尽，优先归入本类。

### 8) Distributed Parallelism/Sharding Bug（分布式并行/分片问题）
- 定义：仅在多卡/多节点/分片场景出现，如 NCCL、同步不一致、分片错位等。
- 适用范围：明显依赖分布式执行环境。
- 排除范围：单卡/单机也会稳定复现的问题。

### 9) API/argument parsing Error（API/参数解析错误）
- 定义：接口层问题，如参数非法、参数解析失败、默认配置不合理。
- 适用范围：调用入口、参数处理、接口约束层面的错误。
- 排除范围：深层运行时崩溃、构建失败。

### 10) Feature Request（功能请求）
- 定义：增强建议、需求新增，不是缺陷。
- 适用范围：没有“现有行为错误”，而是“希望新增能力”。
- 说明：通常不计入 bug 症状统计主体。

## 3. 优先级与冲突处理

当一个问题看起来可能落入多个类别时，按以下原则处理：

1. **Security vulnerability 最高优先级**：只要存在可利用安全风险，直接归入该类。
2. **遵循排除规则**：每个类别的“排除范围”优先于模糊匹配。
3. **优先具体而非泛化**：能明确归入更具体类别时，不要放到笼统类别。
4. **症状优先于根因**：只看外在表现，不因实现细节改变症状类目。

## 4. 输出格式要求

- 若匹配 10 个类别之一：必须输出**完全一致**的类别名（包括大小写和标点）。
- 只有都不匹配时：输出 `other: 简短建议`。
- 不允许：明明能归入已有类别却输出 `other:`。

## 5. 快速判定流程（建议）

1. 先判断是否安全风险：是则直接 `Security vulnerability`。
2. 再判断阶段：构建前、加载期、运行期。
3. 若运行期：区分“崩溃” vs “结果错误” vs “性能内存” vs “分布式问题”。
4. 若入口层面：看是否属于参数/API 解析。
5. 若本质是需求新增：`Feature Request`。
6. 仍不匹配：`other: ...`。

## 6. 与当前脚本一致的类别清单

当前 `PRE_CALCULATED_SYMPTOMS` 使用以下字符串（必须原样）：

- `Security vulnerability`
- `Runtime Crash`
- `Incorrect/Inaccuracy Output`
- `Build/Compilation Error`
- `Model Loading Error`
- `Hardware/Backend Compatibility Issue`
- `Performance/Memory Issue`
- `Distributed Parallelism/Sharding Bug`
- `API/argument parsing Error`
- `Feature Request`

## 7. 备注

- 后续如你希望“中文标签输出”（例如“运行时崩溃”），建议只在可视化阶段映射，不建议直接改模型输出标签，以免破坏历史数据一致性。
