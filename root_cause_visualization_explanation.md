# 根因分布规律及其与外显表现关系的可视化方案

## 一、问题背景

推理引擎的实现跨越了多个层次：
- **算子库/后端**（Operators/Backend）
- **调度运行时**（Scheduler/Runtime）
- **编译优化模块**（Compiler/Optimization）
- **硬件适配接口**（Hardware Adaptation）
- **配置入口**（Config/Entrypoint）
- **构建发布**（Build/Release）
- **测试基准**（Tests/Bench）
- **文档**（Docs）

核心问题：
1. **根因分布是否存在规律性？** 不同根因层次在具体推理引擎中的占比如何？
2. **根因位置与外显表现之间是否存在显著联系？** 例如某些根因是否更容易引发性能异常而非结果错误？

## 二、可视化方案

已创建 `plot/root_cause_symptom_visualization.py` 脚本，生成以下4种可视化图表来具象化这些关系：

### 1. 根因层次分布图 (`root_cause_layer_distribution.png`)

**图表类型**：饼图 + 柱状图（并排显示）

**展示内容**：
- 各根因层次在总体bug中的占比
- 加权bug数量（每个bug的权重均分到其root_causes）

**具象化效果**：
- **饼图**：直观展示各层次的相对比例
- **柱状图**：精确显示各层次的实际权重和百分比

**关键发现**（基于实际数据）：
- Scheduler/Runtime 占 **39.91%**（最大脆弱面）
- Operators/Backend 占 **14.72%**
- Hardware Adaptation 占 **13.48%**
- Config/Entrypoint 占 **9.21%**

**应用价值**：
- 识别全局脆弱面，优先投入回归测试、代码审查
- 指导资源分配和优先级规划

---

### 2. 根因层次与症状热力图 (`root_cause_symptom_heatmap.png`)

**图表类型**：热力图（绝对数量）

**展示内容**：
- 每个根因层次 × 每个症状的加权bug数量
- 颜色深浅表示数量多少

**具象化效果**：
- **行（根因层次）**：显示该层次引发的各种症状分布
- **列（症状）**：显示该症状来自哪些根因层次
- **颜色映射**：深色 = 数量多，浅色 = 数量少

**关键发现示例**：
- Scheduler/Runtime 层最常见症状：Incorrect/Inaccuracy Output (1042), Runtime Crash (509)
- Build/Compilation Error 主要来自 Build/Release 层（262）

**应用价值**：
- 诊断时优先从高频率的根因层次入手
- 理解不同层次容易引发哪些类型的问题

---

### 3. Lift值热力图 (`root_cause_symptom_lift_heatmap.png`)

**图表类型**：热力图（关联强度）

**展示内容**：
- Lift值 = P(层次|症状) / P(层次)
- Lift > 1：该症状更偏向该层次（正相关）
- Lift < 1：该症状不太可能来自该层次（负相关）
- 只显示 Lift >= 1 的值（隐藏负相关）

**具象化效果**：
- **颜色映射**：绿色 = 强关联，黄色 = 中等关联，红色 = 弱关联
- **数值标注**：显示具体的lift值

**关键发现示例**（基于实际数据）：
- Build/Compilation Error → Build/Release: **Lift = 5.49**（非常强）
- API/argument parsing Error → Config/Entrypoint: **Lift = 2.67**（强）
- Hardware/Backend Compatibility Issue → Hardware Adaptation: **Lift = 1.84**（中等）
- Model Loading Error → Scheduler/Runtime: **Lift = 1.71**（中等）

**应用价值**：
- **诊断优先级**：遇到某症状时，优先检查lift值高的层次
- **模式识别**：发现哪些症状-层次组合是典型模式
- **可复用的诊断规律**：Cramer's V = 0.317 表明存在中等强度的系统性联系

---

### 4. 最强关联条形图 (`root_cause_symptom_top_associations.png`)

**图表类型**：水平条形图（Top 15）

**展示内容**：
- 显示lift值最高的15个症状-层次组合
- 按lift值从高到低排序

**具象化效果**：
- **直观对比**：一眼看出哪些关联最强
- **诊断指南**：可直接作为bug定位的优先级参考

**应用价值**：
- **快速参考**：遇到问题时快速查找对应的根因层次
- **培训材料**：帮助新开发者理解常见bug模式
- **工具开发**：可用于构建智能诊断工具

---

## 三、具象化的核心方法

### 1. **多层次可视化**
- **分布图**：展示整体规律
- **热力图**：展示二维关系矩阵
- **条形图**：突出最强关联

### 2. **多维度指标**
- **绝对数量**：了解实际规模
- **相对比例**：了解分布规律
- **Lift值**：了解关联强度

### 3. **颜色编码**
- **热力图颜色**：直观显示数值大小
- **颜色映射范围**：确保对比清晰

### 4. **数值标注**
- **所有图表都显示具体数值**：确保精确性
- **自动颜色调整**：深色背景用白色字，浅色背景用黑色字

---

## 四、实际应用场景

### 场景1：遇到性能问题
1. 查看 **Lift值热力图**
2. 找到 "Performance/Memory Issue" 列
3. 发现 Hardware Adaptation 和 Scheduler/Runtime 的lift值较高
4. **优先检查**：硬件适配层和调度运行时层

### 场景2：遇到编译错误
1. 查看 **Lift值热力图**
2. 找到 "Build/Compilation Error" 列
3. 发现 Build/Release 层的lift值 = 5.49（非常强）
4. **优先检查**：构建系统、CI/CD、依赖管理

### 场景3：资源分配决策
1. 查看 **根因层次分布图**
2. 发现 Scheduler/Runtime 占 39.91%
3. **决策**：优先为该层次增加测试覆盖率和代码审查

### 场景4：新bug诊断
1. 查看 **最强关联条形图**
2. 根据bug症状快速定位可能的根因层次
3. **提高效率**：减少盲目搜索

---

## 五、技术实现细节

### 数据来源
- `data/final_bug_results_with_root_cause_completed_symptom.json`
- 过滤条件：fixed + merged + bug-related + 有symptom + 有root_causes

### 根因层次映射规则
- 基于文件路径和函数名的关键词匹配
- 将 (file, function) 映射到工程层次（代理taxonomy）

### 权重计算
- 每个bug的权重 = 1.0
- 如果一个bug有多个root_causes，权重均分
- 例如：2个root_causes，每个记0.5

### 统计指标
- **Cramer's V**：整体关联强度（0=无关联，1=强关联）
- **Lift值**：条件概率与基础概率的比值
- **Chi-square**：卡方统计量

---

## 六、生成的图表文件

1. `plot/root_cause_layer_distribution.png` - 根因层次分布（饼图+柱状图）
2. `plot/root_cause_symptom_heatmap.png` - 根因-症状热力图（绝对数量）
3. `plot/root_cause_symptom_lift_heatmap.png` - Lift值热力图（关联强度）
4. `plot/root_cause_symptom_top_associations.png` - 最强关联条形图（Top 15）

---

## 七、扩展建议

### 1. 按项目细分
- 可以为每个项目（vllm、llama.cpp等）单独生成图表
- 对比不同项目的根因分布模式

### 2. 时间趋势分析
- 分析不同时间段根因分布的变化
- 识别新出现的脆弱环节

### 3. 交互式可视化
- 使用Plotly等工具创建交互式图表
- 支持筛选、钻取等操作

### 4. 诊断工具集成
- 将lift值表集成到bug诊断工具中
- 自动推荐可能的根因层次

### 5. 根因类型细分
- 除了位置层次，还可以分析根因类型（逻辑错误、内存管理、并发控制等）
- 需要更细粒度的根因标注

---

## 八、总结

通过这些可视化图表，我们可以：

✅ **具象化根因分布规律**：清晰看到哪些层次是脆弱面  
✅ **具象化根因-症状关联**：理解哪些症状更可能来自哪些层次  
✅ **提供诊断指南**：基于数据驱动的优先级建议  
✅ **发现可复用模式**：识别典型的bug模式  

这些可视化不仅回答了"是否存在规律"的问题，更重要的是提供了**可操作的洞察**，可以直接应用于bug诊断、资源分配和系统改进。
