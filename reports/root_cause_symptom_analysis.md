# 缺陷根因分布规律及其与外显表现的联系（基于实验数据）

- 生成时间：2026-04-01 14:17:14
- 输入：`data/final_bug_results_with_root_cause_completed_symptom.json`

## 分析口径与动机

推理引擎实现跨越算子/后端、调度运行时、编译优化、硬件适配、配置入口与构建发布等多个层次。
本仓库的 `root_causes` 以 (file, function) 形式给出，因此我们用**路径/关键词规则**将其映射到工程层次（代理taxonomy），以便回答：
- 根因位置分布是否存在规律？不同层次占比如何？
- 根因位置与外显表现（symptom）之间是否存在联系？哪些层次更“偏向”某类 symptom？

## 1) 根因位置（层次）分布规律

- 总记录数：**9,254**
- 参与统计（fixed+merged 且具备 symptom+root_causes，并排除 Feature Request）：**8,754**
- 跳过：非 fixed+merged **0**；非 bug-related **220**；缺失 symptom **0**；Feature Request **233**；缺失 root_causes **47**

说明：每个 bug 对其 root_causes 做均分（例如 2 个 root cause，则每个记 0.5），保证每个 bug 总权重为 1。

| layer | weighted_bug_share | weighted_bug_sum |
| --- | --- | --- |
| Scheduler/Runtime | 0.3978 | 3482 |
| Operators/Backend | 0.1482 | 1297 |
| Hardware Adaptation | 0.1351 | 1182.8333 |
| Config/Entrypoint | 0.0918 | 803.6667 |
| Tests/Bench | 0.0828 | 724.8333 |
| Other | 0.0571 | 499.6667 |
| Build/Release | 0.0395 | 346.1667 |
| Compiler/Optimization | 0.0275 | 240.8333 |
| Docs | 0.0202 | 177 |

## 2) 根因位置与外显表现（symptom）的联系

我们构建了 `层次 × symptom` 的列联表，并计算 Cramer's V 作为整体关联强度（0=无关联，1=强关联）。
- chi-square：6981.25
- Cramer's V：**0.316**

### 2.1 最强的“层次偏好”关联（lift >= 1.25，symptom 样本 >= 50）

lift 定义为 \(\\text{lift}=P(\\text{layer}\\mid \\text{symptom}) / P(\\text{layer})\\)。lift>1 表示该 symptom 更偏向该层次。

| symptom | layer | lift | p_layer_given_symptom | p_layer_base | symptom_bug_count |
| --- | --- | --- | --- | --- | --- |
| Maintenance&Infrastructure [docs] | Docs | 23.3819 | 0.4728 | 0.0202 | 153 |
| Security vulnerability | Docs | 6.4004 | 0.1294 | 0.0202 | 85 |
| Build/Compilation Error | Build/Release | 6.099 | 0.2412 | 0.0395 | 1143 |
| Maintenance&Infrastructure | Tests/Bench | 5.2981 | 0.4387 | 0.0828 | 193 |
| Security vulnerability | Other | 3.6413 | 0.2078 | 0.0571 | 85 |
| Maintenance&Infrastructure | Other | 3.4343 | 0.196 | 0.0571 | 193 |
| Build/Compilation Error | Other | 3.2265 | 0.1842 | 0.0571 | 1143 |
| API/argument parsing Error | Config/Entrypoint | 2.7367 | 0.2512 | 0.0918 | 804 |
| Hardware/Backend Compatibility Issue | Compiler/Optimization | 2.3958 | 0.0659 | 0.0275 | 751 |
| Hardware/Backend Compatibility Issue | Hardware Adaptation | 2.145 | 0.2898 | 0.1351 | 751 |
| Distributed Parallelism/Sharding Bug | Scheduler/Runtime | 1.6927 | 0.6733 | 0.3978 | 504 |
| Model Loading Error | Scheduler/Runtime | 1.6802 | 0.6683 | 0.3978 | 607 |
| API/argument parsing Error | Tests/Bench | 1.6023 | 0.1327 | 0.0828 | 804 |
| Insufficient Information | Tests/Bench | 1.5832 | 0.1311 | 0.0828 | 89 |
| Build/Compilation Error | Docs | 1.5289 | 0.0309 | 0.0202 | 1143 |
| Build/Compilation Error | Compiler/Optimization | 1.5053 | 0.0414 | 0.0275 | 1143 |
| Security vulnerability | Config/Entrypoint | 1.4523 | 0.1333 | 0.0918 | 85 |
| Incorrect/Inaccuracy Output | Operators/Backend | 1.446 | 0.2142 | 0.1482 | 2501 |
| Performance/Memory Issue | Tests/Bench | 1.3805 | 0.1143 | 0.0828 | 904 |
| Runtime Crash | Operators/Backend | 1.359 | 0.2014 | 0.1482 | 764 |
| Performance/Memory Issue | Hardware Adaptation | 1.3003 | 0.1757 | 0.1351 | 904 |
| Insufficient Information | Scheduler/Runtime | 1.2853 | 0.5112 | 0.3978 | 89 |

### 2.2 各层次最常见的 symptom（Top 5）

| layer | layer_weight_sum | top_symptoms |
| --- | --- | --- |
| Scheduler/Runtime | 3482 | Incorrect/Inaccuracy Output(1066); Model Loading Error(406); Performance/Memory Issue(370); Runtime Crash(353); Distributed Parallelism/Sharding Bug(339) |
| Operators/Backend | 1297 | Incorrect/Inaccuracy Output(536); Build/Compilation Error(198); Runtime Crash(154); Performance/Memory Issue(146); Hardware/Backend Compatibility Issue(90) |
| Hardware Adaptation | 1182.8333 | Incorrect/Inaccuracy Output(331); Hardware/Backend Compatibility Issue(218); Performance/Memory Issue(159); Build/Compilation Error(137); Runtime Crash(109) |
| Config/Entrypoint | 803.6667 | Incorrect/Inaccuracy Output(251); API/argument parsing Error(202); Performance/Memory Issue(72); Runtime Crash(66); Model Loading Error(48) |
| Tests/Bench | 724.8333 | Incorrect/Inaccuracy Output(156); API/argument parsing Error(107); Performance/Memory Issue(103); Maintenance&Infrastructure(85); Hardware/Backend Compatibility Issue(49) |
| Other | 499.6667 | Build/Compilation Error(211); Incorrect/Inaccuracy Output(55); API/argument parsing Error(46); Maintenance&Infrastructure(38); Hardware/Backend Compatibility Issue(32) |
| Build/Release | 346.1667 | Build/Compilation Error(276); Hardware/Backend Compatibility Issue(32); Incorrect/Inaccuracy Output(9); Runtime Crash(9); Performance/Memory Issue(7) |
| Compiler/Optimization | 240.8333 | Incorrect/Inaccuracy Output(73); Hardware/Backend Compatibility Issue(50); Build/Compilation Error(47); Runtime Crash(23); Performance/Memory Issue(18) |
| Docs | 177 | Maintenance&Infrastructure [docs](72); Build/Compilation Error(35); Incorrect/Inaccuracy Output(23); API/argument parsing Error(15); Security vulnerability(11) |

## 3) 解释与脆弱环节（如何使用这些结论）

- 若某一层次在总体分布中占比高：说明该层次是**全局脆弱面**，适合优先投入回归、代码审查、以及可观测性建设。
- 若某层次对某 symptom 的 lift 显著>1：说明该 symptom 的定位可以优先从该层次入手（例如性能异常优先看调度/运行时与硬件适配路径）。
- 该分析基于路径规则的代理taxonomy，适合宏观规律与优先级，不等同于人工语义根因分类；如需更精细可将规则替换为“模块ownership表”。
