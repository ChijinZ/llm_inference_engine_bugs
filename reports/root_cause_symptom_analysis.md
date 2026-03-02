# 缺陷根因分布规律及其与外显表现的联系（基于实验数据）

- 生成时间：2025-12-16 20:08:44
- 输入：`data/final_bug_results_with_root_cause_completed_symptom.json`

## 分析口径与动机

推理引擎实现跨越算子/后端、调度运行时、编译优化、硬件适配、配置入口与构建发布等多个层次。
本仓库的 `root_causes` 以 (file, function) 形式给出，因此我们用**路径/关键词规则**将其映射到工程层次（代理taxonomy），以便回答：
- 根因位置分布是否存在规律？不同层次占比如何？
- 根因位置与外显表现（symptom）之间是否存在联系？哪些层次更“偏向”某类 symptom？

## 1) 根因位置（层次）分布规律

- 总记录数：**25,361**
- 参与统计（fixed+merged 且具备 symptom+root_causes，并排除 Feature Request）：**8,798**
- 跳过：非 fixed+merged **16,107**；非 bug-related **220**；缺失 symptom **0**；Feature Request **187**；缺失 root_causes **49**

说明：每个 bug 对其 root_causes 做均分（例如 2 个 root cause，则每个记 0.5），保证每个 bug 总权重为 1。

| layer | weighted_bug_share | weighted_bug_sum |
| --- | --- | --- |
| Scheduler/Runtime | 0.3991 | 3511 |
| Operators/Backend | 0.1472 | 1294.6667 |
| Hardware Adaptation | 0.1348 | 1185.8333 |
| Config/Entrypoint | 0.0921 | 810.6667 |
| Tests/Bench | 0.0826 | 726.8333 |
| Other | 0.0572 | 503.3333 |
| Build/Release | 0.0393 | 346.1667 |
| Compiler/Optimization | 0.0276 | 242.5 |
| Docs | 0.0201 | 177 |

## 2) 根因位置与外显表现（symptom）的联系

我们构建了 `层次 × symptom` 的列联表，并计算 Cramer's V 作为整体关联强度（0=无关联，1=强关联）。
- chi-square：7052.83
- Cramer's V：**0.317**

### 2.1 最强的“层次偏好”关联（lift >= 1.25，symptom 样本 >= 50）

lift 定义为 \(\\text{lift}=P(\\text{layer}\\mid \\text{symptom}) / P(\\text{layer})\\)。lift>1 表示该 symptom 更偏向该层次。

| symptom | layer | lift | p_layer_given_symptom | p_layer_base | symptom_bug_count |
| --- | --- | --- | --- | --- | --- |
| Security vulnerability | Docs | 6.5091 | 0.131 | 0.0201 | 84 |
| Build/Compilation Error | Build/Release | 5.4941 | 0.2162 | 0.0393 | 1212 |
| Security vulnerability | Other | 3.8843 | 0.2222 | 0.0572 | 84 |
| Build/Compilation Error | Other | 2.9613 | 0.1694 | 0.0572 | 1212 |
| API/argument parsing Error | Config/Entrypoint | 2.6714 | 0.2461 | 0.0921 | 843 |
| Hardware/Backend Compatibility Issue | Compiler/Optimization | 2.1207 | 0.0585 | 0.0276 | 690 |
| Hardware/Backend Compatibility Issue | Hardware Adaptation | 1.8351 | 0.2473 | 0.1348 | 690 |
| Model Loading Error | Scheduler/Runtime | 1.7127 | 0.6835 | 0.3991 | 486 |
| Distributed Parallelism/Sharding Bug | Scheduler/Runtime | 1.6125 | 0.6435 | 0.3991 | 583 |
| Build/Compilation Error | Compiler/Optimization | 1.5267 | 0.0421 | 0.0276 | 1212 |
| Performance/Memory Issue | Tests/Bench | 1.5177 | 0.1254 | 0.0826 | 868 |
| Incorrect/Inaccuracy Output | Operators/Backend | 1.396 | 0.2054 | 0.1472 | 2515 |
| Build/Compilation Error | Docs | 1.3944 | 0.0281 | 0.0201 | 1212 |
| Runtime Crash | Compiler/Optimization | 1.3901 | 0.0383 | 0.0276 | 1131 |
| Performance/Memory Issue | Hardware Adaptation | 1.3662 | 0.1841 | 0.1348 | 868 |
| Hardware/Backend Compatibility Issue | Build/Release | 1.3567 | 0.0534 | 0.0393 | 690 |
| Security vulnerability | Config/Entrypoint | 1.3351 | 0.123 | 0.0921 | 84 |
| Hardware/Backend Compatibility Issue | Other | 1.2835 | 0.0734 | 0.0572 | 690 |

### 2.2 各层次最常见的 symptom（Top 5）

| layer | layer_weight_sum | top_symptoms |
| --- | --- | --- |
| Scheduler/Runtime | 3511 | Incorrect/Inaccuracy Output(1042); Runtime Crash(509); Distributed Parallelism/Sharding Bug(375); Performance/Memory Issue(346); Model Loading Error(332) |
| Operators/Backend | 1294.6667 | Incorrect/Inaccuracy Output(517); Runtime Crash(206); Build/Compilation Error(195); Performance/Memory Issue(133); API/argument parsing Error(88) |
| Hardware Adaptation | 1185.8333 | Incorrect/Inaccuracy Output(326); Hardware/Backend Compatibility Issue(171); Runtime Crash(165); Performance/Memory Issue(160); Build/Compilation Error(147) |
| Config/Entrypoint | 810.6667 | Incorrect/Inaccuracy Output(246); API/argument parsing Error(208); Runtime Crash(100); Performance/Memory Issue(67); Model Loading Error(41) |
| Tests/Bench | 726.8333 | Incorrect/Inaccuracy Output(178); Performance/Memory Issue(109); API/argument parsing Error(84); Build/Compilation Error(75); Hardware/Backend Compatibility Issue(50) |
| Other | 503.3333 | Build/Compilation Error(205); Incorrect/Inaccuracy Output(66); Hardware/Backend Compatibility Issue(51); API/argument parsing Error(45); Runtime Crash(43) |
| Build/Release | 346.1667 | Build/Compilation Error(262); Hardware/Backend Compatibility Issue(37); Incorrect/Inaccuracy Output(16); Runtime Crash(14); Performance/Memory Issue(7) |
| Compiler/Optimization | 242.5 | Incorrect/Inaccuracy Output(69); Build/Compilation Error(51); Runtime Crash(43); Hardware/Backend Compatibility Issue(40); Performance/Memory Issue(19) |
| Docs | 177 | Incorrect/Inaccuracy Output(57); Build/Compilation Error(34); API/argument parsing Error(15); Security vulnerability(11); Hardware/Backend Compatibility Issue(8) |

## 3) 解释与脆弱环节（如何使用这些结论）

- 若某一层次在总体分布中占比高：说明该层次是**全局脆弱面**，适合优先投入回归、代码审查、以及可观测性建设。
- 若某层次对某 symptom 的 lift 显著>1：说明该 symptom 的定位可以优先从该层次入手（例如性能异常优先看调度/运行时与硬件适配路径）。
- 该分析基于路径规则的代理taxonomy，适合宏观规律与优先级，不等同于人工语义根因分类；如需更精细可将规则替换为“模块ownership表”。
