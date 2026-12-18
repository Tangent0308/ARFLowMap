# ARVideoFlowMap 文档中心

本目录按 **方法理论（`method/`）→ 代码实现（`implementation/`）→ 实验与诊断（`experiments/`）** 三大主题分类组织，帮助新接手的同学快速建立完整心智模型并顺利推进后续实验。

---

## 文档总索引

| 分类 | 文档 | 定位与内容摘要 | 推荐阅读时长 |
| :--- | :--- | :--- | :---: |
| **总入口** | [`README.md`](../README.md) | 仓库首页：项目进度看板、仓库维护状态、方法/代码/实验速览、快速上手命令与下一步 Roadmap | 5 min |
| **方法理论** | [`method/method_overview.md`](method/method_overview.md) | **方法精讲**：AR 视频 FlowMap 两大失败根因、Proposition 1、Motion-Aware（Eq. 1）、Anti-Drifting（Eq. 2）、$\pi$-Flow $K=128$（Eq. 4）与三阶段流程总览 | 10 min |
| **方法理论** | [`method/reproduction_plan.md`](method/reproduction_plan.md) | **完整复现规划**：上游开源资产调研、$\pi$-Flow / CD / MeanFlow 三种目标全量超参表、Phase 0–5 验收标准与风险预案 | 15 min |
| **代码实现** | [`implementation/architecture_mapping.md`](implementation/architecture_mapping.md) | **论文公式 ↔ 代码对照手册**：目录结构、每个公式对应的精确文件/行号、张量形状、KV-Cache/FA3/ZeRO-1 工程设计与复现命令 | 15 min |
| **代码实现** | [`implementation/training_walkthrough.md`](implementation/training_walkthrough.md) | **逐行执行轨迹精讲**：按单步调试顺序走完 Stage 0 → $\pi$-Flow 核心机制 → Stage 1 → Stage 2 → 5s/30s 推理全流程 | 30 min |
| **实验与诊断** | [`experiments/experiments_summary.md`](experiments/experiments_summary.md) | **实验全景台账（当前进度核心）**：全部已跑实验清单、真实量化指标（5s Quick-16 / 946×5 VBench / 30s DeepForcing / 多样性）、产物路径、待办消融与 P0–P2 迭代计划 | 10 min |
| **实验与诊断** | [`experiments/badcase_analysis.md`](experiments/badcase_analysis.md) | **Badcase 深度分析与 9 组对照实验报告**：Exp A/B/C 与 Exp 1/2/3 的完整证据链、4 条坐实结论、零重训 `[S2,S2,S2,S1]` 发现、3 条证伪假设与代码级优化抓手 | 20 min |
| **实验与诊断** | [`experiments/meanflow_4node_guide.md`](experiments/meanflow_4node_guide.md) | **MeanFlow 四机（32×H100）运行指南**：ARNOLD 4 机启动模板、`/tmp` 本地隔离、实时监控、熔断排障与 dev 机评测命令 | 10 min |
| **实验与诊断** | [`experiments/feishu_report_draft.md`](experiments/feishu_report_draft.md) | **飞书汇报图文草稿**：面向汇报的精炼版复现结果与内嵌对比视频/关键帧说明（配套脚本 [`scripts/push_to_feishu.py`](../scripts/push_to_feishu.py)） | 10 min |

---

## 按角色推荐阅读路线

1. **全新接手项目（30 分钟全局上手）**：
   [`README.md`](../README.md) → [`method/method_overview.md`](method/method_overview.md) → [`experiments/experiments_summary.md`](experiments/experiments_summary.md) → [`experiments/badcase_analysis.md`](experiments/badcase_analysis.md)（重点看第 1 节与第 3 节 P0–P2 抓手）。
2. **准备修改模型 / Loss / 引导逻辑（二次开发）**：
   [`implementation/architecture_mapping.md`](implementation/architecture_mapping.md) → [`implementation/training_walkthrough.md`](implementation/training_walkthrough.md) → 直接跳转至 [`ar_flowmap/`](../ar_flowmap/) 对应源码。
3. **准备补跑 Table 6 消融或扩展 CD / MeanFlow / Causal-rCM**：
   [`experiments/experiments_summary.md`](experiments/experiments_summary.md)（第 6 节待办清单与现成 CLI）→ [`method/reproduction_plan.md`](method/reproduction_plan.md)（第 2.6 节与第 4–6 节验收表）。
