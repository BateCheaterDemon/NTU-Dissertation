---
name: ntu-dissertation-vla-safety
description: "NTU 学位论文计划核心决策——VLA 安全,因果诊断驱动的推理约束方向"
metadata: 
  node_type: memory
  type: project
  originSessionId: 3ffd6cbe-e4d1-44a8-a23a-f2f191061aa6
  modified: 2026-08-14T05:06:41.270Z
---

NTU 学位论文题目:Understanding and reasoning about safety in Vision Language Action models。计划书阶段,纯仿真。

**已定关键决策(2026-08-14 与用户确认):**
- 核心贡献定位:**因果诊断驱动的推理约束**——复用 SafeLIBERO/LIBERO-Safety 作 test suite,用因果归因(Safety-ISS)诊断"为何不安全",再作 inference-time reasoning constraint 门控/修正行动。闭环:benchmark 复用→诊断是新贡献→约束落地。
- 主 backbone:**π0.5(~3.3B,Gemma 2B VLM + 300M action expert)**。深读 ISS 论文后从 OpenVLA-OFT 改选:π0.5 是 ISS 原生 backbone + AEGIS 原生 backbone + SafeLIBERO 原生支持,全栈统一且比 7B 更小。OpenVLA-OFT 降为次要对照 backbone(证明跨架构泛化)。
- 算力:单机 1-2 张 A100/H100 → 排除 SafeVLA 式全参 RL/CMDP,导向 inference-time 干预方法。
- 实验载体:纯仿真(LIBERO/Robosuite,Franka Panda @ 20Hz),真机留 future work。
- 定位原则:**稳定复现 + 一点点改进**(复现~70%/改进~30%),每个 twist 都要有 ground truth 或对照基线验证。

**领域缝隙分析**(为何此方向新):SafeVLA/AEGIS 是 action-level 约束不解释为何;LIBERO-Safety 的 SSR 套件措辞近乎命中 Aim 但只 benchmark 不诊断不修复;Embodied Interpretability 的 ISS 做因果归因但面向泛化不针对安全且 unimodal。本课题缝合三者。

**竞争风险(从 ISS 参考文献发现,需持续监控)**:[36] Concept-Based Dictionary Learning for Inference-Time Safety in VLA(SVD 提取 unsafe 方向,inference-time 安全,最接近贡献 C);[38] Do What You Say(runtime reasoning-action 对齐验证);[29] Counterfactual VLA(反事实自反思);[41] CoC-VLA(因果链 VLA,自动驾驶)。详见 创新点.md。

完整计划见 研究计划.md、章节规划.md、创新点.md。相关 [[vla-safety-literature-2025]]。
