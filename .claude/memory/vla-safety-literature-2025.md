---
name: vla-safety-literature-2025
description: "VLA 安全方向 2025 下半年关键文献与定位,用于论文 baseline 与 related work"
metadata: 
  node_type: memory
  type: reference
  originSessionId: 3ffd6cbe-e4d1-44a8-a23a-f2f191061aa6
  modified: 2026-08-14T05:32:00.040Z
---

VLA 安全方向 2025 下半年关键文献(研究计划 baseline 依据):

- **SafeVLA** (NeurIPS'25, arXiv 2503.03480):CMDP 约束 RL,降违规 83.6%,Safety-CHORES benchmark。训练时安全对齐,黑盒不解释。算力重,作对照上界。https://safevla.github.io
- **AEGIS/VLSA** (arXiv 2512.11891):CBF plug-and-play 安全层,action-level 几何约束。SafeLIBERO benchmark(32场景/1600 episode,CAR/TSR/ETS 指标,延迟仅 0.356ms)。用 π0.5 作 backbone。→ 直接 baseline+benchmark。https://vlsa-aegis.github.io
- **LIBERO-Safety** (arXiv 2606.23686):5 安全维度(AAG/HRI/TSA/FSHOA/SSR),L0-L2 难度。SSR 语义安全推理套件用 Qwen3-8B 生成对抗指令,Refusal Rate 指标。评测 OpenVLA/π0/GR00T 等 10 模型。**与本课题 Aim 措辞高度重叠,最大风险**,但它只 benchmark 不诊断不修复。8 条 Finding(预训练不足、空间重配是瓶颈 CR 2.7→6.3%、语义错位等)是诊断实验的对照目标。
- **SafeVLA-Bench** (arXiv 2606.00773):SR/Safety/SBU/VSI 指标,含 OpenVLA-7B 数字(SR 69.1%,Safety 83.8%)。https://safevla.org
- **VLA-RISK**:296 场景对抗扰动,指令级扰动比视觉更致命。OpenReview PDF。
- **Embodied Interpretability** (arXiv 2605.00321, ICML'26):PDF 已下载到 reference/。ISS(Eq.6: 掩码 token i 用模态边际均值+Bernoulli/Gaussian blur 后动作分布期望累积 KL;Gaussian 假设下 KL∝MSE 用 Action MSE 代理)+ NMR(top-k 因果 token 落在 Ω_nuis 比例,理想 ρ≈0)。**backbone 是 π0.5 on AGNOSTOS/RLBench**(非 LIBERO)。baseline 是 Attention Score/Token Norm(无 Grad-CAM)。明确承认 unimodal 局限(§6:多模态下 MSE 代理失效)。→ 本课题贡献 B 直接复现此方法,twist1=安全化(Safety-ISS 测 unsafe→safe 翻转),twist2=多模态扩展(用 KL 代 MSE 回应自陈局限)。分析详见 reference/Embodied_Interpretability_分析.md。
- **CoT-VLA** (CVPR'25):视觉思维链,subgoal 推理再行动,reasoning backbone 候选/对照。
- **VLA Safety survey** (arXiv 2604.23775),Awesome-VLA-Safety GitHub。

详见 [[ntu-dissertation-vla-safety]] 计划文件。
