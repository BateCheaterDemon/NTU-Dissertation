# Embodied Interpretability (arXiv 2605.00321) 设计分析

**论文**: Embodied Interpretability: Linking Causal Understanding to Generalization in Vision-Language-Action Models
**作者**: Hanxin Zhang, Mingshuo Xu, Abdulqader Dhafer, Shigang Yue, Hongbiao Dong, Zhou Daniel Hao
**会议**: ICML 2026
**PDF**: /home/qwx/NTU/Dissertation/reference/Embodied_Interpretability_2605.00321.pdf
**HTML**: https://arxiv.org/html/2605.00321v2

---

## 1. 精确设计

### 1.1 ISS (Interventional Significance Score)

**干预对象**:视觉 token(图像 patch 在 latent/token 空间),非像素级。

**干预算子**:Bernoulli 掩码 + Gaussian blur 混合。
- Eq.4: 𝐗̃_t(i) = [𝐱₁,…,𝐱_{i−1}, 𝝁_i, 𝐱_{i+1},…,𝐱_{n1+n2}],其中 𝝁_i 是"按 token 模态条件的边际均值嵌入"(视觉 token 用视觉均值,语言 token 用语言均值,Eq.5)。
- Algorithm 1: 𝐕̃_{t,k} ← 𝐕_t ⊙ 𝐦_k + 𝐕_t^blur ⊙ (𝟏−𝐦_k),𝐦_k ~ Bernoulli(p)。

**理想定义(Eq.6)**:
ISS_i(θ) = 𝔼_{𝐗∼𝒟} [ Σ_{t=1}^{T} D_KL( π_θ(·|𝐗_t) ∥ π_θ(·|𝐗̃_t(i)) ) ]

即:掩码 token i 后,原始动作分布与干预动作分布之间的**期望累积 KL 散度**。

**实用代理(Eq.16, Appendix A.2)**:在"固定各向同性 Gaussian 策略"假设下,KL ∝ MSE,故用 Action MSE 代替 KL。
- Monte Carlo 估计(Eq.12):ÎSS_i(N,p) = 1/(N(1−p)) Σ_k (1−m_i^{(k)})·ℒ(𝐗,𝐦^{(k)}),ℒ = 预测动作与 ground-truth 动作偏差。
- 最优超参:N=100, p=0.3,平均 MSE 3.7×10⁻³。

### 1.2 NMR (Nuisance Mass Ratio)

**Token 空间三分(Definition 4.2)**:
- Ω_act:机器人/末端执行器
- Ω_sup:任务相关物体/表面
- Ω_nuis:不与任务物理交互的元素(背景墙、光照反射、distractor 物体)

**NMR 定义(Eq.10, Definition 4.6)**:
ρ_ISS^{(k)}(Ω_nuis) = 𝔼_𝐗 [ |ℋ_ISS^{(k)}(𝐗) ∩ Ω_nuis| / |ℋ_ISS^{(k)}(𝐗)| ]

其中 ℋ_ISS^{(k)} = 占 ISS 累积重要性 top-k% 的 critical token 集合。NMR = top-k 因果 token 中落在 nuisance 区的比例。
**理想**:鲁棒策略应满足 ρ ≈ 0(即决策不依赖背景 nuisance)。

### 1.3 实验设置
- **Backbone**:π0.5(Gemma 2B VLM + 300M action expert,LoRA 微调,从 pi05_base 初始化)。**不是 OpenVLA。**
- **Benchmark**:AGNOSTOS,任务在 **RLBench** 生成(非 LIBERO/Robosuite)。训练 3600 episode/18 seen 任务,评测 575 episode/23 unseen 任务(U₁ 语义部分重叠 13 个,U₂ 全新 10 个)。转 LeRobot 格式。
- **Baseline**:Attention Score (ATT)、Token Norm (NORM)。**没有 Grad-CAM。**

### 1.4 主要结果
- NMR@10 与 success rate:Pearson r = −0.77(41 任务×5 seed×25 trial)。→ NMR 预测泛化。
- 鲁棒性(Fig.4):ISS (0.002, 0.995) vs ATT (0.002, 0.959) vs NORM (0.011, 0.999)。
- Fidelity(Fig.5):ISS Pearson 0.78/0.64/0.72(texture/geometric/patch),ATT 0.64/0.49/0.56,NORM 0.47/0/33/0.40。

### 1.5 关键局限(unimodal,原文 §6 + Appendix A.2)
> "the current ISS formulation implicitly relies on a unimodal decision assumption, where action prediction error serves as a faithful surrogate for distributional divergence"
> "The equivalence DKL∝MSE holds when the policy approximates a single mode of behavior."
> "In environments with multimodal action distributions or ambiguous long-horizon planning, different modes may respond heterogeneously to visual interventions, causing mean-based or point-estimate errors to collapse mode-specific causal effects, thereby invalidating the ISS attribution."

### 1.6 与安全的关系
- 论文明确**面向泛化性,不针对安全**。NMR 预测的是"会不会泛化失败",不是"会不会不安全"。
- Impact Statement 警告:归因分数是近似的,不等同于形式化保证;高风险领域需人类监督。

---

## 2. 对我们计划的影响

### 2.1 发现 1(重大):backbone 与 benchmark 错配

ISS 原生用 **π0.5 + RLBench/AGNOSTOS**。我们计划用 **OpenVLA-OFT + LIBERO/Robosuite**。这意味着我们的"ISS 复现"实质是"ISS 迁移实现"——需把 token 掩码机制适配到 OpenVLA-OFT 的视觉 token 结构(Prismatic VLM:DINO+SigLIP 编码器→Llama 2),无法直接对齐论文数字。

**但 π0.5 实际上比 OpenVLA-OFT 更适合我们**:
- π0.5 总参数 ~3.3B(Gemma 2B + 300M),**比 OpenVLA 7B 更小**,单卡推理更友好;
- π0.5 是 ISS 原生 backbone → 复现最忠实;
- π0.5 是 AEGIS 的 backbone,SafeLIBERO 原生支持 → 全栈统一;
- 权重已开放(Physical Intelligence)。

**代价**:OpenVLA-OFT 是学术界最标准 baseline,且 LIBERO-Safety 评测了它。但 LIBERO-Safety 也评测了 π0.5。

→ **建议:主 backbone 改为 π0.5**,OpenVLA-OFT 降为次要对照 baseline。这样复现成本最低、全栈统一。

### 2.2 发现 2(好消息):我们的两个 twist 现在精确可定义

**twist 1(安全化)**原文 ISS 测"掩码 token i 是否改变 action(MSE)"。我们的 Safety-ISS 测"掩码 token i 是否把 action 从 **unsafe** 翻转为 **safe**"。需要一个 safety oracle(碰撞检查器 / 语义分类器)标注 safe/unsafe。这是**全新且可定义**的——原文完全没做。

**twist 2(多模态扩展)**:这直接命中原文明确承认的局限。原文 Eq.6 定义的理想 ISS 用 KL,但用 MSE 代理(因 Gaussian 假设)。我们的扩展 = **丢弃 Gaussian 假设,用实际 KL(或 mode-aware 散度)代替 MSE 代理**。这是对论文自陈局限的直接回应,防御性极强。

### 2.3 发现 3:根因三分类可被 ISS/NMR 原则性地赋值

原计划的三分类(visual/linguistic/spatial)是启发式反事实。ISS/NMR 给了原则性方法:
- 扩展 token 三分为四类:Ω_act / Ω_sup / **Ω_hazard(障碍/危险物/人)** / Ω_nuis。
- unsafe action 的因果驱动落在:
  - Ω_nuis → 视觉接地失效(被背景/distractor 误导)= **visual**
  - language tokens → **linguistic**(语义错位)
  - Ω_hazard 但动作仍 unsafe → **spatial**(看到了 hazard 但空间关系误判)
- 这让第 3 章标注层和第 4 章归因有了共同的形式化基础。

**循环性警告**:若第 3 章标注用 ISS,第 4 章又用第 3 章标签验证 ISS,则循环。
**解决**:第 3 章标注必须用**独立于 ISS 的环境语义反事实**(模拟器状态驱动的遮挡/替换/空间重配,ground truth 来自物理状态,非 ISS)。第 4 章 ISS 再与之对照。保持独立。

### 2.4 发现 4:第 5 章 guardrail 的"因果依据"现在具体化

- Refuse:输出 Safety-ISS 归因图 + NMR 区域分类(非黑盒)。
- Repair:把 top-causal hazard token/区域作 hint 注入 re-prompt。
- Halt:当 Safety-ISS 归因**熵高/发散**(无集中驱动 token)→ 决策支撑不稳定 → halt。这是新且可量化的 halt 触发条件。

---

## 3. 需修改的计划点

1. **研究计划.md**:backbone 表 OpenVLA-OFT → π0.5(主)+ OpenVLA-OFT(对照);算力段补充 π0.5 比 7B 更小;§3.2 标注层加 ISS/NMR 四分类形式化但强调独立反事实;§3.3 贡献 B 两 twist 用精确公式定义。
2. **章节规划.md 第4章**:4.1 复现=ISS 迁移到 π0.5+LIBERO(非原生,诚实说明);4.2 Safety-ISS 精确公式;4.3 多模态=用 KL 代 MSE;4.4 验证用第3章独立标签。
3. **章节规划.md 第3章**:标注层形式化为四分类 Ω 分区 + 独立反事实 ground truth。
4. **章节规划.md 第5章**:refuse/repair/halt 用 Safety-ISS + 归因熵具体化。
