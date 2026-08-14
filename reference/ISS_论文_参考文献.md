# Embodied Interpretability (arXiv 2605.00321, ICML 2026) 参考文献

**来源论文**: Hanxin Zhang et al., "Embodied Interpretability: Linking Causal Understanding to Generalization in Vision-Language-Action Models", ICML 2026.
**HTML**: https://arxiv.org/html/2605.00321v2
**用途**: 本课题贡献 B（Safety-ISS）的方法原型,其参考文献可用于学位论文 related work 引用。

---

## 按主题分类的引用清单

### A. VLA 模型（主 backbone 与对照）

- [4] K. Black et al., "π0: A Vision-Language-Action Flow Model for General Robot Control," RSS, 2025. **【主 backbone】**
- [17] M. J. Kim, C. Finn, P. Liang, "Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success," RSS, 2025. **【OpenVLA-OFT】**
- [18] M. J. Kim et al., "OpenVLA: An Open-Source Vision-Language-Action Model," CoRL, 2024. **【次要对照 backbone】**
- [5] A. Brohan et al., "RT-1: Robotics Transformer for Real-World Control at Scale," RSS, 2023.
- [52] B. Zitkovich et al., "RT-2: Vision-language-action models transfer web knowledge to robotic control," CoRL, 2023.
- [21] O. Mees et al., "Octo: An Open-Source Generalist Robot Policy," ICRA Workshop, 2024.
- [3] L. Beyer et al., "PaliGemma: A versatile 3B VLM for transfer," arXiv:2407.07726, 2024.
- [32] L. X. Shi et al., "Hi Robot: Open-Ended Instruction Following with Hierarchical VLA Models," ICML, 2025.
- [45] J. Zhang et al., "UP-VLA: A Unified Understanding and Prediction Model for Embodied Agent," ICML, 2025.
- [47] H. Zhen et al., "3D-VLA: A 3D Vision-Language-Action Generative World Model," ICML, 2024.
- [49] Y. Zhong et al., "A Survey on Vision-Language-Action Models: An Action Tokenization Perspective," arXiv:2507.01925, 2025.
- [42] D. Zhang et al., "Pure Vision Language Action (VLA) Models: A Comprehensive Survey," arXiv:2509.19012, 2025.
- [51] Z. Zhou et al., "ChatVLA-2: Vision-Language-Action Model with Open-World Embodied Reasoning," arXiv:2505.21906, 2025.
- [50] J. Zhou et al., "Exploring the Limits of VLA Manipulation in Cross-task Generalization," NeurIPS, 2025.

### B. VLA 推理与可解释性（最相关，related work 核心）

- [11] B. Häon et al., "Mechanistic Interpretability for Steering Vision-Language-Action Models," CoRL, 2025. **【FFN token 空间语义 steering】**
- [36] S. Wen et al., "Concept-Based Dictionary Learning for Inference-Time Safety in VLA Models," 2025. **【SVD/PCA 提取 unsafe 方向，与本课题安全归因高度相关】**
- [29] Z. Peng et al., "Counterfactual VLA: Self-Reflective VLA with Adaptive Reasoning," arXiv:2512.24426, 2025. **【反事实推理 VLA，与第3章反事实标注相关】**
- [38] Y. Wu et al., "Do What You Say: Steering VLA via Runtime Reasoning-Action Alignment Verification," arXiv:2510.16281, 2025. **【runtime 对齐验证，与第5章 guardrail 相关】**
- [23] M. Molinari et al., "Emergent World Representations in OpenVLA," arXiv:2509.24559, 2025.
- [20] H. Lu et al., "Probing a VLA for Symbolic States and Integration into a Cognitive Architecture," ICAD, 2025.
- [22] C. Mitra et al., "Mechanistic Finetuning of VLA Models via Few-Shot Demonstrations," arXiv:2511.22697, 2025.
- [10] L. Gong et al., "AutoFocus-IL: VLM-based Saliency Maps for Data-Efficient Visual Imitation Learning," arXiv:2511.18617, 2025. **【saliency map 归因对照】**
- [41] D. Zhang et al., "CoC-VLA: Chain-of-Causality VLA for Explainable Autonomous Driving," arXiv:2511.19914, 2025. **【因果链 VLA，与本课题因果主题呼应】**

### C. VLA 空间推理与视觉接地

- [44] J. Zhang et al., "InSpire: VLA Models with Intrinsic Spatial Reasoning," arXiv:2505.13888, 2025. **【空间推理，呼应 spatial 根因】**
- [48] R. Zheng et al., "TraceVLA: Visual Trace Prompting Enhances Spatial-Temporal Awareness," ICLR, 2025.
- [13] W. Huang et al., "VoxPoser: Composable 3D Value Maps for Robotic Manipulation," CoRL, 2023.
- [16] N. Kachaev et al., "Don't Blind Your VLA: Aligning Visual Representations for OOD Generalization," AAMAS, 2025. **【OOD 视觉接地失效，呼应 visual 根因】**
- [19] C. Li et al., "DTP: Distracting Token Pruning for VLA Models," arXiv:2601.16065, 2026. **【distractor token，呼应 Ω_nuis】**

### D. VLA 鲁棒性、安全与不确定性

- [9] S. Fei et al., "LIBERO-Plus: In-depth Robustness Analysis of VLA Models," arXiv:2510.13626, 2025. **【语言遗忘/modality imbalance 依据】**
- [39] S. Yin et al., "Towards Reliable LLM-based Robot Planning via Combined Uncertainty Estimation," arXiv:2510.08044, 2025. **【不确定性，呼应 halt 触发的归因熵】**
- [12] H. Huang et al., "OTTER: VLA Model with Text-Aware Visual Feature Extraction," ICML, 2025.
- [43] H. Zhang et al., "ReinboT: Amplifying Robot Visual-Language Manipulation with Reinforcement Learning," ICML, 2025.

### E. 因果推理理论基础（ISS 理论根基）

- [26] J. Pearl, "Probabilistic Reasoning in Intelligent Systems," Morgan Kaufmann, 1988.
- [27] J. Pearl, "Causality: Models, Reasoning, and Inference," 2nd ed., Cambridge Univ. Press, 2009.
- [28] J. Pearl, "The Do-Calculus Revisited," UAI, 2012.
- [34] T. S. Verma, J. Pearl, "Equivalence and Synthesis of Causal Models," 2022.
- [2] S. Amari, "Information geometry and its applications," Springer, 2016. **【KL/ISS 的信息几何基础】**

### F. 可解释性方法（归因 baseline）

- [30] V. Petsiuk et al., "RISE: Randomized Input Sampling for Explanation of Black-box Models," BMVC, 2018. **【随机掩码归因，ISS 的方法前身】**
- [8] J. Cohen et al., "Certified Adversarial Robustness via Randomized Smoothing," ICML, 2019.
- [31] H. Salman et al., "Provably Robust Deep Learning via Adversarially Trained Smoothed Classifiers," NeurIPS, 2019.

### G. 仿真环境与基础设施

- [15] S. James et al., "RLBench: The robot learning benchmark & learning environment," RAL, 2020. **【ISS 原生环境；本课题迁移到 LIBERO/Robosuite】**
- [6] R. Cadene et al., "LeRobot: State-of-the-art ML for Real-World Robotics in PyTorch," 2024. **【数据格式】**
- [25] A. Y. A. Omaisan, I. S. Mohamed, "LoRA-Based Fine-Tuning of VLA Models for Real-World Robot Control," arXiv:2512.11921, 2025. **【LoRA 微调，单机算力参考】**

### H. 其他

- [1] S. Ahn et al., "Towards Reliable Code-as-Policies: A Neuro-Symbolic Framework," NeurIPS, 2025.
- [7] L. Chen et al., "ELEMENTAL: Interactive Learning from Demonstrations and VLMs for Reward Design," ICML, 2025.
- [14] B. Ichter et al., "Do As I Can, Not As I Say: Grounding Language in Robotic Affordances," CoRL, 2023. **【SayCan】**
- [24] N. Nayakanti et al., "Wayformer: Motion Forecasting via Attention Networks," ICRA, 2023.
- [33] O. S. Tas, R. Wagner, "Words in Motion: Extracting Interpretable Control Vectors for Motion Transformers," ICLR, 2025.
- [35] Z. Wang et al., "PhysiAgent: An Embodied Agent Framework in Physical World," arXiv:2509.24524, 2025.
- [37] R. J. Williams, D. Zipser, "A learning algorithm for continually running fully recurrent neural networks," Neural Computation, 1989.
- [40] X. Zhai et al., "Sigmoid loss for language image pre-training," ICCV, 2023. **【SigLIP，π0.5 视觉编码器组件】**

---

## 完整编号列表（按原论文引用序）

[1] S. Ahn, W. Choi, J. Lee, J. Park, H. Woo, "Towards Reliable Code-as-Policies: A Neuro-Symbolic Framework for Embodied Task Planning," NeurIPS, 2025.

[2] S. Amari, "Information geometry and its applications," Springer, Vol. 194, 2016.

[3] L. Beyer et al., "PaliGemma: A versatile 3B VLM for transfer," arXiv:2407.07726, 2024.

[4] K. Black et al., "π0: A Vision-Language-Action Flow Model for General Robot Control," RSS, 2025.

[5] A. Brohan et al., "RT-1: Robotics Transformer for Real-World Control at Scale," RSS, 2023.

[6] R. Cadene et al., "LeRobot: State-of-the-art Machine Learning for Real-World Robotics in PyTorch," 2024.

[7] L. Chen, N. M. Moorman, M. C. Gombolay, "ELEMENTAL: Interactive Learning from Demonstrations and VLMs for Reward Design in Robotics," ICML, 2025.

[8] J. Cohen, E. Rosenfeld, Z. Kolter, "Certified Adversarial Robustness via Randomized Smoothing," ICML, 2019.

[9] S. Fei et al., "LIBERO-Plus: In-depth Robustness Analysis of VLA Models," arXiv:2510.13626, 2025.

[10] L. Gong et al., "AutoFocus-IL: VLM-based Saliency Maps for Data-Efficient Visual IL," arXiv:2511.18617, 2025.

[11] B. Häon, K. C. Stocking, I. Chuang, C. Tomlin, "Mechanistic Interpretability for Steering VLA Models," CoRL, 2025.

[12] H. Huang et al., "OTTER: A VLA Model with Text-Aware Visual Feature Extraction," ICML, 2025.

[13] W. Huang et al., "VoxPoser: Composable 3D Value Maps for Robotic Manipulation with LLMs," CoRL, 2023.

[14] B. Ichter et al., "Do As I Can, Not As I Say: Grounding Language in Robotic Affordances," CoRL, 2023.

[15] S. James, Z. Ma, D. R. Arrojo, A. J. Davison, "RLBench: The robot learning benchmark & learning environment," RAL, 2020.

[16] N. Kachaev et al., "Don't Blind Your VLA: Aligning Visual Representations for OOD Generalization," AAMAS, 2025.

[17] M. J. Kim, C. Finn, P. Liang, "Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success," RSS, 2025.

[18] M. J. Kim et al., "OpenVLA: An Open-Source Vision-Language-Action Model," CoRL, 2024.

[19] C. Li et al., "DTP: A Simple yet Effective Distracting Token Pruning Framework for VLA Models," arXiv:2601.16065, 2026.

[20] H. Lu et al., "Probing a VLA for Symbolic States and Integration into a Cognitive Architecture," ICAD, 2025.

[21] O. Mees et al., "Octo: An Open-Source Generalist Robot Policy," ICRA Workshop, 2024.

[22] C. Mitra et al., "Mechanistic Finetuning of VLA Models via Few-Shot Demonstrations," arXiv:2511.22697, 2025.

[23] M. Molinari et al., "Emergent World Representations in OpenVLA," arXiv:2509.24559, 2025.

[24] N. Nayakanti et al., "Wayformer: Motion Forecasting via Simple & Efficient Attention Networks," ICRA, 2023.

[25] A. Y. A. Omaisan, I. S. Mohamed, "Towards Accessible Physical AI: LoRA-Based Fine-Tuning of VLA Models," arXiv:2512.11921, 2025.

[26] J. Pearl, "Probabilistic Reasoning in Intelligent Systems," Morgan Kaufmann, 1988.

[27] J. Pearl, "Causality: Models, Reasoning, and Inference," 2nd ed., Cambridge Univ. Press, 2009.

[28] J. Pearl, "The Do-Calculus Revisited," UAI, 2012.

[29] Z. Peng et al., "Counterfactual VLA: Self-Reflective VLA with Adaptive Reasoning," arXiv:2512.24426, 2025.

[30] V. Petsiuk, A. Das, K. Saenko, "RISE: Randomized Input Sampling for Explanation of Black-box Models," BMVC, 2018.

[31] H. Salman et al., "Provably Robust Deep Learning via Adversarially Trained Smoothed Classifiers," NeurIPS, 2019.

[32] L. X. Shi et al., "Hi Robot: Open-Ended Instruction Following with Hierarchical VLA Models," ICML, 2025.

[33] O. S. Tas, R. Wagner, "Words in Motion: Extracting Interpretable Control Vectors for Motion Transformers," ICLR, 2025.

[34] T. S. Verma, J. Pearl, "Equivalence and Synthesis of Causal Models," 2022.

[35] Z. Wang et al., "PhysiAgent: An Embodied Agent Framework in Physical World," arXiv:2509.24524, 2025.

[36] S. Wen, S. Yang, S. Fu, J. Zhang, L. Hu, D. Wang, "Concept-Based Dictionary Learning for Inference-Time Safety in VLA Models," 2025.

[37] R. J. Williams, D. Zipser, "A learning algorithm for continually running fully recurrent neural networks," Neural Computation, 1989.

[38] Y. Wu et al., "Do What You Say: Steering VLA via Runtime Reasoning-Action Alignment Verification," arXiv:2510.16281, 2025.

[39] S. Yin et al., "Towards Reliable LLM-based Robot Planning via Combined Uncertainty Estimation," arXiv:2510.08044, 2025.

[40] X. Zhai, B. Mustafa, A. Kolesnikov, L. Beyer, "Sigmoid loss for language image pre-training," ICCV, 2023.

[41] D. Zhang et al., "CoC-VLA: Chain-of-Causality VLA for Explainable Autonomous Driving," arXiv:2511.19914, 2025.

[42] D. Zhang et al., "Pure Vision Language Action (VLA) Models: A Comprehensive Survey," arXiv:2509.19012, 2025.

[43] H. Zhang et al., "ReinboT: Amplifying Robot Visual-Language Manipulation with Reinforcement Learning," ICML, 2025.

[44] J. Zhang et al., "InSpire: VLA Models with Intrinsic Spatial Reasoning," arXiv:2505.13888, 2025.

[45] J. Zhang et al., "UP-VLA: A Unified Understanding and Prediction Model for Embodied Agent," ICML, 2025.

[46] Q. Zhao et al., "CoT-VLA: Visual Chain-of-Thought Reasoning for VLA Models," CVPR, 2025.

[47] H. Zhen et al., "3D-VLA: A 3D Vision-Language-Action Generative World Model," ICML, 2024.

[48] R. Zheng et al., "TraceVLA: Visual Trace Prompting Enhances Spatial-Temporal Awareness for Generalist Robotic Policies," ICLR, 2025.

[49] Y. Zhong et al., "A Survey on Vision-Language-Action Models: An Action Tokenization Perspective," arXiv:2507.01925, 2025.

[50] J. Zhou et al., "Exploring the Limits of VLA Manipulation in Cross-task Generalization," NeurIPS, 2025.

[51] Z. Zhou et al., "ChatVLA-2: VLA Model with Open-World Embodied Reasoning," arXiv:2505.21906, 2025.

[52] B. Zitkovich et al., "RT-2: Vision-language-action models transfer web knowledge to robotic control," CoRL, 2023.
