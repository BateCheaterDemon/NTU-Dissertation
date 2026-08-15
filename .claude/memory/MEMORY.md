# 项目记忆索引

NTU 学位论文:Understanding and reasoning about safety in Vision Language Action models

- [NTU Dissertation VLA Safety](ntu-dissertation-vla-safety.md) — 学位论文核心决策:因果诊断驱动的推理约束,π0.5 主 backbone,纯仿真,单机
- [VLA Safety Literature 2025](vla-safety-literature-2025.md) — SafeVLA/AEGIS/LIBERO-Safety/ISS 等关键文献与定位

- [Baseline 仓库与环境](baseline-repos-env.md) — AEGIS(三合一锚点)/openpi/LIBERO/ISS 仓库、权重、Python 版本、uv 环境方案
- [AEGIS CBF 实现剖析](aegis-cbf-implementation.md) — CBF-QP 细节、VLM(智谱+GroundingDINO)依赖真相与模拟器几何降级路径
- [uv 产物外迁](uv-store-outside-home.md) — 用户要求:解释器/缓存放项目同级 uv-store,不进 ~/.local,已 gitignore

## 进度日志
- `复现进度.md` — baseline 复现逐步进展(已完成/进行中/待办,环境决策记录)

## 项目文件

- `研究计划.md` — 完整研究计划(定位、方法、baseline、指标、时间线、风险)
- `章节规划.md` — 学位论文逐章规划(复现/改进划分,全局账本)
- `创新点.md` — 创新点论证与竞争风险分析
- `reference/` — 论文 PDF 与分析
  - `Embodied_Interpretability_2605.00321.pdf` — ISS 原论文(贡献 B 方法原型)
  - `Embodied_Interpretability_分析.md` — ISS/NMR 精确设计分析与对计划的影响
  - `ISS_论文_参考文献.md` — 该论文 52 条参考文献(分主题,供学位论文引用)
