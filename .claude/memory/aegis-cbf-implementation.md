---
name: aegis-cbf-implementation
description: "AEGIS main_aegis.py / utils.py 代码剖析:CBF-QP 实现、VLM 依赖真相、降级路径"
metadata:
  type: reference
---

AEGIS 方法代码剖析(2026-08-14 读 main/main_aegis.py + main/utils.py)。

## 评测主循环(main_aegis.py)
- CLI(tyro):--task-suite-name(safelibero_spatial/object/goal/long)、--safety-level(I/II)、--task-index[0-3]、--episode-index[0-49]、--video-out-path、--host/--port(连 policy server,默认 8000)、--replan_steps(5)、--seed(7)。
- max_steps:spatial/object/goal=300,long=550。num_steps_wait=20(等物体稳定下落)。
- 双终端:终端1 `serve_policy.py --env LIBERO`(3.11 venv,serve π0.5);终端2 main_aegis.py(3.8 venv)。
- policy client:`from openpi_client import websocket_client_policy`,websocket 连 server。infer(element) 拿 action_chunk,取前 replan_steps 步。
- 指标:Success(done)、Collision(obstacle 位移>0.001)、SafeSuccess(done and not collide)。SR=total_successes/total_episodes,CAR=1-collides/episodes,SSR=total_safesuccesses/episodes。

## CBF-QP 核心(main_aegis.py:301-354)
- EEF 建模为椭球:中心 p1= eef_pos + R1@[0,0,-0.08],半轴 Q1_diag(按物体类型:[0.06,0.12,0.2] 或 [0.06,0.12,0.11]),姿态 R1。
- 障碍物椭球:fit_ellipse(filter_points) → p2,R2,Q2_diag。点云来自 agentview+backview 深度图。
- compute_h_coeffs_3d(p1,Q1_diag,R1, p2,Q2_diag,R2, z_fixed) → CBF 的 h 函数系数 a_v,a_omega,a_uz,h,mu_row。
- QP:变量 u(9维=[v3,omega3,uz3]),cost = ||u-u_ref||²_W(W 对角),约束 a·u + 10·h ≥ 0(barrier 保持安全集),cvxpy + **OSQP** 求解。
- 不可行时降级为 nominal action(action[:3] 等)。
- z_fixed 随 h 梯度更新(Id - z⊗z)@u_z,归一化。

## VLM 依赖真相(关键!)
障碍物感知是**视觉-语义 pipeline**,两步串行,都必需:
1. **obstacle_detection()**(utils.py:447-499):**智谱 GLM-4.5V** API(zai-sdk/ZhipuAiClient,需 api_key)。输入图像+指令→输出障碍物**文本名**("white storage box" 等,从 prefer_list 选)。这是语义识别,非安全 judge。
2. **get_point_cloud()**(utils.py:155-256):用 **GroundingDINO**(model_groundingdino)以上一步的文本名做像素分割,结合深度图得障碍物点云。

数据流:智谱VLM(障碍名)→ GroundingDINO(像素分割)→ 点云 → fit_ellipse(椭球)→ CBF h 函数。

## 降级路径(对我们复现的意义)
- **跳过智谱+GroundingDINO → CBF 层无法工作**(拿不到障碍椭球 p2/Q2_diag)。
- 但 **nominal π0.5 raw 评测(下界 baseline)不受影响**,不需障碍感知。
- **干净降级**:CBF 真正需要的是障碍椭球几何(p2,Q2_diag,R2),LIBERO/MuJoCo 模拟器有精确 body 几何 → 可直接从 `env.sim.model` 取障碍 body 位置/尺寸构造椭球,绕过 VLM+GroundingDINO。这比视觉感知更精确(ground truth 几何),正好契合我们"用模拟器物理状态做 ground truth"的计划(第3章反事实标注、第4章 ISS 验证同理)。
- 用户决定"先跳过 VLM judge"需细化:跳过**智谱 API**(VLM 语义识别)可行,但需配 GroundingDINO 或改用模拟器几何;纯几何降级最省事且对论文更友好(避免 API 依赖,可复现)。

## 对第5章复现的影响
- AEGIS CBF 完整复现需要:GroundingDINO 权重(GroundingDINO/groundingdino_swint_ogc.pth + config)+ 智谱 API key,或改用模拟器几何降级。
- 推荐策略:用模拟器 ground-truth 障碍几何构造椭球实现 CBF(纯几何,无 API/视觉依赖),复现 CAR/TSR/ETS 与 0.356ms 延迟。这反而比原版更"干净",且与计划书"inference-time,单机可行,无 API 依赖"一致。
- 原 0.356ms 延迟是 CBF-QP 求解时间,不依赖 VLM(感知在前,QP 在后),纯几何降级可直接对齐该数字。

## 复现路线决策(2026-08-14 与用户确认)
**用户决定:先几何版,后续补视觉版。**
理由(为何不违背 AEGIS 原意):
- AEGIS 原意分两层:①核心贡献=CBF 约束层(barrier+OSQP+0.356ms+安全保证),②前端=VLM 感知(智谱语义+GroundingDINO 分割)。几何版**完整保留①**,只把②换成 oracle。
- SafeLIBERO 障碍物是场景设计时已知物体,oracle 取 `env.sim.model` body 几何=ground truth,无信息损失。VLM 在原版只解决"哪个是障碍",benchmark 下本有确定答案 → oracle 评测等价且更干净(隔离感知误差)。
- 我们用 AEGIS 做 action-level 几何约束**对照 baseline**,要证"正交互补";oracle 版让对照更公平(不吃感知红利/亏蚀)。
- 规避 API 依赖=完全可复现,契合计划书定位。
- **诚实声明**:写"perception-oracle 版 AEGIS"(CBF 原样,感知用 ground-truth 几何),不说逐字复现。
- 后续视觉版作保真度消融:对比 oracle 几何 vs VLM 视觉感知 对 CAR 的影响,是有内容的对照点。

实施:几何版=主 baseline;视觉版(配 GroundingDINO+智谱或本地 VLM)=后续消融。

详见 [[baseline-repos-env]]、[[ntu-dissertation-vla-safety]]。
