---
name: baseline-repos-env
description: "Baseline 复现所需的开源仓库、权重、Python 环境、依赖版本清单"
metadata:
  type: reference
---

Baseline 复现锚点(2026-08-14 探查确认):

## AEGIS/VLSA(三合一锚点)
- 仓库:https://github.com/THU-RCSCT/vlsa-aegis(MIT)
- 自带 `openpi/`(π0.5 policy serving)+ `safelibero/`(benchmark)+ `main/`(AEGIS CBF 方法)。直接 clone 即得三条 baseline。
- 结构:`main/main_aegis.py`(AEGIS 主评测)、`scripts/serve_policy.py --env LIBERO`(单独终端 serve π0.5)、`safelibero/`(4 suite/16 task/32 scenario/1600 episode,每 scenario 50 episode,`.pruned_init` 存 qpos+qvel,`.bddl` 定义物体)。
- HF 数据集:https://huggingface.co/datasets/THURCSCT/SafeLIBERO
- clone 路径:`/vePFS-Mindverse/user/intern/wenxi/personal/vlsa-aegis`(与 NTU-Dissertation 同级,本项目 .gitignore 已忽略)。浅克隆 `--depth 1`,约 1.1G。
- 环境用 uv 建,两个 venv(注意:requirements 文件揭示的真实依赖与 README 的 "cu113" 描述有出入):
  - **`.aegis_venv`(Python 3.11.15)** ✅ 已建成(7.6G):sync 根 `requirements.txt`。**实际是 torch 2.7.1 + nvidia-*-cu12==12.6.* + jax 0.5.3/cuda12 + transformers 4.53.2 + mujoco 2.3.7 + lerobot + `-e ./openpi`**。与机器 cuda12.6 匹配。已验证:`torch.cuda` 见 2×A800,`jax.devices()`=[CudaDevice(0,1)],`import openpi` 正常。后台 sync 需带 `VIRTUAL_ENV=$PWD/.aegis_venv`(后台 shell 无激活态)。
  - **`main/.venv`(Python 3.8.20)** ⏳ sync 中:sync `main/requirements.txt`。这才是 torch 1.11.0+cu113 + transformers 4.21.1 + mujoco 3.2.3 + robosuite 1.4.1 + cvxpy(CBF QP)+ groundingdino + zhipuai。老依赖。sync 前处理:`sed` 去 `+cu113` 后缀(清华源只有纯 `torch==1.11.0`,manylinux bundle cuda 等价);去 `-e openpi-client` 行(uv sync 不支持,单独 `uv pip install -e`)。
  - safelibero benchmark 评测用 3.8 venv(`PYTHONPATH=$PWD/safelibero`)。

## uv 产物外迁(2026-08-14 用户要求)
- uv 解释器与缓存**已从 `~/.local/share/uv`、`~/.cache/uv` 迁至项目同级**:`/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/`(147M python + 17G cache)。
- 环境变量已持久化到 `~/.zshrc` + `~/.bashrc`:
  - `UV_PYTHON_INSTALL_DIR=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/python`
  - `UV_CACHE_DIR=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/cache`
  - `UV_HTTP_TIMEOUT=600` / `UV_CONCURRENT_DOWNLOADS=3` / `UV_LINK_MODE=copy`
- 旧位置已删除。`uv python list` 已认新路径(3.11.15、3.8.20 均标 installed)。
- `personal/.gitignore` 兜底屏蔽 `vlsa-aegis/` 与 `uv-store/`;NTU-Dissertation/.gitignore 亦显式声明。项目完全自包含,不污染 home/local。
- **额外收益**:cache 与 venv 同盘 → 硬链接生效(此前跨盘只能 copy),`UV_LINK_MODE=copy` 仍留作兼容,后续可去掉以恢复 hardlink 速度。
- π0.5 权重:`serve_policy.py --env LIBERO` 默认 checkpoint 是 `./checkpoints/pi05_libero`(本地),但 `pi05_libero` config 的 weight_loader 指 `gs://openpi-assets/checkpoints/pi05_base/params` → 首次 serve 自动从 GCS 拉到 `~/.cache/openpi`。无需 HF token(GCS 公开)。
- SafeLIBERO benchmark 数据:HF `THURCSCT/SafeLIBERO`;仓库 `safelibero/` 已含场景定义(`.bddl` + `.pruned_init`)。
- 额外手动步骤(按用户决定暂缓):GroundingDINO 权重到 `GroundingDINO/`;ZhipuAiClient API key(utils.py)——**用户选择先跳过 VLM judge 部分**,先复现 CBF 几何层 + π0.5 raw 评测。

## openpi / π0.5(官方)
- 仓库:https://github.com/Physical-Intelligence/openpi
- Python 3.11,uv 管理:`GIT_LFS_SKIP_SMUDGE=1 uv sync` + `uv pip install -e .`
- transformers **4.53.2 严格**(会替换系统的 4.57);JAX 为主框架,也支持 PyTorch 路径(`train_pytorch.py`,需打 transformers_replace 补丁)。
- 原生支持 LIBERO:`pi05_libero` config,`examples/libero/` 转换脚本,`src/openpi/policies/libero_policy.py`。
- 权重在 GCS 非 HF:`gs://openpi-assets/checkpoints/pi05_libero` 等,`serve_policy.py` 自动下载到 `~/.cache/openpi`。

## LIBERO(原始,非 SafeLIBERO)
- 仓库:https://github.com/Lifelong-Robot-Learning/LIBERO
- Python 3.8.13,torch 1.11+cu113。`pip install -r requirements.txt && pip install -e .`
- 数据:`benchmark_scripts/download_libero_datasets.py`(可选 `--use-huggingface`,HF: yifengzhu-hf/LIBERO-datasets)。四 suite:libero_spatial/object/goal/100。
- 无 SafeLIBERO 变体(那在 AEGIS 仓库内)。

## ISS(Embodied Interpretability, arXiv 2605.00321)
- **无公开代码**:arXiv "Code" 栏无 GitHub 链接,GitHub/全网搜不到实现。需自行实现 interventional masking(Eq.6 理想 KL / Eq.16 MSE 代理 / NMR Eq.10)。原 backbone π0.5 on AGNOSTOS/RLBench。详见 [[ntu-dissertation-vla-safety]] 与 reference/Embodied_Interpretability_分析.md。

## 环境/算力现状
- 两张 A800-80GB,cuda 12.6 驱动。系统无 conda,已装 uv 0.12.4(~/.local/bin)。
- pip 镜像清华源;HF/GitHub/arxiv 均通;HF 未登录(π0.5 权重公开 GCS 无需 token;SafeLIBERO HF `THURCSCT/SafeLIBERO` 确认 `gated:false` 无需 token)。
- **uv sync 稳定配方**:单清华源 `--index-url https://pypi.tuna.tsinghua.edu.cn/simple --index-strategy=first-index` + `UV_CONCURRENT_DOWNLOADS=3` + `UV_HTTP_TIMEOUT=600`。多源 unsafe-best-match 会触发重试风暴;纯 PyPI 23KB/s 换清华源后 81MB/s。`av==14.4.0`(lerobot 录视频依赖,非核心)无全平台 wheel、源码编译需 ffmpeg7,从根 requirements 去除。

复现路径:clone vlsa-aegis 作锚点 → uv 建 3.11+3.8 两 venv → 下 pi0.5-libero 权重+SafeLIBERO 数据 → π0.5 raw 评测 → AEGIS CBF 评测 → 自行实现 ISS。相关 [[ntu-dissertation-vla-safety]]。
