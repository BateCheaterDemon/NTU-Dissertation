---
name: uv-store-outside-home
description: "用户要求:uv 解释器/缓存不放 ~/.local,迁到项目同级 uv-store 并 gitignore"
metadata:
  type: feedback
---

用户明确要求:uv 产物(Python 解释器 + 下载缓存)**不要放在 `~/.local` / `~/.cache`**,而是放在**与当前项目(NTU-Dissertation)同级的目录** `uv-store/`,并写 `.gitignore` 屏蔽避免上传。

**Why:** 让项目自包含,不污染 home/local;后续迁移/清理只动一个目录。附带收益:cache 与 venv 同盘 → uv 硬链接生效(此前跨盘只能 copy,引发降速警告)。

**How to apply:** 所有 uv 调用前确保环境变量(已写入 `~/.zshrc` + `~/.bashrc`):
- `UV_PYTHON_INSTALL_DIR=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/python`
- `UV_CACHE_DIR=/vePFS-Mindverse/user/intern/wenxi/personal/uv-store/cache`
- `UV_HTTP_TIMEOUT=600` / `UV_CONCURRENT_DOWNLOADS=3` / `UV_LINK_MODE=copy`

新机器迁移时:先设这些变量再建 venv,否则 uv 会默认回写到 `~/.local`。相关 [[baseline-repos-env]]。

**迁移已建 venv 的坑(2026-08-14 踩到)**:`cp -a` 复制解释器后,已有 venv 的 `bin/python` 符号链接仍指向**旧** `~/.local/share/uv/python/...` 路径(已删),导致 venv 失效。修复:重建符号链接 `ln -sf <uv-store-python>/bin/python3.x <venv>/bin/python` + 同修 `pyvenv.cfg` 的 `home=` 行。**教训**:迁移解释器后,所有已建 venv 的 symlink + pyvenv.cfg 都要重新指向新路径;或在迁移前用 `uv venv --relocatable` / 迁移后用 `uv venv --recreate` 重建。此后新建 venv 不受此影响(直接用新路径)。
