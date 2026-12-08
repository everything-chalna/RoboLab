#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Prepare a fresh RunPod pod (runpod/pytorch, Ubuntu 22.04) for robolab_host.py.
# Usage on the pod: bash setup_pod.sh <upstream commit> [isaac50|isaac51|isaac60]
# Isaac Sim 5.0 and 5.1 crash in RTX start-up on 595-branch drivers; isaac60 (Python 3.12) is the
# fallback for such hosts.
# The policies/async_rlm code is copied in separately (rsync from the agent machine);
# assets come from upstream NVlabs/RoboLab at the commit the fork branch is based on.
# No credentials are needed or written: everything fetched here is public.
set -euo pipefail
COMMIT="$1"
EXTRA="${2:-isaac50}"
PYTHON=3.11
[ "$EXTRA" = isaac60 ] && PYTHON=3.12
REPO=/workspace/robolab
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git-lfs rsync libglu1-mesa libxt6 libxrandr2 libxi6 libxinerama1 libxcursor1 \
  libvulkan1 libegl1 >/dev/null
git lfs install --skip-repo >/dev/null
if [ ! -d "$REPO/.git" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/NVlabs/RoboLab.git "$REPO"
fi
cd "$REPO"
GIT_LFS_SKIP_SMUDGE=1 git checkout -q "$COMMIT"
git lfs pull
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv -q --python "$PYTHON"
GIT_LFS_SKIP_SMUDGE=1 uv sync -q --extra "$EXTRA"
mkdir -p /workspace/out
OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python -c "import isaacsim, isaaclab, torch; print('torch', torch.__version__, torch.cuda.is_available())"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "setup done"
