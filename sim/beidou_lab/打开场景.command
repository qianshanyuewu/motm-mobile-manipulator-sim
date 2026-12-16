#!/bin/zsh
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
for interpreter in "$PWD/.venv/bin/python" "$(command -v python3 || true)"; do
  if [[ -x "$interpreter" ]] && "$interpreter" -c 'import mujoco,glfw,numpy; assert int(mujoco.__version__.split(".")[0]) >= 4' 2>/dev/null; then
    exec "$interpreter" view.py "$@"
  fi
done
echo "缺少 MuJoCo 4。请按 README.md 中的说明安装运行环境。"
exit 1
