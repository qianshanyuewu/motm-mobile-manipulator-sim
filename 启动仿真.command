#!/bin/bash

project_dir="$(cd -- "$(dirname -- "$0")" && pwd)" || exit 1
sim_dir="$project_dir/sim"
python="$sim_dir/.venv/bin/python"

if [[ ! -x "$python" ]]; then
    printf '无法启动仿真：找不到可用的 Python 虚拟环境。\n请检查：%s\n' "$python" >&2
    exit 1
fi

exec "$python" "$sim_dir/web_sandbox_server.py" --open-browser "$@"
