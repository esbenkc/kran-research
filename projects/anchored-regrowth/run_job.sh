#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/runs
export UV_HTTP_TIMEOUT=600 UV_HTTP_RETRIES=5 CSL_MODEL=Qwen/Qwen3-8B NC_DEV=mps
uv sync --frozen --no-install-project --python 3.14
{
    git rev-parse HEAD
    echo 'bash run_job.sh'
    .venv/bin/python -V
    .venv/bin/python test_runner.py
    if [[ ! -s raw/cache_qwen3-8b/meta.json ]]; then
        .venv/bin/python cache.py
    fi
    /usr/bin/time -l .venv/bin/python -u train.py
} 2>&1 | tee -a data/run.log
