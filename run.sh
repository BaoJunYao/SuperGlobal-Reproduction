#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1

case "${1:-help}" in
  prepare)
    python -m venv --system-site-packages .venv
    .venv/bin/python -m pip install --disable-pip-version-check \
      'numpy==1.26.4' 'opencv-python-headless==4.10.0.84' 'yacs==0.1.8' \
      'tqdm==4.67.1' 'gdown==5.2.0'
    .venv/bin/python prepare.py
    ;;
  check|evaluate)
    if [[ ! -x .venv/bin/python ]]; then
      echo '请先运行 bash run.sh prepare' >&2
      exit 1
    fi
    if [[ "$1" == check ]]; then
      .venv/bin/python evaluate.py --check
      exit 0
    fi
    mkdir -p results
    run_dir=$(mktemp -d "results/$(date +%Y%m%d-%H%M%S)-XXXX")
    echo "本次输出目录 $run_dir"
    .venv/bin/python evaluate.py "$run_dir" 2>&1 | tee "$run_dir/evaluation.log"
    ;;
  *)
    echo '用法：bash run.sh prepare | bash run.sh check | bash run.sh evaluate'
    [[ "${1:-help}" == help ]]
    ;;
esac
