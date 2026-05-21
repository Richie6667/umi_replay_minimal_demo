#!/usr/bin/env bash
set -euo pipefail

python3 -m umi.replay \
  --experiment large_1 \
  --physical-grasp \
  --out-dir umi/out/fake_large_1 \
  --video-width 640 \
  --video-height 480 \
  --render-stride 1
