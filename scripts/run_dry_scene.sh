#!/usr/bin/env bash
set -euo pipefail

python3 -m umi.replay \
  --experiment large_1 \
  --dry-run \
  --out-dir umi/out/dry_large_1
