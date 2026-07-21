#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
python="${PYTHON:-python3.12}"

cd "$root"
"$python" -m pytest tests/mlx_export -q
"$python" -m ruff check src/boltz_mlx_export tests/mlx_export
xcrun swift-format lint --strict --recursive Package.swift Sources/BoltzMLX Sources/BoltzMLXCLI tests/BoltzMLXTests
xcodebuild test \
  -scheme BoltzMLX \
  -destination 'platform=macOS,arch=arm64' \
  -skipPackagePluginValidation
xcodebuild build \
  -scheme BoltzMLXCLI \
  -destination 'platform=macOS,arch=arm64' \
  -skipPackagePluginValidation
scripts/build_ios_demo.sh simulator

if [[ -n "${BOLTZ_CHECKPOINT:-}" && -n "${BOLTZ_MLX_MODEL:-}" ]]; then
  "$python" -m boltz_mlx_export export-model \
    --checkpoint "$BOLTZ_CHECKPOINT" \
    --output "$BOLTZ_MLX_MODEL"
fi
