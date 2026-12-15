#!/usr/bin/env bash
# Clone the official Guardians of Generation code at the commit whose LLM messages the
# rewriter uses (read, not imported). Usage: bash scripts/setup_gog.sh [target directory]
set -euo pipefail
DEST="${1:-third_party/gog}"
COMMIT=9e8a3eb8580c56eb62a5cabb978746bced1fb76b
if [ ! -d "$DEST/.git" ]; then
  git clone https://github.com/sohambuilds/gogpipeline.git "$DEST"
fi
git -C "$DEST" fetch --quiet origin
git -C "$DEST" checkout --quiet "$COMMIT"
echo "GoG at $COMMIT in $DEST"
