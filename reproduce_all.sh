#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "1. Running module isolation and unit test suite..."
.venv/bin/pytest -v

echo "2. Regenerating v2 publication figures from saved experimental logs..."
.venv/bin/python manuscript/generate_figures.py

echo "3. Compiling camera-ready v2 PDF and double-blind anonymous PDF..."
.venv/bin/python - <<'EOF'
import re
from pathlib import Path
src = Path("manuscript/main.tex").read_text(encoding="utf-8")
anon = re.sub(
    r"\\author\{.*?\n\\date\{\}",
    "\\\\author{Anonymous Author(s)\\\\\\\\Under Double-Blind Review}\n\n\\\\date{}",
    src,
    flags=re.DOTALL,
)
Path("manuscript/main_anonymous.tex").write_text(anon, encoding="utf-8")
EOF
(
  cd manuscript
  tectonic main.tex
  tectonic main_anonymous.tex
  rm -f main_anonymous.log
  tar -czf arxiv_submission.tar.gz main.tex figures/fig1_finding_vs_using.pdf figures/fig2_counterfactual_dilution.pdf figures/fig3_natural_language_pilot.pdf figures/fig4_lora_capture.pdf
)

echo "Done! Built manuscript/main.pdf, manuscript/main_anonymous.pdf, and manuscript/arxiv_submission.tar.gz"
