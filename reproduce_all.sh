#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "1. Running module isolation and unit test suite..."
.venv/bin/pytest -v

echo "2. Regenerating publication figures from saved experimental logs..."
.venv/bin/python manuscript/generate_figures.py

echo "3. Compiling LaTeX manuscript to PDF..."
(cd manuscript && tectonic main.tex)

echo "4. Building arXiv source bundle (manuscript/arxiv_submission.tar.gz)..."
(cd manuscript && tar -czf arxiv_submission.tar.gz main.tex figures/fig1_premise_expansion.pdf figures/fig2_causal_probing_bottleneck.pdf figures/fig3_lora_tipping_point.pdf figures/fig4_distilled_training.pdf)

echo "Done! Camera-ready PDF: manuscript/main.pdf | arXiv bundle: manuscript/arxiv_submission.tar.gz"
