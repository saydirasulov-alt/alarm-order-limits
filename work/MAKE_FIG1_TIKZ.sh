#!/usr/bin/env bash
# Rebuild Figure 1 from the canonical TikZ source (requires pdflatex).
set -euo pipefail
cd "$(dirname "$0")/../paper/figs"
pdflatex -interaction=nonstopmode -halt-on-error fig_occ_schema_standalone.tex >/dev/null
mv -f fig_occ_schema_standalone.pdf fig_occ_schema.pdf
printf 'Figure 1 regenerated from TikZ: paper/figs/fig_occ_schema.pdf\n'
