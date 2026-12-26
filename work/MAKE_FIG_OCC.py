#!/usr/bin/env python3
"""Regenerate Figure 1 from the original vector source.
Requires svgwrite==1.4.3, cairosvg==2.8.2 and Pillow (in matplotlib deps).
This figure summarizes the manuscript's stored 24V outcomes, not a re-fit.
"""
from pathlib import Path
import subprocess,sys,shutil
import cairosvg
from PIL import Image
here=Path(__file__).resolve().parent
subprocess.run([sys.executable,str(here/'MAKE_FIG1_TOP_TIER.py')],check=True)
master=here/'fig_occ_schema.svg'
paper=here.parent/'paper'
(paper/'figs').mkdir(exist_ok=True,parents=True)
(paper/'figs_600dpi').mkdir(exist_ok=True,parents=True)
shutil.copy2(master,paper/'figs/fig_occ_schema.svg')
cairosvg.svg2pdf(url=str(master),write_to=str(paper/'figs/fig_occ_schema.pdf'))
# Render at 600 dpi by matching the SVG's physical width and height.
raw=here/'_fig1_tmp.png'
cairosvg.svg2png(url=str(master),write_to=str(raw),dpi=600,background_color='white')
Image.open(raw).convert('RGB').save(paper/'figs_600dpi/fig_occ_schema.png',dpi=(600,600),optimize=True)
raw.unlink()
print('Figure 1 regenerated:',paper/'figs/fig_occ_schema.pdf')
