"""
Step 240 (companion compression manuscript): trims the asymmetric white space of the figures (heat map, simulation, comparison, kernel access pattern) with pdfcrop so that the content is exactly centered
when placed with \centering. Run AFTER 179_, 213_, 235_ and 239_ (PEND=1). Printed size: the width of \includegraphics in the manuscript = width of the trimmed file / text width (466 pt).
Usage (from this folder): python 240_pusatkan_gambar_pendamping.py
"""
import os, subprocess, re
D = os.path.join('..', 'draft_publikasi_1', 'tabel_pend')
NAMES = ['fig_pend_heatmap', 'fig_pend_sim_gabung', 'fig_pend_sim_ukur', 'pd_fig_dev_scatter_gather']
for n in NAMES:
    for sfx in ('', '_id'):
        p = os.path.join(D, f'{n}{sfx}.pdf')
        subprocess.run(['pdfcrop', '--margins', '4', p, p], check=True, capture_output=True)
        w = float(re.search(r'<page width="([\d.]+)"', subprocess.run(['pdftotext', '-bbox', p, '-'], capture_output=True, text=True).stdout).group(1))
        print(f'{n}{sfx}: {w:.0f} pt, width relative to the text = {w / 466:.3f}')
