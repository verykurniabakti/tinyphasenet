"""
Step 239 (companion compression manuscript): trade-off figure (fig_pend_dotplot) and heat map (fig_pend_heatmap), English and Indonesian, with font sizes that are legible at the printed size
(at least 6.4 pt at the printed width). Runs 201_tabel_tangga.py as it is with a few replacements of figure and font sizes, and the output path is redirected to a temporary folder
so that the other tables and numbers do not change; only four figure files are copied to ../draft_publikasi_1/tabel_pend/.
Usage (from this folder): python 239_gambar_pendamping_terbaca.py
"""
import os, shutil, tempfile
src = open('201_tabel_tangga.py').read()
TMP = tempfile.mkdtemp() + '/'
a = "OUT = '../draft_publikasi_1/tabel_pend/'"
assert a in src; src = src.replace(a, f"OUT = {TMP!r}")
R = [("figsize=(7.8, 6.3), dpi=300, sharey=True, gridspec_kw=dict(width_ratios=[1.1, 1, 0.8], wspace=0.07)", "figsize=(5.6, 5.4), dpi=300, sharey=True, gridspec_kw=dict(width_ratios=[1.1, 1, 0.8], wspace=0.16)"),
     ("fm_.format(r[key]), va='center', fontsize=5.6,", "fm_.format(r[key]), va='center', fontsize=6.4,"),
     ("ax.set_title(ttl, fontsize=7.4, fontweight='bold', pad=4); ax.tick_params(labelsize=6.2)", "ax.set_title(ttl, fontsize=7.2, fontweight='bold', pad=5); ax.tick_params(labelsize=6.4)"),
     ("axes[0].set_yticklabels([r['lab'] for r in rows], fontsize=6.2)", "axes[0].set_yticklabels([r['lab'] for r in rows], fontsize=6.4)"),
     ("va='center', fontsize=5.4, color='#475569', clip_on=False)", "va='center', fontsize=6.4, color='#475569', clip_on=False)"),
     ("transform=axes[2].get_yaxis_transform(), fontsize=6.2, fontweight='bold'", "transform=axes[2].get_yaxis_transform(), fontsize=6.4, fontweight='bold'"),
     ("loc='upper center', ncol=4, fontsize=6.3, frameon=False, bbox_to_anchor=(0.45, 0.995))", "loc='lower center', ncol=2, fontsize=6.4, frameon=False, bbox_to_anchor=(0.5, 0.0))"),
     ("fig.subplots_adjust(left=0.2, right=0.80, top=0.925, bottom=0.05); fig.savefig(OUT + f'fig_pend_dotplot{sfx}.pdf')", "fig.subplots_adjust(left=0.26, right=0.76, top=0.955, bottom=0.115); fig.savefig(OUT + f'fig_pend_dotplot{sfx}.pdf', bbox_inches='tight')"),
     ("axes[1].set_xticks([50, 100, 200, 500, 1000]); axes[1].set_xticklabels(['50', '100', '200', '500', '1000']); axes[2].set_xticks([48, 96, 192, 384]); axes[2].set_xticklabels(['48', '96', '192', '384'])", "axes[1].set_xticks([50, 200, 1000]); axes[1].set_xticklabels(['50', '200', '1000']); axes[2].set_xticks([48, 192]); axes[2].set_xticklabels(['48', '192'])"),
     ("ax.text(r[key] * (1.13 if lgx else 1) + (0 if lgx else 0.8), y_, fm_.format(r[key]), va='center',", "ax.text(r[key] * (1.2 if lgx else 1) + (0 if lgx else 1.5), y_, fm_.format(r[key]), va='center',"),
     ("axes[2].text(1.06, -1.4, T['by'],", "axes[2].text(1.06, -0.9, T['by'],"),
     ("s=34, marker='o'", "s=21, marker='o'"),
     ("markersize=6, label=T['c1']", "markersize=4.2, label=T['c1']"), ("markersize=6, label=T['c2']", "markersize=4.2, label=T['c2']"), ("markersize=6, label=T['nd']", "markersize=4.2, label=T['nd']"), ("markersize=6, label=T['dd']", "markersize=4.2, label=T['dd']"),
     ("ax.axhspan(y_ - 0.5, y_ + 0.5, color='#fef3c7', zorder=0)", "ax.axhspan(y_ - 0.5, y_ + 0.5, color='#e6ebf2', zorder=0)"),
     # heatmap
     ("fl='File size (KB, log)', ac='Activation memory (KB, log)'", "fl='File (KB)', ac='Act. memory (KB)'"),
     ("f1='Mean F1-score (%)'", "f1='Mean F1 (%)'"),
     ("fl='Ukuran berkas (KB, log)', ac='Memori aktivasi (KB, log)'", "fl='Berkas (KB)', ac='Mem. aktivasi (KB)'"),
     ("f1='F1-score rerata (%)'", "f1='F1 rerata (%)'"),
     ("(74, 100.8), False", "(74, 105), False"), ("(45, 1700), True", "(45, 3000), True"), ("(36, 560), True", "(36, 1100), True"),
     ("fontsize=6.4, color='white' if (v - vmin)", "fontsize=7.2, color='white' if (v - vmin)"),
     ("ax.set_yticklabels(labs, fontsize=6.4)", "ax.set_yticklabels(labs, fontsize=7.2)"),
     ("['STEAD', 'INSTANCE', 'ETHZ', 'TXED', T['mean']], fontsize=6.8)", "['STEAD', 'INSTANCE', 'ETHZ', 'TXED', T['mean']], fontsize=7.4)"),
     ("cb.ax.tick_params(labelsize=6)", "cb.ax.tick_params(labelsize=7)")]
for x, y in R:
    assert x in src, x[:70]; src = src.replace(x, y)
exec(compile(src, '201_tabel_tangga.py', 'exec'), {'__name__': '__main__'})
D = os.path.join('..', 'draft_publikasi_1', 'tabel_pend')
for n in ('fig_pend_dotplot.pdf', 'fig_pend_dotplot_id.pdf', 'fig_pend_heatmap.pdf', 'fig_pend_heatmap_id.pdf'): shutil.copy(TMP + n, os.path.join(D, n))
print('done: dot plot and heat map')
