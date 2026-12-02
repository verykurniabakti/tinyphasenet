"""
Step 213 (summary of results for the companion and device manuscripts): two figures of the inference cost simulation.
  simulasi_biaya.pdf   : single-channel model; latency and energy per microcontroller, format and method (analytical model, Renode, static count). Plain numbers without a prefix.
  validasi_simulasi.pdf: ESP32-S3, twelve configurations (TinyPhaseNet and PhaseNet), latency of the analytical model and of the static count compared with the measurement (replacement kernel, mean of three seeds).
Source: results/final/simulasi_biaya_mcu.json (209_), renode_stm32.json (211_), xtensa_instruksi.json (212_), hw_tiga_seed.json. Usage (from this folder): python 213_gambar_simulasi.py
PEND=1 writes only the two simulation figures of the companion manuscript (English and Indonesian), with the format names 8/16 and 8/8, to ../draft_publikasi_1/tabel_pend/fig_pend_sim_{1ch,3ch}{,_id}.pdf.
"""
import json, os, statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = 'results/final/'; D = os.path.join('..', 'ringkasan_hasil_pendamping_perangkat', 'gambar')
S = json.load(open(R + 'simulasi_biaya_mcu.json')); RJ = json.load(open(R + 'renode_stm32.json'))['hasil']; XJ = json.load(open(R + 'xtensa_instruksi.json'))['hasil']; H = json.load(open(R + 'hw_tiga_seed.json'))
W = S['beban']; MAC = {f: W[f]['pw'] + W[f]['dw'] + W[f]['tc'] for f in ('1ch', '3ch')}
INK = '#0f172a'; MUT = '#475569'
id_ = lambda s: s.replace(',', '#').replace('.', ',').replace('#', '.')
fmt = lambda v: id_(f'{v:,.0f}' if v >= 100 else f'{v:,.1f}')
# (mcu, metode, format, ipm, mhz, mw, batas)
BRD = {'STM32F103': ('STM32F103', 72, 118.8, 'min. '), 'RP2040 (pendekatan Cortex-M0)': ('RP2040', 133, 82.5, 'maks. '), 'Teensy 4.1 (pendekatan i.MX RT1064)': ('Teensy 4.1', 600, 363.0, 'maks. '), 'RP2350 Hazard3 (pendekatan RV32IMAC)': ('RP2350 (Hazard3)', 150, 38.7, 'sek. ')}
COL = {'STM32F103': '#1d4ed8', 'ESP32-S3': '#b45309', 'RP2040': '#047857', 'Teensy 4.1': '#7c3aed', 'RP2350 (Hazard3)': '#b91c1c'}; MK = {'Model analitis': 's', 'Renode': 'D', 'Hitungan statis': '^'}
plt.rcParams.update({'font.family': 'sans-serif'})
from matplotlib.patches import Patch
TJALL = json.load(open(R + 'pendamping_tangga.json'))['R']


LAPORAN = os.environ.get('LAPORAN') == '1'   # LAPORAN=1: only the validation figure for the Fase 1 report (format 8/16 and 8/8) to ../../laporan_disertasi_vkb/media/fig_validasi_simulasi.pdf
PEND = os.environ.get('PEND') == '1'   # PEND=1: only the combined simulation figure of the companion manuscript, EN and ID, format names 8/16 and 8/8, to ../draft_publikasi_1/tabel_pend/fig_pend_sim_gabung{,_id}.pdf
TXS = {'id': dict(ttl_s=('F1-score rerata (%)', 'Latensi (ms, log)', 'Energi (mJ, log)'), ttl=('F1-score rerata (%)', 'Latensi per jendela (ms, log)', 'Energi per jendela (mJ, log)'), nopow='daya tidak tersedia', xt=['10', '100', '1.000', '10.000'], xe=['10', '100', '1.000'],
                  met={'Model analitis': 'model analitis', 'Renode': 'simulasi instruksi', 'Hitungan statis': 'hitungan statis'}, lg=('Model analitis', 'Simulasi instruksi (Renode)', 'Hitungan statis', 'tidak muat RAM', 'jendela 30,72 s'), fmt={'Float32': 'Float32', '16x8': '8/16', 'INT8': '8/8'}),
       'en': dict(ttl_s=('Mean F1-score (%)', 'Latency (ms, log)', 'Energy (mJ, log)'), ttl=('Mean F1-score (%)', 'Latency per window (ms, log)', 'Energy per window (mJ, log)'), nopow='power not available', xt=['10', '100', '1,000', '10,000'], xe=['10', '100', '1,000'],
                  met={'Model analitis': 'analytical model', 'Renode': 'instruction simulation', 'Hitungan statis': 'static count'}, lg=('Analytical model', 'Instruction simulation (Renode)', 'Static count', 'does not fit in RAM', 'window 30.72 s'), fmt={'Float32': 'Float32', '16x8': '8/16', 'INT8': '8/8'})}


def gambar(fam, nofit, judul, fname, lg='id', out=None):
    """One simulation figure for one input variant (fam = '1ch' or '3ch'): F1-score, latency and energy panels."""
    TX = TXS[lg]; fmt_l = fmt if lg == 'id' else (lambda v: f'{v:,.0f}' if v >= 100 else f'{v:,.1f}'); f1_l = (lambda v: id_(f'{v:.1f}')) if lg == 'id' else (lambda v: f'{v:.1f}')
    rows = []   # dict(mcu, met, fmt, lat, en, pre)
    for m in ('STM32F103', 'ESP32-S3', 'RP2040', 'Teensy 4.1', 'RP2350 (Hazard3)'):
        n = next((x for x in S['simulasi_asumsi'] if x['mcu'] == m and x['model'] == fam), None)
        if n: rows.append(dict(mcu=m, met='Model analitis', fmt='Float32', lat=n['latensi_ms'], en=n['energi_mj'], pre=''))
        for key, (lab, mhz, mw, b) in BRD.items():
            if lab != m: continue
            for f, nm in (('fp32', 'Float32'), ('16x8', '16x8'), ('int8', 'INT8')):
                ms = MAC[fam] * RJ[key][f]['instruksi_per_mac'] / (mhz * 1e3); pre = b if not (lab == 'RP2040' and f != 'fp32') else 'sek. '
                rows.append(dict(mcu=m, met='Renode', fmt=nm, lat=ms, en=(mw * ms / 1000 if mw else None), pre=pre))
        if m == 'ESP32-S3':
            for f, nm in (('fp32', 'Float32'), ('16x8', '16x8'), ('int8', 'INT8')):
                ms = MAC[fam] * XJ[f]['instruksi_per_mac'] / 240e3; rows.append(dict(mcu=m, met='Hitungan statis', fmt=nm, lat=ms, en=264.0 * ms / 1000, pre='min. '))
    y = []; cur = 0; prev = None   # row positions: one group per MCU with a gap
    for r in rows:
        if prev is not None and r['mcu'] != prev: cur += 0.7
        y.append(cur); cur += 1; prev = r['mcu']
    TJ = TJALL[fam]['separable']; F1 = {'Float32': TJ['fp32']['f1_mean4'], '16x8': TJ['q16x8']['f1_mean4'], 'INT8': TJ['int8']['f1_mean4']}   # F1 averaged over four datasets, independent of the board
    for r in rows: r['f1'] = F1[r['fmt']]
    fig, axes = plt.subplots(1, 3, figsize=((5.3, 4.7) if PEND else (10.2, 7.9)), dpi=300, sharey=True, gridspec_kw=dict(width_ratios=[0.75, 1.15, 1.0], wspace=0.06))   # PEND: native size = printed size (full text width), so that the 7-9 pt fonts print at 7-9 pt
    for ax, key, ttl, lim in zip(axes, ('f1', 'lat', 'en'), (TX['ttl_s'] if PEND else TX['ttl']), (((70, 111) if PEND else (70, 106)), (7, 90000), (1.0, 20000))):
        for r, y_ in zip(rows, y):
            if r['mcu'] in nofit: (ax.axhspan(y_ - 0.5, y_ + 0.5, facecolor='#e6ebf2', linewidth=0, zorder=0) if PEND else ax.axhspan(y_ - 0.5, y_ + 0.5, facecolor='#f1f5f9', edgecolor='#94a3b8', hatch='////', linewidth=0, alpha=0.9, zorder=0))
        for r, y_ in zip(rows, y):
            if r[key] is None: ax.text(lim[0] * 1.2, y_, TX['nopow'], fontsize=7.2, color=MUT, va='center', style='italic'); continue
            ax.hlines(y_, lim[0], r[key], color='#cbd5e1', linewidth=0.8, zorder=1)
            ax.scatter(r[key], y_, s=(21 if PEND else 40), marker=MK[r['met']], facecolor=COL[r['mcu']] if r['met'] != 'Model analitis' else 'white', edgecolor=COL[r['mcu']], linewidth=1.5, zorder=3)
            ax.annotate((f1_l(r['f1']) if key == 'f1' else fmt_l(r[key])), (r[key], y_), textcoords='offset points', xytext=(6, 0), va='center', fontsize=7.6, color=INK, zorder=4)
        if key != 'f1': ax.set_xscale('log'); ax.minorticks_off()
        ax.set_xlim(*lim); ax.set_title(ttl, fontsize=8.8, fontweight='bold', pad=5); ax.tick_params(labelsize=7.8); ax.grid(axis='x', linestyle='--', alpha=0.3, zorder=0)
        for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    axes[0].set_xticks([75, 85, 95]); axes[0].set_xticklabels(['75', '85', '95'])
    axes[1].axvline(30720, color='#dc2626', linewidth=1.0, linestyle=':', zorder=3)
    axes[1].set_xticks([10, 100, 1000, 10000]); axes[1].set_xticklabels(TX['xt']); axes[2].set_xticks([10, 100, 1000]); axes[2].set_xticklabels(TX['xe'])
    SHORT = {'en': {'Model analitis': 'analytical', 'Renode': 'instruction', 'Hitungan statis': 'static'}, 'id': {'Model analitis': 'analitis', 'Renode': 'instruksi', 'Hitungan statis': 'statis'}}[lg]
    axes[0].set_yticks(y); axes[0].set_yticklabels([(f"{TX['fmt'][r['fmt']]} \u00b7 {SHORT[r['met']]}" if PEND else f"{r['mcu']}, {TX['fmt'][r['fmt']]} ({TX['met'][r['met']]})") for r in rows], fontsize=7.8); axes[0].invert_yaxis()
    if PEND:   # MCU name once per group, rotated at the left, instead of repeating it in every row label
        for m_ in dict.fromkeys(r['mcu'] for r in rows):
            ys_ = [y_ for r, y_ in zip(rows, y) if r['mcu'] == m_]
            axes[0].text(-1.78, (min(ys_) + max(ys_)) / 2, m_.replace(' (', '\n('), transform=axes[0].get_yaxis_transform(), rotation=90, ha='center', va='center', fontsize=8.4, fontweight='bold', color=COL[m_])
    fig.legend(handles=[Line2D([0], [0], marker='s', color=MUT, markerfacecolor='white', linestyle='', markersize=(4 if PEND else 6), label=TX['lg'][0]), Line2D([0], [0], marker='D', color=MUT, linestyle='', markersize=(4 if PEND else 6), label=TX['lg'][1]), Line2D([0], [0], marker='^', color=MUT, linestyle='', markersize=(4.4 if PEND else 6.5), label=TX['lg'][2]),
                        (Patch(facecolor='#e6ebf2', edgecolor='#cbd5e1', label=TX['lg'][3]) if PEND else Patch(facecolor='#f1f5f9', edgecolor='#94a3b8', hatch='////', label=TX['lg'][3])), Line2D([0], [0], color='#dc2626', linestyle=':', linewidth=1.2, label=TX['lg'][4])], loc='lower center', ncol=(3 if PEND else 3), fontsize=7.8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(**(dict(left=0.37, right=0.985, top=0.955, bottom=0.19) if PEND else dict(left=0.27, right=0.975, top=0.95, bottom=0.14)))
    if PEND:   # printed at the text width: reduce the 7.6-8.8 pt fonts of the original (written for a wider canvas) to about 6.3-7.2 pt
        import matplotlib.text as _mt
        for t in fig.findobj(_mt.Text): t.set_fontsize(round(t.get_fontsize() * 0.82, 1))
    fig.savefig(out or os.path.join(D, fname)); plt.close(fig)


GAB = {'en': dict(sing={'Model analitis': 'analytical', 'Renode': 'instruction', 'Hitungan statis': 'static'}, lg=('Single-channel', 'Three-channel', 'Three-channel, does not fit in RAM', 'Neither model fits in RAM', 'Window 30.72 s')),
       'id': dict(sing={'Model analitis': 'analitis', 'Renode': 'instruksi', 'Hitungan statis': 'statis'}, lg=('Kanal tunggal', 'Tiga kanal', 'Tiga kanal, tidak muat di RAM', 'Kedua model tidak muat di RAM', 'Jendela 30,72 s'))}


def baris_simulasi(fam):
    """Simulation rows of one input variant, in the same order for single-channel and three-channel input."""
    rows = []
    for m in ('STM32F103', 'ESP32-S3', 'RP2040', 'Teensy 4.1', 'RP2350 (Hazard3)'):
        n = next((x for x in S['simulasi_asumsi'] if x['mcu'] == m and x['model'] == fam), None)
        if n: rows.append(dict(mcu=m, met='Model analitis', fmt='Float32', lat=n['latensi_ms'], en=n['energi_mj']))
        for key, (lab, mhz, mw, b) in BRD.items():
            if lab != m: continue
            for f, nm in (('fp32', 'Float32'), ('16x8', '16x8'), ('int8', 'INT8')):
                ms = MAC[fam] * RJ[key][f]['instruksi_per_mac'] / (mhz * 1e3)
                rows.append(dict(mcu=m, met='Renode', fmt=nm, lat=ms, en=(mw * ms / 1000 if mw else None)))
        if m == 'ESP32-S3':
            for f, nm in (('fp32', 'Float32'), ('16x8', '16x8'), ('int8', 'INT8')):
                ms = MAC[fam] * XJ[f]['instruksi_per_mac'] / 240e3; rows.append(dict(mcu=m, met='Hitungan statis', fmt=nm, lat=ms, en=264.0 * ms / 1000))
    return rows


def gambar_gabung(nofit1, nofit3, lg, out):
    """Combined figure of the companion manuscript: latency and energy panels; each row shows the single-channel model (filled circle) and the three-channel model (open circle)."""
    TX = TXS[lg]; G = GAB[lg]; val = fmt if lg == 'id' else (lambda v: f'{v:,.0f}' if v >= 100 else f'{v:,.1f}')
    A, B = baris_simulasi('1ch'), baris_simulasi('3ch')
    assert [(r['mcu'], r['met'], r['fmt']) for r in A] == [(r['mcu'], r['met'], r['fmt']) for r in B]
    y = []; cur = 0; prev = None
    for r in A:
        if prev is not None and r['mcu'] != prev: cur += 0.7
        y.append(cur); cur += 1; prev = r['mcu']
    ABU = '#64748b'
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 5.0), dpi=300, sharey=True, gridspec_kw=dict(wspace=0.05))
    for ax, key, ttl, lim in zip(axes, ('lat', 'en'), TX['ttl'][1:], ((2, 150000), (0.25, 40000))):
        for r, y_ in zip(A, y):
            if r['mcu'] in nofit1 and r['mcu'] in nofit3: ax.axhspan(y_ - 0.5, y_ + 0.5, color='#e6ebf2', linewidth=0, zorder=0)
        for a, b, y_ in zip(A, B, y):
            c = COL[a['mcu']]
            if a[key] is None or b[key] is None: ax.text(lim[0] * 1.5, y_, TX['nopow'], fontsize=6, color=MUT, va='center', style='italic'); continue
            ax.hlines(y_, a[key], b[key], color=c, alpha=0.35, linewidth=1.0, zorder=1)
            ax.scatter(a[key], y_, s=15, marker='o', facecolor=c, edgecolor=c, linewidth=1.1, zorder=3)
            silang = a['mcu'] in nofit3 and a['mcu'] not in nofit1
            ax.scatter(b[key], y_, s=(20 if silang else 15), marker=('X' if silang else 'o'), facecolor=(ABU if silang else 'white'), edgecolor=(ABU if silang else c), linewidth=1.1, zorder=3)
            ax.annotate(val(a[key]), (a[key], y_), textcoords='offset points', xytext=(-4, 0), ha='right', va='center', fontsize=6, color=INK, zorder=4)
            ax.annotate(val(b[key]), (b[key], y_), textcoords='offset points', xytext=(4, 0), ha='left', va='center', fontsize=6, color=INK, zorder=4)
        ax.set_xscale('log'); ax.minorticks_off(); ax.set_xlim(*lim); ax.set_title(ttl, fontsize=7.2, fontweight='bold', pad=4); ax.tick_params(labelsize=6.3); ax.grid(axis='x', linestyle='--', alpha=0.3, zorder=0)
        for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    axes[0].axvline(30720, color='#dc2626', linewidth=1.0, linestyle=':', zorder=3)
    axes[0].set_xticks([10, 100, 1000, 10000]); axes[0].set_xticklabels(TX['xt']); axes[1].set_xticks([1, 10, 100, 1000]); axes[1].set_xticklabels(['1'] + TX['xe'])
    axes[0].set_yticks(y); axes[0].set_yticklabels([f"{TX['fmt'][r['fmt']]}, {G['sing'][r['met']]}" for r in A], fontsize=6.3); axes[0].invert_yaxis()
    for m_ in dict.fromkeys(r['mcu'] for r in A):
        ys_ = [y_ for r, y_ in zip(A, y) if r['mcu'] == m_]
        axes[0].text(-0.445, (min(ys_) + max(ys_)) / 2, m_.replace(' (', '\n('), transform=axes[0].get_yaxis_transform(), rotation=90, ha='center', va='center', fontsize=6.8, fontweight='bold', color=COL[m_])
    fig.legend(handles=[Line2D([0], [0], marker='o', linestyle='', color=MUT, markersize=4, label=G['lg'][0]), Line2D([0], [0], marker='o', linestyle='', color=MUT, markerfacecolor='white', markersize=4, label=G['lg'][1]),
                        Line2D([0], [0], marker='X', linestyle='', color=ABU, markersize=4.6, label=G['lg'][2]), Patch(facecolor='#e6ebf2', edgecolor='#cbd5e1', label=G['lg'][3]), Line2D([0], [0], color='#dc2626', linestyle=':', linewidth=1.2, label=G['lg'][4])],
               loc='lower center', ncol=3, fontsize=6.4, frameon=False, bbox_to_anchor=(0.55, 0.0))
    fig.subplots_adjust(left=0.215, right=0.985, top=0.955, bottom=0.14)
    fig.savefig(out); plt.close(fig)


if PEND:
    TP = os.path.join('..', 'draft_publikasi_1', 'tabel_pend')
    for lg, sfx in (('en', ''), ('id', '_id')):
        gambar_gabung({'STM32F103'}, {'STM32F103', 'RP2040'}, lg, os.path.join(TP, f'fig_pend_sim_gabung{sfx}.pdf'))
    raise SystemExit
if not LAPORAN: gambar('1ch', {'STM32F103'}, 'TinyPhaseNet, satu kanal', 'simulasi_biaya.pdf')   # single-channel (192 KB) does not fit the STM32F103 (SRAM 20 KB)
if not LAPORAN: gambar('3ch', {'STM32F103', 'RP2040'}, 'TinyPhaseNet, tiga kanal', 'simulasi_biaya_3kanal.pdf')   # three-channel (384 KB) does not fit the STM32F103 (20 KB) and the RP2040 (264 KB)

# ---- validasi: ESP32-S3
SEEDS = ['42', '43', '44']; PD = json.load(open(R + 'hw_padrao_tiga_seed.json')); PQ = json.load(open(R + 'hw_padrao_kuant_tiga_seed.json')); MJ = json.load(open(R + 'mac_flops.json'))
MACS = {f: MJ[f + '_standar']['macs_tflite'] for f in ('1ch', '3ch')}
nb = {fam: next(x['latensi_ms'] for x in S['simulasi_asumsi'] if x['mcu'] == 'ESP32-S3' and x['model'] == fam) for fam in ('1ch', '3ch')}
nbs = {fam: next(x['latensi_ms'] for x in S['simulasi_asumsi_standar'] if x['mcu'] == 'ESP32-S3' and x['model'] == fam) for fam in ('1ch', '3ch')}
enb = {fam: next(x['energi_mj'] for x in S['simulasi_asumsi'] if x['mcu'] == 'ESP32-S3' and x['model'] == fam) for fam in ('1ch', '3ch')}
enbs = {fam: next(x['energi_mj'] for x in S['simulasi_asumsi_standar'] if x['mcu'] == 'ESP32-S3' and x['model'] == fam) for fam in ('1ch', '3ch')}
V = []; yv = []; y_ = 0
for conv, nmc in (('t', 'TinyPhaseNet'), ('s', 'PhaseNet')):
    for fam, fl in (('1ch', 'satu kanal'), ('3ch', 'tiga kanal')):
        for f, nm in (('fp32', 'Float32'), ('16x8', '8/16'), ('int8', '8/8')):
            if conv == 't': hh = H[f'{fam}_{f}']['rerata']; mac = MAC[fam]; an = nb[fam] if f == 'fp32' else None; ean = enb[fam] if f == 'fp32' else None
            else: hh = (PD[fam] if f == 'fp32' else PQ[f'{fam}_{f}'])['rerata']; mac = MACS[fam]; an = nbs[fam] if f == 'fp32' else None; ean = enbs[fam] if f == 'fp32' else None
            stat = mac * XJ[f]['instruksi_per_mac'] / 240e3
            V.append(dict(lab=f'{nmc} {fl} {nm}' + (' (SRAM)' if fam == '1ch' else ' (PSRAM)'), psram=(fam == '3ch'), stat=stat, meas=hh['latency_ms'], nb=an, estat=264.0 * stat / 1000, emeas=hh['energy_mj'], enb=ean)); yv.append(y_); y_ += 1
        y_ += 0.6
fig, axes = plt.subplots(1, 2, figsize=(10.0, 6.3), dpi=300, sharey=True, gridspec_kw=dict(wspace=0.06))
PAN = (('stat', 'meas', 'nb', 'Latensi per jendela (ms, log)', (20, 20000), [30, 100, 300, 1000, 3000, 10000], ['30', '100', '300', '1.000', '3.000', '10.000']),
       ('estat', 'emeas', 'enb', 'Energi per jendela (mJ, log)', (4, 16000), [10, 100, 1000], ['10', '100', '1.000']))
for ax, (ks, km, kn, ttl, lim, tk, tl) in zip(axes, PAN):
    for r, y_ in zip(V, yv):
        if r['psram']: ax.axhspan(y_ - 0.5, y_ + 0.5, color='#f1f5f9', zorder=0)
    for r, y_ in zip(V, yv):
        ax.hlines(y_, r[ks], r[km], color='#cbd5e1', linewidth=1.0, zorder=1)
        ax.scatter(r[ks], y_, s=46, marker='^', facecolor='#1d4ed8', edgecolor='#1d4ed8', zorder=3); ax.scatter(r[km], y_, s=46, marker='o', facecolor=INK, edgecolor=INK, zorder=3)
        if r[kn]: ax.scatter(r[kn], y_, s=46, marker='s', facecolor='white', edgecolor=MUT, linewidth=1.4, zorder=3); ax.annotate(fmt(r[kn]), (r[kn], y_), textcoords='offset points', xytext=(0, 12), ha='center', va='center', fontsize=8, color=MUT, bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none'))
        ax.annotate(fmt(r[ks]), (r[ks], y_), textcoords='offset points', xytext=(0, -15), ha='center', va='center', fontsize=8, color='#1d4ed8', bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none'))
        ax.annotate(fmt(r[km]), (r[km], y_), textcoords='offset points', xytext=(6, 0), va='center', fontsize=8, color=INK, fontweight='bold')
    ax.set_xscale('log'); ax.minorticks_off(); ax.set_xlim(*lim); ax.set_xticks(tk); ax.set_xticklabels(tl); ax.tick_params(axis='x', labelsize=8.6); ax.set_xlabel(ttl, fontsize=9.2)
    ax.grid(axis='x', linestyle='--', alpha=0.3, zorder=0)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
axes[0].set_yticks(yv); axes[0].set_yticklabels([r['lab'] for r in V], fontsize=8.6); axes[0].set_ylim(yv[-1] + 0.8, -0.8)
axes[0].legend(handles=[Line2D([0], [0], marker='s', color=MUT, markerfacecolor='white', linestyle='', markersize=6.5, label='Model analitis'), Line2D([0], [0], marker='^', color='#1d4ed8', linestyle='', markersize=6, label='Hitungan statis'), Line2D([0], [0], marker='o', color=INK, linestyle='', markersize=5.5, label='Pengukuran di ESP32-S3'), plt.Rectangle((0, 0), 1, 1, fc='#f1f5f9', ec='#cbd5e1', label='arena di PSRAM')],
               loc='upper center', bbox_to_anchor=(1.0, -0.1), ncol=4, fontsize=8.4, frameon=False)
fig.subplots_adjust(left=0.27, right=0.98, top=0.98, bottom=0.15)
fig.savefig(os.path.join('..', '..', 'laporan_disertasi_vkb', 'media', 'fig_validasi_simulasi.pdf') if LAPORAN else os.path.join(D, 'validasi_simulasi.pdf')); plt.close(fig)
print('done;', [(r['lab'], round(r['stat'], 1), round(r['meas'], 1)) for r in V])
