"""
Step 235 (companion compression manuscript): table that sets the simulation against the ESP32-S3 measurements (12 configurations) and number macros, English and Indonesian.
Recomputes as in 233_ (static count = MACs x instructions per MAC / 240 MHz; simulated energy = 264 mW x latency; analytical model only Float32), with the format names of the companion manuscript (8/16, 8/8).
Output: ../draft_publikasi_1/tabel_pend/tab_sim_ukur{,_id}.tex and numbers_sand{,_id}.tex. Usage (from this folder): python 235_sandingan_draf_pendamping.py
"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R = 'results/final/'; OUT = '../draft_publikasi_1/tabel_pend/'
S = json.load(open(R + 'simulasi_biaya_mcu.json')); X = json.load(open(R + 'xtensa_instruksi.json'))['hasil']; M = json.load(open(R + 'mac_flops.json'))
H = json.load(open(R + 'hw_tiga_seed.json')); PD = json.load(open(R + 'hw_padrao_tiga_seed.json')); PQ = json.load(open(R + 'hw_padrao_kuant_tiga_seed.json'))
MACT = {f: sum(S['beban'][f][k] for k in ('pw', 'dw', 'tc')) for f in ('1ch', '3ch')}; MACS = {f: M[f + '_standar']['macs_tflite'] for f in ('1ch', '3ch')}
AN_T = {x['model']: x['latensi_ms'] for x in S['simulasi_asumsi'] if x['mcu'] == 'ESP32-S3'}; AN_S = {x['model']: x['latensi_ms'] for x in S['simulasi_asumsi_standar'] if x['mcu'] == 'ESP32-S3'}
EN_T = {x['model']: x['energi_mj'] for x in S['simulasi_asumsi'] if x['mcu'] == 'ESP32-S3'}; EN_S = {x['model']: x['energi_mj'] for x in S['simulasi_asumsi_standar'] if x['mcu'] == 'ESP32-S3'}
P_ASUMSI = 264.0; NM = {'fp32': 'Float32', '16x8': '8/16', 'int8': '8/8'}
LANG = {'en': dict(dec='.', thou=',', ch={'1ch': 'single-channel', '3ch': 'three-channel'}), 'id': dict(dec=',', thou='.', ch={'1ch': 'kanal tunggal', '3ch': 'tiga kanal'})}
num = lambda v, nd, L: f'{v:,.{nd}f}'.replace(',', '\u0001').replace('.', L['dec']).replace('\u0001', L['thou'])
rec = []   # (key name, fam, fmt, conv, meas, stat, an, emeas, estat, ean)
for conv, nmc in (('t', 'TinyPhaseNet'), ('s', 'PhaseNet')):
    for fam in ('1ch', '3ch'):
        for f in ('fp32', '16x8', 'int8'):
            if conv == 't': hh = H[f'{fam}_{f}']['rerata']; mac = MACT[fam]; an = AN_T[fam] if f == 'fp32' else None; ean = EN_T[fam] if f == 'fp32' else None
            else: hh = (PD[fam] if f == 'fp32' else PQ[f'{fam}_{f}'])['rerata']; mac = MACS[fam]; an = AN_S[fam] if f == 'fp32' else None; ean = EN_S[fam] if f == 'fp32' else None
            stat = mac * X[f]['instruksi_per_mac'] / 240e3
            rec.append(dict(nmc=nmc, fam=fam, f=f, meas=hh['latency_ms'], stat=stat, an=an, emeas=hh['energy_mj'], estat=P_ASUMSI * stat / 1000, ean=ean, p=1000 * hh['energy_mj'] / hh['latency_ms']))
for lg, L in LANG.items():
    sfx = '' if lg == 'en' else '_id'; n = lambda v, nd=1: num(v, nd, L); groups = []
    for k in range(0, 12, 3):
        g = []
        for r in rec[k:k + 3]:
            pc = lambda a, b: n(100 * a / b, 0)
            g.append(f"{r['nmc']} {L['ch'][r['fam']]} {NM[r['f']]} & {'SRAM' if r['fam'] == '1ch' else 'PSRAM'} & {n(r['meas'])} & {pc(r['stat'], r['meas'])} & " + (pc(r['an'], r['meas']) if r['an'] else '--')
                     + f" & {n(r['emeas'])} & {pc(r['estat'], r['emeas'])} & " + (pc(r['ean'], r['emeas']) if r['ean'] else '--') + ' \\\\')
        groups.append('\n'.join(g))
    open(OUT + f'tab_sim_ukur{sfx}.tex', 'w').write('\n\\midrule\n'.join(groups) + '\n\\bottomrule\n')
    pc = lambda a, b: 100 * a / b; fp = [r for r in rec if r['an']]
    Mc = {'dvSandStatLatMin': n(min(pc(r['stat'], r['meas']) for r in rec), 0), 'dvSandStatLatMax': n(max(pc(r['stat'], r['meas']) for r in rec), 0),
          'dvSandAnLatMin': n(min(pc(r['an'], r['meas']) for r in fp), 0), 'dvSandAnLatMax': n(max(pc(r['an'], r['meas']) for r in fp), 0),
          'dvSandStatEnMin': n(min(pc(r['estat'], r['emeas']) for r in rec), 0), 'dvSandStatEnMax': n(max(pc(r['estat'], r['emeas']) for r in rec), 0),
          'dvSandAnEnMin': n(min(pc(r['ean'], r['emeas']) for r in fp), 0), 'dvSandAnEnMax': n(max(pc(r['ean'], r['emeas']) for r in fp), 0),
          'dvSandPwMin': n(min(r['p'] for r in rec), 0), 'dvSandPwMax': n(max(r['p'] for r in rec), 0), 'dvSandPwAssumed': n(P_ASUMSI, 0)}
    open(OUT + f'numbers_sand{sfx}.tex', 'w').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in Mc.items()))
    # ---- figure of the same values (replaces the table in the manuscript)
    INK, MUT, BLU = '#0f172a', '#475569', '#1d4ed8'
    T = dict(en=dict(ch={'1ch': 'single-channel', '3ch': 'three-channel'}, ar=('SRAM', 'PSRAM'), x=('Latency per window (ms, log)', 'Energy per window (mJ, log)'), lg=('Analytical model', 'Static count', 'Measurement on the ESP32-S3', 'arena in PSRAM')),
             id=dict(ch={'1ch': 'kanal tunggal', '3ch': 'tiga kanal'}, ar=('SRAM', 'PSRAM'), x=('Latensi per jendela (ms, log)', 'Energi per jendela (mJ, log)'), lg=('Model analitis', 'Hitungan statis', 'Pengukuran di ESP32-S3', 'arena di PSRAM')))[lg]
    lab = [NM[r['f']] for r in rec]   # format only; the model (TinyPhaseNet/PhaseNet, input) is a rotated group label at the left, as in Figs 6 and 7   # arena (SRAM or PSRAM) is shown by the shading
    yv = [k + 0.45 * (k // 3) for k in range(12)]
    tk = lambda vs: [num(v, 0, L) for v in vs]
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 4.3), dpi=300, sharey=True, gridspec_kw=dict(wspace=0.06))   # native size = printed size
    PAN = (('stat', 'meas', 'an', T['x'][0], (6, 60000), [10, 100, 1000, 10000]), ('estat', 'emeas', 'ean', T['x'][1], (2, 16000), [10, 100, 1000]))
    for ax, (ks, km, kn, ttl, lim, ticks) in zip(axes, PAN):
        for r, y_ in zip(rec, yv):
            if r['fam'] == '3ch': ax.axhspan(y_ - 0.5, y_ + 0.5, color='#e6ebf2', zorder=0)
        for r, y_ in zip(rec, yv):
            ax.hlines(y_, r[ks], r[km], color='#cbd5e1', linewidth=1.0, zorder=1)
            ax.scatter(r[ks], y_, s=21, marker='^', facecolor=BLU, edgecolor=BLU, zorder=3); ax.scatter(r[km], y_, s=21, marker='o', facecolor=INK, edgecolor=INK, zorder=3)
            lbl = lambda v: num(v, 0 if v >= 100 else 1, L)
            if r[kn]:
                ax.scatter(r[kn], y_, s=21, marker='s', facecolor='white', edgecolor=MUT, linewidth=1.4, zorder=3)
                ax.annotate(lbl(r[kn]), (r[kn], y_), textcoords='offset points', xytext=(0, 7.5), ha='center', va='center', fontsize=6.4, color=MUT, bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none'))
            ax.annotate(lbl(r[ks]), (r[ks], y_), textcoords='offset points', xytext=(-6, 0), ha='right', va='center', fontsize=6.4, color=BLU, bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none'))
            ax.annotate(lbl(r[km]), (r[km], y_), textcoords='offset points', xytext=(6, 0), va='center', fontsize=6.4, color=INK, fontweight='bold')
        ax.set_xscale('log'); ax.minorticks_off(); ax.set_xlim(*lim); ax.set_xticks(ticks); ax.set_xticklabels(tk(ticks)); ax.tick_params(axis='x', labelsize=6.4); ax.set_title(ttl, fontsize=7.2, fontweight='bold', pad=5)
        ax.grid(axis='x', linestyle='--', alpha=0.3, zorder=0)
        for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    axes[0].set_yticks(yv); axes[0].set_yticklabels(lab, fontsize=6.4)
    for g_ in range(4):
        r0 = rec[3 * g_]; axes[0].text(-0.30, yv[3 * g_ + 1], f"{r0['nmc']}\n{T['ch'][r0['fam']]}", transform=axes[0].get_yaxis_transform(), rotation=90, ha='center', va='center', fontsize=6.9, fontweight='bold', color=INK); axes[0].set_ylim(yv[-1] + 0.8, -0.8)
    axes[0].legend(handles=[Line2D([0], [0], marker='s', color=MUT, markerfacecolor='white', linestyle='', markersize=4.2, label=T['lg'][0]), Line2D([0], [0], marker='^', color=BLU, linestyle='', markersize=4.2, label=T['lg'][1]),
                            Line2D([0], [0], marker='o', color=INK, linestyle='', markersize=3.8, label=T['lg'][2]), plt.Rectangle((0, 0), 1, 1, fc='#e6ebf2', ec='#cbd5e1', label=T['lg'][3])], loc='upper center', bbox_to_anchor=(1.0, -0.1), ncol=2, fontsize=6.4, frameon=False)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.935, bottom=0.17)
    fig.savefig(OUT + f'fig_pend_sim_ukur{sfx}.pdf'); plt.close(fig)
print({k: v for k, v in Mc.items()})
