"""
Step 208 (cost model, continuation of 180_-185_): ENERGY model per window on the ESP32-S3 from the latency, calibrated on our own measurements.
Background: the latency model per operator class already exists (180_-185_). What was missing is an energy model. The INA219 reads the power of the whole board, so energy per window ~ board power x latency.
Question tested: how constant is the board power during inference (across models, formats and kernels), and how well does E = P x t, with P taken from OTHER configurations, predict the measured energy?
Data (all measured; no assumed numbers):
  hw_tiga_seed.json        : 6 depthwise models (1ch, 3ch; Float32, 16x8, INT8), replacement kernel, three seeds (latency, energy).
  hw_padrao_tiga_seed.json : 2 standard Float32 models, three seeds (latency, energy, active and idle board power).
  kernel_transpos_esp32.json: six depthwise models with the reference kernel ('lama') and the replacement kernel ('baru'), seed 42 (latency, energy).
Model: E1 = P_mean(other configurations) x t (one power for all); E2 = P_mean(other configurations in the same format) x t.
Leave-one-configuration-out (LOCO) validation on 14 points (8 configurations with the replacement kernel and standard + 6 with the reference kernel). Error = (prediction - measured) / measured.
Output: results/final/model_energi.json; table printed. Usage (from this folder): python 208_model_energi.py
"""
import json, statistics as st

R = 'results/final/'
H = json.load(open(R + 'hw_tiga_seed.json')); S = json.load(open(R + 'hw_padrao_tiga_seed.json')); K = json.load(open(R + 'kernel_transpos_esp32.json'))
SEEDS = ['42', '43', '44']
NAMA = {'1ch_fp32': 'Satu kanal Float32', '1ch_16x8': 'Satu kanal 16x8', '1ch_int8': 'Satu kanal INT8', '3ch_fp32': 'Tiga kanal Float32', '3ch_16x8': 'Tiga kanal 16x8', '3ch_int8': 'Tiga kanal INT8'}
FMT = lambda k: k.split('_')[1]
pts = []   # (nama, format, kernel, latensi ms, energi mJ)
for k in NAMA:
    pts.append((NAMA[k], FMT(k), 'pengganti', st.mean(H[k][s]['latency_ms'] for s in SEEDS), st.mean(H[k][s]['energy_mj'] for s in SEEDS)))
for fam, nm in (('1ch', 'Satu kanal standar Float32'), ('3ch', 'Tiga kanal standar Float32')):
    pts.append((nm, 'fp32', 'pengganti', st.mean(S[fam][s]['latency_ms'] for s in SEEDS), st.mean(S[fam][s]['energy_mj'] for s in SEEDS)))
for k in NAMA:
    pts.append((NAMA[k], FMT(k), 'referensi', K[k]['lama']['latency_ms'], K[k]['lama']['energy_mj']))
rows = [dict(nama=n, fmt=f, kernel=kn, t=t, e=e, p=1000 * e / t) for n, f, kn, t, e in pts]   # mJ / ms = W; x1000 = mW
print('Effective board power during inference (energy / latency):')
for r in rows: print(f"  {r['nama']:30s} {r['kernel']:10s} {r['fmt']:5s} t={r['t']:8.1f} ms  E={r['e']:8.1f} mJ  P={r['p']:6.1f} mW")
ps = [r['p'] for r in rows]; print(f"\nEffective power: mean {st.mean(ps):.1f} mW, standard deviation {st.stdev(ps):.1f} mW (CV {100 * st.stdev(ps) / st.mean(ps):.1f}%), range {min(ps):.1f}-{max(ps):.1f} mW")
idle = st.mean(S[f][s]['idle_mw'] for f in ('1ch', '3ch') for s in SEEDS); act = st.mean(S[f][s]['active_mw'] for f in ('1ch', '3ch') for s in SEEDS)
print(f"Measured board power (standard model): idle {idle:.1f} mW, active {act:.1f} mW, additional due to inference {act - idle:.1f} mW ({100 * (act - idle) / act:.0f}% of the active power)")
res = []
for i, r in enumerate(rows):
    lain = [x for j, x in enumerate(rows) if j != i]
    p1 = st.mean(x['p'] for x in lain)
    lf = [x for x in lain if x['fmt'] == r['fmt']]; p2 = st.mean(x['p'] for x in lf)
    res.append(dict(nama=r['nama'], kernel=r['kernel'], fmt=r['fmt'], terukur=r['e'], E1=p1 * r['t'] / 1000, E2=p2 * r['t'] / 1000))
print('\nLeave-one-configuration-out error (%):  E1 (one power)   E2 (power per format)')
for x in res: print(f"  {x['nama']:30s} {x['kernel']:10s} {100 * (x['E1'] - x['terukur']) / x['terukur']:8.1f}  {100 * (x['E2'] - x['terukur']) / x['terukur']:8.1f}")
summ = {}
for m in ('E1', 'E2'):
    e = [100 * (x[m] - x['terukur']) / x['terukur'] for x in res]
    summ[m] = dict(MAPE=st.mean(abs(v) for v in e), maks=max(abs(v) for v in e), median=st.median(abs(v) for v in e)); print(f"{m}: MAPE {summ[m]['MAPE']:.2f}%  median {summ[m]['median']:.2f}%  max {summ[m]['maks']:.2f}%")
json.dump(dict(titik=rows, daya_rerata_mw=st.mean(ps), daya_sd_mw=st.stdev(ps), idle_mw=idle, aktif_mw=act, loco=res, ringkasan=summ), open(R + 'model_energi.json', 'w'), indent=1)
