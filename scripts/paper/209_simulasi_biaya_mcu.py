"""
Step 209 (simulation of the inference cost of TinyPhaseNet on microcontrollers; NOT a device measurement): adopts the approach of the notebook SVM_uC.ipynb (cycles = operation load x cycles per operation; latency = cycles / clock; energy = power x latency).
The output is separated by the source of the numbers so that it is not mistaken for a measurement:
  'asumsi' (assumed)      : notebook constants (clock, voltage, active current, float-operation cycles, RAM capacity) used as they are for ATmega328P, STM32F103, ESP32, RP2040; only Float32 is simulated because the notebook gives no integer cycles.
  'terkalibrasi' (calibrated): ESP32-S3, the rate in ns per MAC per operator class and format (replacement kernel) is computed from the measured profile of one family; it is used to predict the other family (calibration 1ch -> prediction 3ch and vice versa).
Workload per operator class from the layer shapes (results/final/profil_operator_16x8.json): pointwise = Lout x Cin x Cout; depthwise = Lout x Cin x k; transposed = MACs of the layer; other = number of output elements.
Backward tests: (a) notebook-style Float32 simulation for 'ESP32' compared with the measured latency and energy of the ESP32-S3; (b) cross-calibration of the ESP32-S3.
ESP32-S3 power for energy: measured board power (208_model_energi.py), not an assumed current.
Output: results/final/simulasi_biaya_mcu.json; table printed. Usage (from this folder): python 209_simulasi_biaya_mcu.py
"""
import json, statistics as st

R = 'results/final/'
L = json.load(open(R + 'profil_operator_16x8.json')); P = json.load(open(R + 'profil_operator_esp32.json')); E = json.load(open(R + 'model_energi.json')); H = json.load(open(R + 'hw_tiga_seed.json'))
SEEDS = ['42', '43', '44']; FMTS = ['fp32', '16x8', 'int8']

# ---------- beban kerja per kelas operator
def workload(layers):
    pw = dw = tc = el = 0
    for l in layers:
        (lin, cin), (lout, cout), k = l['masuk'], l['keluar'], l['kernel']
        if l['tipe'] == 'SeparableConv1D': dw += lout * cin * k; pw += lout * cin * cout
        elif l['tipe'] == 'Conv1DTranspose': tc += l['mac']
        else: pw += l['mac']            # Conv1D 1x1 (prob_output)
        el += lout * cout
    return dict(pw=pw, dw=dw, tc=tc, other=el)
W = {fam: workload(L[fam]) for fam in ('1ch', '3ch')}
for fam, w in W.items(): print(f"{fam}: MAC pointwise {w['pw']:,}  depthwise {w['dw']:,}  transposed {w['tc']:,}  total {w['pw'] + w['dw'] + w['tc']:,}  output elements {w['other']:,}")
SOFTMAX_EXP = 3072 * 3

# ---------- (a) simulasi gaya notebook, Float32, konstanta notebook (asumsi)
MCU = {'ATmega328P': (16, 5, 15, 100, 2500, 2048), 'STM32F103': (72, 3.3, 36, 25, 650, 20480), 'ESP32': (240, 3.3, 80, 4, 180, 520 * 1024), 'ESP32-S3': (240, 3.3, 80, 4, 180, 512 * 1024), 'RP2040': (133, 3.3, 25, 20, 600, 264 * 1024)}   # MHz, V, active mA (STM32F103: 36 mA = typical official value, DS5319 Table 17, 72 MHz, peripherals active, not the 25 mA of the notebook), float-operation cycles, exp cycles, SRAM (bytes). ESP32-S3: the ESP32 constants of the notebook are used (both are Xtensa with a single-precision FPU; ASSUMPTION, not verified); internal SRAM 512 KB, external PSRAM 8 MB not counted
ACT_KB = {'1ch': 192.0, '3ch': 384.0}   # minimum Float32 activation memory (Table 1)
SIM = []
for fam in ('1ch', '3ch'):
    mac = W[fam]['pw'] + W[fam]['dw'] + W[fam]['tc']; ops = 2 * mac + 2 * W[fam]['other']
    for nm, (mhz, v, ma, cf, ce, ram) in MCU.items():
        cyc = 100 + ops * cf + SOFTMAX_EXP * ce + ops // 2; us = cyc / mhz; ms = us / 1000; mw = v * ma; mj = mw * ms / 1000
        SIM.append(dict(mcu=nm, model=fam, format='fp32', sumber='asumsi', latensi_ms=ms, energi_mj=mj, daya_mw=mw, muat_ram=ACT_KB[fam] * 1024 <= ram, ram_kb=ram / 1024))
# standard-convolution model (counterpart of the DSC): number of MACs from mac_flops.json (202_); the number of output elements equals that of the DSC because the tensor shapes are the same
MACS = json.load(open(R + 'mac_flops.json'))
SIM_STD = []
for fam in ('1ch', '3ch'):
    mac = MACS[f'{fam}_standar']['macs_tflite']; ops = 2 * mac + 2 * W[fam]['other']
    for nm, (mhz, v, ma, cf, ce, ram) in MCU.items():
        cyc = 100 + ops * cf + SOFTMAX_EXP * ce + ops // 2; us = cyc / mhz; ms = us / 1000; mw = v * ma; mj = mw * ms / 1000
        SIM_STD.append(dict(mcu=nm, model=fam, konv='standar', format='fp32', sumber='asumsi', latensi_ms=ms, energi_mj=mj, daya_mw=mw, muat_ram=ACT_KB[fam] * 1024 <= ram, ram_kb=ram / 1024, mac=mac))
print('\nSimulation (notebook assumptions), Float32, one 30.72 s window:')
print(f"{'MCU':12s} {'model':5s} {'latency (ms)':>14s} {'energy (mJ)':>12s} {'power (mW)':>10s} {'RAM (KB)':>9s} fits?")
for r in SIM: print(f"{r['mcu']:12s} {r['model']:5s} {r['latensi_ms']:14.1f} {r['energi_mj']:12.1f} {r['daya_mw']:10.1f} {r['ram_kb']:9.0f} {'yes' if r['muat_ram'] else 'NO'}")

# ---------- backward test (a): assumed simulation for 'ESP32' compared with the measured ESP32-S3 Float32
meas = {fam: (st.mean(H[f'{fam}_fp32'][s]['latency_ms'] for s in SEEDS), st.mean(H[f'{fam}_fp32'][s]['energy_mj'] for s in SEEDS)) for fam in ('1ch', '3ch')}
print('\nBackward test (a): assumed simulation of the ESP32-S3 vs measured ESP32-S3 (Float32, replacement kernel):')
BA = {}
for fam in ('1ch', '3ch'):
    r = next(x for x in SIM if x['mcu'] == 'ESP32-S3' and x['model'] == fam); lm, em = meas[fam]
    BA[fam] = dict(sim_ms=r['latensi_ms'], ukur_ms=lm, galat_lat_pct=100 * (r['latensi_ms'] - lm) / lm, sim_mj=r['energi_mj'], ukur_mj=em, galat_en_pct=100 * (r['energi_mj'] - em) / em)
    print(f"  {fam}: latency sim {r['latensi_ms']:7.1f} ms vs measured {lm:7.1f} ms ({BA[fam]['galat_lat_pct']:+.0f}%);  energy sim {r['energi_mj']:6.1f} mJ vs measured {em:7.1f} mJ ({BA[fam]['galat_en_pct']:+.0f}%)")

# ---------- (b) ESP32-S3 calibration: rate in ns/MAC per class and format from the profile (replacement kernel)
CLS = {'pw': 'CONV_2D', 'dw': 'DEPTHWISE_CONV_2D', 'tc': 'TRANSPOSE_CONV'}
def class_ms(v):
    ms = P[v]['ms_per_op']; d = {c: ms.get(op, 0.0) for c, op in CLS.items()}; d['other'] = P[v]['total_ms'] - sum(d.values()); return d
RATE = {}   # ns per MAC (or per element for 'other')
for fam in ('1ch', '3ch'):
    for f in FMTS:
        ms = class_ms(f'{fam}_{f}'); RATE[(fam, f)] = {c: 1e6 * ms[c] / W[fam][c] if W[fam][c] else 0.0 for c in ('pw', 'dw', 'tc', 'other')}
print('\nCalibrated rate of the ESP32-S3 (replacement kernel), ns per MAC (other: ns per output element):')
print(f"{'model':5s} {'format':6s} {'pointwise':>10s} {'depthwise':>10s} {'transposed':>9s} {'other':>8s}")
for (fam, f), r in RATE.items(): print(f"{fam:5s} {f:6s} {r['pw']:10.1f} {r['dw']:10.1f} {r['tc']:9.1f} {r['other']:8.1f}")
CAL = []
print('\nBackward test (b): calibration on one family, prediction of the other (total operator time):')
for src, dst in (('1ch', '3ch'), ('3ch', '1ch')):
    for f in FMTS:
        pred = sum(RATE[(src, f)][c] * W[dst][c] for c in ('pw', 'dw', 'tc', 'other')) / 1e6; ukur = P[f'{dst}_{f}']['total_ms']
        CAL.append(dict(kalibrasi=src, prediksi=dst, format=f, sim_ms=pred, ukur_ms=ukur, galat_pct=100 * (pred - ukur) / ukur)); print(f"  {src}->{dst} {f:5s} sim {pred:8.1f} ms  measured {ukur:8.1f} ms  error {100 * (pred - ukur) / ukur:+6.1f}%")
for f in FMTS:
    e = [abs(x['galat_pct']) for x in CAL if x['format'] == f]; print(f"  MAPE {f}: {st.mean(e):.1f}%")
pw_e = E['daya_rerata_mw']
SIM_KAL = []
for x in CAL:
    SIM_KAL.append(dict(mcu='ESP32-S3', sumber='terkalibrasi (laju keluarga lain)', model=x['prediksi'], format=x['format'], latensi_ms=x['sim_ms'], energi_mj=pw_e * x['sim_ms'] / 1000, daya_mw=pw_e, ukur_ms=x['ukur_ms'], ukur_mj=pw_e * x['ukur_ms'] / 1000))
print('\nCalibrated ESP32-S3 simulation (energy = measured board power x simulated latency); reference = measured operator time:')
print(f"{'model':5s} {'format':6s} {'latency sim (ms)':>17s} {'energy sim (mJ)':>16s} {'latency measured (ms)':>18s}")
for r in sorted(SIM_KAL, key=lambda r: (r['model'], FMTS.index(r['format']))): print(f"{r['model']:5s} {r['format']:6s} {r['latensi_ms']:17.1f} {r['energi_mj']:16.1f} {r['ukur_ms']:18.1f}")
out = dict(beban=W, simulasi_asumsi=SIM, simulasi_asumsi_standar=SIM_STD, simulasi_esp32s3_terkalibrasi=SIM_KAL, uji_mundur_asumsi=BA, laju_ns=[dict(model=k[0], format=k[1], **v) for k, v in RATE.items()], uji_mundur_kalibrasi=CAL, daya_papan_esp32s3_mw=pw_e)
json.dump(out, open(R + 'simulasi_biaya_mcu.json', 'w'), indent=1)
print(f"\nCalibrated ESP32-S3 energy = measured board power {pw_e:.1f} mW x latency (MAPE 1.2% on 14 points; see 208_model_energi.py).")
