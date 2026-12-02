#!/usr/bin/env python3
"""Regenerates the tables, number macros, and figures of the device manuscript from the results and logs in this release folder.

The paper scripts expect the original folder layout (results/, firmware/tinyphasenet_profiling/results_hw/, and sibling output folders).
This script builds that layout in _work/ (results copied, models and logs only linked) and then runs the scripts in order.
Usage:  python3 reproduce.py [--python /path/to/python] [--compare /path/to/original/tabel_dev] [--compare-pend /path/to/original/tabel_pend] [--simulation-tools]
Output: _work/draft_publikasi_1/tabel_dev/ (.tex tables, number macros, figures), _work/draft_publikasi_1/tabel_pend/ (companion manuscript) and _work/reply_phase1/.
Needs:  the Python environment of requirements.txt (TensorFlow is only used by 167_diagram_arsitektur.py and 187_tabel_depthwise.py); pdfcrop (TeX Live) for 240_pusatkan_gambar_pendamping.py (skipped if absent).
        The simulation chain 208_, 209_ and 213_ only reads JSON files. 211_renode_stm32.py (Renode 1.17.0, arm-none-eabi-gcc, riscv32-esp-elf-gcc) and 212_xtensa_instruksi.py (xtensa-esp32s3-elf-gcc) need external tools and run only with --simulation-tools.
"""
import argparse, filecmp, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, '_work')
EXP = os.path.join(WORK, 'eksperimen_tinyphasenet_v2')
ORDER = ['164_pareto_kandidat.py', '169_tabel_kernel_transpos.py', '175_ringkas_hw_tiga_seed.py', '176_diagnosis_int8_satu_kanal.py',
         '177_hash_kernel_dan_sram.py', '190_ketidakpastian_statistik.py', '192_ringkas_hw_padrao_tiga_seed.py', '193_pareto_delapan.py', '194_tabel_picking.py', '178_tabel_draft_perangkat.py', '179_gambar_profil_kernel.py', '187_tabel_depthwise.py', '188_gambar_depthwise.py', '189_suplemen_per_seed.py',
         '202_mac_flops.py', '196_tabel_pendamping.py', '198_tabel_picking_formatos.py', '201_tabel_tangga.py',
         '231_ringkas_hw_padrao_kuantisasi.py', '232_pareto_dua_belas.py', '234_sinkron_draf_perangkat.py', '235_sandingan_draf_pendamping.py', '236_gambar_protokol_sederhana.py']   # twelve configurations (standard PhaseNet 16x8 and INT8 measured on 27 Nov 2026) and simulation-versus-measurement comparison for the companion manuscript   # last three scripts: companion manuscript (tables and figures in draft_publikasi_1/tabel_pend)
ARG_SCRIPTS = [('167_diagram_arsitektur.py', 'en'), ('167_diagram_arsitektur.py', 'id')]
# simulation of latency and energy (JSON in, JSON out), then the figures of the summary
SIM_JSON = ['208_model_energi.py', '209_simulasi_biaya_mcu.py', '213_gambar_simulasi.py']
# PEND=1: tables and figures of the companion manuscript (format names 8/16 and 8/8, files pd_* and fig_pend_* in tabel_pend)
PEND_JOBS = ['178_tabel_draft_perangkat.py', '179_gambar_profil_kernel.py', '234_sinkron_draf_perangkat.py', '213_gambar_simulasi.py']
AFTER_PEND = ['239_gambar_pendamping_terbaca.py', '240_pusatkan_gambar_pendamping.py']
TOOL_JOBS = ['211_renode_stm32.py', '212_xtensa_instruksi.py']


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--simulation-tools', action='store_true', help='also run 211_ (Renode) and 212_ (Xtensa gcc); needs the external tools')
    ap.add_argument('--compare', default=None, help='original tabel_dev folder to compare with the regenerated output')
    ap.add_argument('--compare-pend', default=None, help='original tabel_pend folder (companion manuscript) to compare with the regenerated output')
    a = ap.parse_args()

    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(EXP)
    # scripts (flat) and core modules
    for sub in ('core', 'pipeline', 'paper'):
        for f in os.listdir(os.path.join(HERE, 'scripts', sub)):
            if f.endswith('.py'):
                shutil.copy2(os.path.join(HERE, 'scripts', sub, f), os.path.join(EXP, f))
    # results: copied (the scripts rewrite some of the JSON); models and logs: read-only links
    shutil.copytree(os.path.join(HERE, 'results'), os.path.join(EXP, 'results'))
    shutil.copytree(os.path.join(HERE, 'scripts', 'paper', '211_renode_stm32'), os.path.join(EXP, '211_renode_stm32'))   # kernel sources and linker scripts of the simulation
    link(os.path.join(HERE, 'models'), os.path.join(EXP, 'models'))
    link(os.path.join(HERE, 'firmware'), os.path.join(EXP, 'firmware', 'tinyphasenet_profiling'))
    # sibling output folders
    for d in ('draft_publikasi_1/tabel_dev', 'draft_publikasi_1/tabel_pend', 'reply_phase1/tabel_spektrum', 'ringkasan_hasil_pendamping_perangkat/tabel', 'ringkasan_hasil_pendamping_perangkat/gambar'):
        os.makedirs(os.path.join(WORK, d), exist_ok=True)

    shutil.copy2(os.path.join(HERE, 'results', 'ringkasan', 'tab_perangkat.tex'), os.path.join(WORK, 'ringkasan_hasil_pendamping_perangkat', 'tabel', 'tab_perangkat.tex'))   # input of 231_ (six TinyPhaseNet rows)
    failed = []
    jobs = [(s, [], {}) for s in ORDER] + [(s, [m], {}) for s, m in ARG_SCRIPTS] + [(s, [], {}) for s in SIM_JSON] + [(s, [], {'PEND': '1'}) for s in PEND_JOBS]
    jobs += [(s, [], {}) for s in AFTER_PEND if not (s.startswith('240_') and shutil.which('pdfcrop') is None)]
    if a.simulation_tools:
        jobs += [(s, [], {}) for s in TOOL_JOBS]
    for s, extra, env in jobs:
        r = subprocess.run([a.python, s] + extra, cwd=EXP, capture_output=True, text=True, env=dict(os.environ, NOTASI88='1', **env))   # NOTASI88=1: format names 8/16 and 8/8 (as in the manuscripts)
        status = 'ok' if r.returncode == 0 else 'FAILED'
        print(f'{status:6s} {s} {" ".join(extra)}{"  (PEND=1)" if env.get("PEND") else ""}')
        if r.returncode != 0:
            failed.append(s)
            print('   ', (r.stderr or r.stdout).strip().splitlines()[-1][:200] if (r.stderr or r.stdout).strip() else '')

    if a.compare:
        out = os.path.join(WORK, 'draft_publikasi_1', 'tabel_dev')
        same, diff, absent = 0, [], []
        for f in sorted(os.listdir(a.compare)):
            if not f.endswith('.tex'):
                continue
            g = os.path.join(out, f)
            if not os.path.exists(g):
                absent.append(f)
            elif filecmp.cmp(os.path.join(a.compare, f), g, shallow=False):
                same += 1
            else:
                diff.append(f)
        print(f'\ncomparison with {a.compare}: same {same}, different {len(diff)}, not generated {len(absent)}')
        for f in diff:
            print('  different ', f)
        for f in absent:
            print('  absent ', f)
    if a.compare_pend:
        out = os.path.join(WORK, 'draft_publikasi_1', 'tabel_pend'); same, diff, absent = 0, [], []
        for f in sorted(os.listdir(a.compare_pend)):
            if not f.endswith('.tex'):
                continue
            g = os.path.join(out, f)
            if not os.path.exists(g):
                absent.append(f)
            elif filecmp.cmp(os.path.join(a.compare_pend, f), g, shallow=False):
                same += 1
            else:
                diff.append(f)
        print(f'\ncomparison with {a.compare_pend}: same {same}, different {len(diff)}, not generated {len(absent)}')
        for f in diff:
            print('  different ', f)
        for f in absent:
            print('  absent ', f)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
