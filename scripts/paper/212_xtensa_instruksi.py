"""
Step 212 (cost simulation, continuation of 209_/211_): instructions per MAC for the ESP32-S3 (Xtensa LX7) from a STATIC COUNT of the instructions per loop iteration of the compiled code, because Renode has no model of the ESP32-S3.
The kernel is the same as bench.c (dot product of 256 elements, 211_renode_stm32/kernel_xtensa.c), -O2, Espressif toolchain xtensa-esp32s3-elf-gcc (environment variable XTENSA_GCC; default: xtensa-esp32s3-elf-gcc on the PATH).
The loop uses the 'loop' instruction (zero-overhead), so instructions per iteration = instructions per MAC. This is a lower bound on cycles: it does not model the FPU latency, the cache or the layer overhead. Plain C kernel, not ESP-NN (which uses SIMD).
Output: results/final/xtensa_instruksi.json. Usage (from this folder): XTENSA_GCC=/path/xtensa-esp32s3-elf-gcc python 212_xtensa_instruksi.py
"""
import json, os, re, subprocess
gcc = os.environ.get('XTENSA_GCC', 'xtensa-esp32s3-elf-gcc')
asm = subprocess.run([gcc, '-O2', '-S', '-ffreestanding', '-o', '-', '211_renode_stm32/kernel_xtensa.c'], capture_output=True, text=True, check=True).stdout
out = {}
for fn, fmt in (('dot_fp32', 'fp32'), ('dot_16x8', '16x8'), ('dot_int8', 'int8')):
    body = asm.split(fn + ':')[1].split('retw.n')[0]; m = re.search(r'\tloop\t[^\n]*\n(.*?)\n\s*\.L\d+_LEND:', body, re.S)
    ins = [l.split()[0] for l in m.group(1).split('\n') if l.strip() and not l.strip().startswith('.')]
    out[fmt] = dict(instruksi_per_mac=len(ins), badan=ins); print(fmt, len(ins), ins)
json.dump(dict(platform='ESP32-S3 (Xtensa LX7), hitungan statis hasil kompilasi', catatan='batas bawah siklus; bukan simulator', hasil=out), open('results/final/xtensa_instruksi.json', 'w'), indent=1)
