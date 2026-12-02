"""
Step 211 (cost simulation, continuation of 209_): instructions per MAC on the STM32F103 (Cortex-M3), an approximation of the Teensy 4.1 (i.MX RT1062 with FPU, approximated by the Renode platform imxrt1064; the M7 is dual-issue, so the real number of cycles is smaller and this number is an upper bound on cycles) and an approximation of the RP2040 (Cortex-M0, Renode platform stm32g0; the Thumb v6-M ISA is the same as that of the M0+) from the Renode simulator, without FPU. The RP2040 actually uses float routines in its bootrom, which are faster than libgcc, so the Float32 number of this approximation is an upper bound for the RP2040.
Kernel: multiply-accumulate (dot product) of 256 elements for Float32 (soft-float libgcc), 16x8 (int16 x int8) and INT8, compiled with -O2 for the Cortex-M3 (211_renode_stm32/bench.c).
Method: the instruction count is read from Renode (cpu ExecutedInstructions) at REP=10 and REP=30; instructions per MAC = difference / (20 x 256), so the data initialization is not included.
Limit: Renode counts INSTRUCTIONS, not cycles. On the Cortex-M3 one instruction often takes more than one cycle (MLA, LDR, branches), so this number is a lower bound on cycles, and it only represents the dot-product core (without layer overhead).
Prerequisites: renode, arm-none-eabi-gcc (brew install arm-none-eabi-gcc). Output: results/final/renode_stm32.json. Usage (from this folder): python 211_renode_stm32.py
"""
import json, os, re, subprocess, tempfile
D = '211_renode_stm32'; L = 256; REPS = (10, 30); KERN = {0: 'fp32', 1: '16x8', 2: 'int8'}
SOFT = ['-mfloat-abi=soft']; HARD = ['-mfpu=fpv5-d16', '-mfloat-abi=hard']
TARGET = {'STM32F103': ('cortex-m3', 'link.ld', 'stm32f103.repl', SOFT), 'RP2040 (pendekatan Cortex-M0)': ('cortex-m0', 'link_m0.ld', 'stm32g0.repl', SOFT), 'Teensy 4.1 (pendekatan i.MX RT1064)': ('cortex-m7', 'link_m7.ld', 'imxrt1064.repl', HARD), 'RP2350 (pendekatan Cortex-M33)': ('cortex-m33', 'link_m33.ld', 'stm32l552.repl', ['-mfpu=fpv5-sp-d16', '-mfloat-abi=hard']), 'RP2350 Hazard3 (pendekatan RV32IMAC)': ('rv32imac', 'link_rv.ld', 'sifive-fe310.repl', ['-march=rv32imac_zicsr_zifencei_zaamo_zalrsc', '-mabi=ilp32'])}
RVGCC = os.path.expanduser('~/.platformio/packages/toolchain-riscv32-esp/bin/riscv32-esp-elf-gcc')   # GCC 15.2.0 (esp-15.2.0_20251204); multilib rv32imac soft-float
RESC = {'cortex-m33': 'run_m33.resc'}   # M33: flash at 0x08000000, VTOR set
resc_of = lambda cpu: os.path.abspath(os.path.join(D, RESC.get(cpu, 'run_one.resc')))
ALL = {}
with tempfile.TemporaryDirectory() as T:
  for tname, (cpu, ld, repl, fl) in TARGET.items():
    out = {}
    for k, nm in KERN.items():
        n = {}
        for r in REPS:
            elf = os.path.join(T, f'b_{k}_{r}.elf')
            subprocess.run(([RVGCC, *fl] if cpu.startswith('rv32') else ['arm-none-eabi-gcc', f'-mcpu={cpu}', '-mthumb', *fl]) + ['-O2', '-ffreestanding', '-nostdlib', f'-DKERNEL={k}', f'-DREP={r}', '-T', os.path.join(D, ld), os.path.join(D, 'bench.c'), '-lgcc', '-o', elf], check=True)
            o = subprocess.run(['renode', '--disable-xwt', '--console', '-e', f'$elf=@{elf}; $platform=@platforms/cpus/{repl}; include @{resc_of(cpu)}'], capture_output=True, text=True, timeout=180).stdout
            n[r] = int(re.findall(r'0x0000000000[0-9A-F]+', o)[-1], 16)
        ipm = (n[REPS[1]] - n[REPS[0]]) / ((REPS[1] - REPS[0]) * L); out[nm] = dict(instruksi=n, instruksi_per_mac=ipm); print(f'{tname:30s} {nm:5s} {ipm:6.2f} instructions/MAC  ({n})')
    ALL[tname] = out
json.dump(dict(platform='Renode 1.17.0, soft-float', catatan='instruksi, bukan siklus; batas bawah siklus', hasil=ALL), open('results/final/renode_stm32.json', 'w'), indent=1)
