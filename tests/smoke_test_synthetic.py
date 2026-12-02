#!/usr/bin/env python3
"""Smoke test on synthetic data: no dataset download is needed.

For every shipped TensorFlow Lite model of seed 42 (one and three channels, Float32 is not shipped as TFLite,
so the formats are 16x8, INT8 and 4-bit variants), the test builds a synthetic window of 3072 samples (30.72 s at 100 Hz:
Gaussian noise plus a damped P wavelet and a larger S wavelet), applies the same per-channel z-score as the
evaluation, quantizes it with the input scale and zero point of the model, runs the TFLite interpreter, and checks that
the output has shape (1, 3072, 3), is finite, sums to about one per sample (the three outputs are probabilities) and is
identical on a second run.

This verifies that the released models load and run in the stated environment. It does NOT evaluate accuracy: the models
were trained on real STEAD waveforms and a synthetic window is not expected to be picked reliably. The accuracy figures are
reproduced with the scripts in scripts/ (see README.md, "Reproducing the tables and figures").

Usage (from the repository root): python3 tests/smoke_test_synthetic.py [--models-dir models] [--seed-tag seed42]
Needs:   numpy and either tflite_runtime or tensorflow (requirements.txt).
Exit status 0 if every model passes, 1 otherwise.
"""
import argparse
import glob
import os
import sys

import numpy as np

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:  # the full TensorFlow package also provides the interpreter
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

N = 3072  # window length in samples (30.72 s at 100 Hz)


def synthetic_window(n_channels, rng):
    """Noise plus a damped P wavelet (5 Hz) and a larger S wavelet (3 Hz); z-scored per channel."""
    t = np.arange(N) / 100.0
    x = rng.standard_normal((N, n_channels))
    for onset, freq, amp in ((9.0, 5.0, 6.0), (13.0, 3.0, 12.0)):
        m = t >= onset
        wavelet = np.zeros(N)
        wavelet[m] = amp * np.exp(-(t[m] - onset) / 1.5) * np.sin(2 * np.pi * freq * (t[m] - onset))
        for c in range(n_channels):
            x[:, c] += wavelet * (1.0 if c == n_channels - 1 else 0.6)  # the last channel is the vertical one (Z)
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)


def run(model_path, window):
    it = Interpreter(model_path=model_path)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    x = window[None, :, :].astype(np.float32)
    if i['dtype'] != np.float32:
        scale, zero = i['quantization']
        info = np.iinfo(i['dtype'])
        x = np.clip(np.round(x / scale) + zero, info.min, info.max).astype(i['dtype'])
    it.set_tensor(i['index'], x)
    it.invoke()
    y = it.get_tensor(o['index'])
    if o['dtype'] != np.float32:
        scale, zero = o['quantization']
        y = (y.astype(np.float32) - zero) * scale
    return i, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models-dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models'))
    ap.add_argument('--seed-tag', default='seed42')
    args = ap.parse_args()
    paths = sorted(p for p in glob.glob(os.path.join(args.models_dir, '**', '*.tflite'), recursive=True) if args.seed_tag in os.path.basename(p))
    if not paths:
        print('no .tflite model found in', args.models_dir)
        return 1
    rng = np.random.default_rng(0)
    windows = {}
    failed = 0
    for p in paths:
        name = os.path.relpath(p, args.models_dir)
        try:
            n_ch = Interpreter(model_path=p).get_input_details()[0]['shape'][-1]
            w = windows.setdefault(n_ch, synthetic_window(n_ch, rng))
            i, y1 = run(p, w)
            _, y2 = run(p, w)
            ok_shape = y1.shape == (1, N, 3)
            ok_finite = bool(np.isfinite(y1).all())
            dev = float(np.abs(y1.sum(axis=-1) - 1.0).max()) if ok_shape else float('nan')
            ok_prob = dev < 0.05
            ok_repeat = bool(np.array_equal(y1, y2))
            peaks = ' '.join('%.2f@%d' % (y1[0, :, k].max(), y1[0, :, k].argmax()) for k in range(3)) if ok_shape else '-'
            status = 'ok  ' if (ok_shape and ok_finite and ok_prob and ok_repeat) else 'FAIL'
            failed += status == 'FAIL'
            print('%s %-52s in=%dch %-7s max|sum-1|=%.3f  peak@sample per output: %s' % (status, name, n_ch, np.dtype(i['dtype']).name, dev, peaks))
        except Exception as e:  # report and continue with the next model
            failed += 1
            print('FAIL %-52s %s: %s' % (name, type(e).__name__, e))
    print('%d of %d models passed' % (len(paths) - failed, len(paths)))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
