#!/usr/bin/env python3
"""Rebuild init.inc: average the adapted models left behind by encoding training clips.
usage: train.py ./lark clip.y4m ...      (./lark must be built with -DLARK_TRAIN; rebuild afterwards)"""
import subprocess, sys, os, glob, tempfile, struct, numpy as np
def write(P, M):
    with open(os.path.join(os.path.dirname(__file__) or '.', '..', 'init.inc'), 'w') as f:
        f.write('static const u8 kInitP[2][%d] = {\n' % P.shape[1]); f.write(',\n'.join('{' + ','.join(map(str, r)) + '}' for r in P)); f.write('};\n')
        f.write('static const i16 kInitM[2][%d] = {' % M.shape[1]); f.write(',\n'.join('{' + ','.join(map(str, r)) + '}' for r in M)); f.write('};\n')
NM = 30  # mixer weights at the end of the structure
if len(sys.argv) == 3 and sys.argv[1] == '--blank':
    n = int(sys.argv[2]); write(np.full((2, n), 128), np.full((2, NM), 6500)); sys.exit()
lark, clips = sys.argv[1], sys.argv[2:]
P, M = [], []
with tempfile.TemporaryDirectory() as d:
    for i, c in enumerate(clips):
        for q in (22, 27, 32, 37):
            subprocess.run([lark, 'enc', '-q', str(q), c, '/dev/null'], env=dict(os.environ, DUMP=f'{d}/{i}_{q}'), check=True, stderr=subprocess.DEVNULL)
    for t in 'IB':
        num = den = 0; mm = []
        for f in glob.glob(f'{d}/*.{t}.*'):
            b = open(f, 'rb').read(); n = (len(b) - 4 * NM) // 6
            r = np.frombuffer(b[:n * 6], dtype=np.dtype([('a', '<u2'), ('b', '<u2'), ('n', 'u1'), ('p', 'u1')]))
            p = np.clip((r['a'].astype(float) + r['b']) / 131072, .004, .996); w = r['n'].astype(float)
            num = num + w * np.log(p / (1 - p)); den = den + w; mm.append(np.frombuffer(b[-4 * NM:], '<i4'))
        l = num / np.maximum(den, 1e-9); P.append(np.clip(np.floor(256 / (1 + np.exp(-l))), 1, 254).astype(int)); M.append(np.round(np.mean(mm, 0) / 4).astype(int))
write(np.array(P), np.array(M))
