"""Measure timestamp drift between passes: global LCS on skeletons (time band 150 s), then time differences of matched words."""
import glob, json, os, sys
import numpy as np
from mixscribe.text import skeleton

def lcs_pairs(a, b, ta, tb, band=150.0):
    n, m = len(a), len(b)
    ua = {k: i for i, k in enumerate(sorted(set(a) | set(b)))}
    A = np.array([ua[x] for x in a]); B = np.array([ua[x] for x in b]); TA = np.array(ta); TB = np.array(tb)
    table = np.zeros((n + 1, m + 1), dtype=np.int16)
    for i in range(n):
        match = (B == A[i]) & (np.abs(TB - TA[i]) <= band)
        prev = table[i]
        cand = np.where(match, prev[:-1] + 1, prev[1:])
        table[i + 1, 1:] = np.maximum.accumulate(cand)
    pairs, i, j = [], n, m
    while i and j:
        if a[i - 1] == b[j - 1] and abs(ta[i - 1] - tb[j - 1]) <= band and table[i, j] == table[i - 1, j - 1] + 1:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif table[i - 1, j] >= table[i, j - 1]:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]

O = sys.argv[1]
P = {os.path.basename(f)[5:-5]: json.load(open(f)) for f in sorted(glob.glob(O + '/pass_*.json'), key=os.path.getmtime)}
names = list(P)
K = {n: [skeleton(w['text']) for w in P[n]['words']] for n in names}
T = {n: [w['start'] for w in P[n]['words']] for n in names}
import time
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        t0 = time.time()
        a, b = names[i], names[j]
        pairs = lcs_pairs(K[a], K[b], T[a], T[b])
        d = np.array([T[b][y] - T[a][x] for x, y in pairs])
        ta = np.array([T[a][x] for x, _ in pairs])
        bad = np.abs(d) > 5
        # where are the drifted matches (by minute)
        mins = {}
        for t, isbad in zip(ta, bad):
            if isbad: mins[int(t // 60)] = mins.get(int(t // 60), 0) + 1
        print(f'{a:8s} vs {b:8s}: matched {len(pairs):4d} of {len(K[a])}/{len(K[b])}  |dt|>2s {np.mean(np.abs(d)>2):.1%}  >5s {bad.mean():.1%}  >15s {np.mean(np.abs(d)>15):.1%}  ({time.time()-t0:.1f}s)  drifted minutes: {dict(sorted(mins.items()))}')
