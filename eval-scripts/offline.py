"""Offline consensus experiments on cached passes: effect of retiming; how many blocks 2 passes settle."""
import glob, json, os, sys, time
import numpy as np
from mixscribe import pipeline

O = sys.argv[1]
d = np.load(O + '/speakers.npz'); stride = float(d['stride']); act = (d['probs'] > 0.5).any(1)
order = ['raw_180', 'hp_90', 'df_135', 'raw_60', 'hp_150', 'df_105']
P = {n: json.load(open(f'{O}/pass_{n}.json')) for n in order if os.path.exists(f'{O}/pass_{n}.json')}
dur = len(act) * stride
cuts = pipeline.block_cuts(dur, act, stride)

def stats(passes, label, show=False):
    t0 = time.time()
    words, rows = pipeline.consensus(passes, cuts, act, stride)
    conf = sum(1 for w in words if w['support']) / max(len(words), 1)
    todo = pipeline.unsettled(rows, [0] * len(rows))
    secs = sum(b - a for a, b in todo)
    print(f'{label:34s} words {len(words):5d}  mean agreement {np.mean([r["agreement"] for r in rows]):.3f}  confirmed {conf:.3f}  '
          f'unsettled {secs:5.0f}s in {len(todo)} stretches  ({time.time()-t0:.1f}s)')
    if show:
        for r in rows:
            print(f'  {int(r["start"]//60):02d}:{int(r["start"]%60):02d} speech {r["speech"]:4.1f} voters {r["voters"]} {str(r["pass"]):8s} agr {r["agreement"]:.2f} conf {r["confirmed"]:.2f} words {r["words"]}')
        print('  unsettled:', [(f'{int(a//60):02d}:{int(a%60):02d}', f'{int(b//60):02d}:{int(b%60):02d}') for a, b in todo])
    return words, rows

two = {n: P[n] for n in order[:2]}
stats(two, '2 passes, own times')
t0 = time.time(); two_r = pipeline.retime(two); print(f'retime 2: {time.time()-t0:.1f}s')
stats(two_r, '2 passes, retimed', show='--show2' in sys.argv)
stats(P, f'{len(P)} passes, own times')
t0 = time.time(); R = pipeline.retime(P); print(f'retime {len(P)}: {time.time()-t0:.1f}s')
w6, r6 = stats(R, f'{len(P)} passes, retimed', show='--show6' in sys.argv)
json.dump({'words': w6, 'rows': r6}, open(sys.argv[2], 'w'), ensure_ascii=False)
