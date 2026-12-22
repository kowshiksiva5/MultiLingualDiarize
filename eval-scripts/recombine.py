"""Rebuild the transcript of a finished run from its cached decodes with the current retime/consensus code (no model),
and report the join defects. Usage: recombine.py <out folder> [save.json]"""
import json, sys, glob, os
import numpy as np
from mixscribe import pipeline, speakers
from mixscribe.text import skeleton

out = sys.argv[1]; work = out + '/work'
doc = json.load(open(out + '/transcript.json'))
d = np.load(work + '/speakers.npz'); stride = float(d['stride']); probs = d['probs']; activity = (probs > 0.5).any(1)
duration = doc['receipt']['seconds']
passes = {}
for name in doc['receipt']['decodes']:
    if name == 'second engine':
        passes[name] = {'words': json.load(open(work + '/second_engine.json')), 'spans': [[0.0, duration]], 'witness': True}
    else:
        passes[name] = json.load(open(f'{work}/decode_{name}.json'))
cuts = pipeline.block_cuts(duration, activity, stride)
words, rows = pipeline.consensus(pipeline.retime(passes), cuts, activity, stride)
speakers.assign(words, {'stride': stride, 'probs': probs})

def defects(words, rows, label):
    st = np.array([w['start'] for w in words]); gaps = np.diff(st)
    run = 0; runs = []
    for g in gaps:
        if g < 0.02: run += 1
        else:
            if run >= 5: runs.append(run)
            run = 0
    spk = [w.get('speaker') for w in words]; turns = []
    for s in spk:
        if turns and turns[-1][0] == s: turns[-1][1] += 1
        else: turns.append([s, 1])
    by = [[w for w in words if b['start'] <= w['start'] < b['end']] for b in rows]
    dup = seams = 0
    for k in range(len(rows) - 1):
        a, b = by[k], by[k + 1]
        if not a or not b or a[-1]['pass'] == b[0]['pass']: continue
        seams += 1
        ta = [skeleton(w['text']) for w in a[-30:]]; hb = [skeleton(w['text']) for w in b[:30]]
        if len(pipeline._runs(pipeline.align(ta, hb, np.zeros(len(ta)), np.zeros(len(hb))))) >= 4: dup += 1
    print(f"{label}: words {len(words)}, confirmed {sum(1 for w in words if w['support']) / len(words):.3f}, backwards steps {int((gaps < 0).sum())}, "
          f"same-instant pairs {float((gaps < 0.02).mean()):.3f}, runs of 6+ at one instant {len(runs)} ({sum(runs)} words), "
          f"turns {len(turns)} (<=2 words: {sum(1 for s, n in turns if n <= 2)}), no-speaker words {sum(1 for s in spk if s is None)}, "
          f"joins {seams}, joins repeating 4+ words {dup}, not settled {[(round(a), round(b)) for a, b in pipeline.unsettled(rows)]}")

defects(doc['words'], doc['blocks'], 'as written by the run')
defects(words, rows, 'rebuilt with current code')
if len(sys.argv) > 2:
    json.dump({'words': words, 'rows': rows}, open(sys.argv[2], 'w'), ensure_ascii=False)
