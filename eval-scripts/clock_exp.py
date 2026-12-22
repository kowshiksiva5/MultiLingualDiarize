"""Where should the second engine's clock be applied: not at all (A), before the vote (B, as coded), or after it (C)?
Usage: clock_exp.py <out folder> <refs.json> <second engine file> <how many second engines>"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from mixscribe import pipeline
from truth import rate, clock

out, refs, second_file, n_second = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3], int(sys.argv[4])
work = out + '/work'
doc = json.load(open(out + '/transcript.json')); duration = doc['receipt']['seconds']
d = np.load(work + '/speakers.npz'); stride = float(d['stride']); activity = (d['probs'] > 0.5).any(1)
second = json.load(open(f'{work}/{second_file}'))
engines = second['engines'][:n_second] if isinstance(second, dict) else [{'words': second}]
passes = {}
for name in doc['receipt']['decodes']:
    if name.startswith('second engine'):
        for k, e in enumerate(engines):
            passes['second engine' + (f' {k + 1}' if k else '')] = {'words': [w for w in e['words'] if w['text'].strip(' .,?!').lower() != 'nan'], 'spans': [[0.0, duration]], 'witness': True}
    else:
        passes[name] = json.load(open(f'{work}/decode_{name}.json'))
cuts = pipeline.block_cuts(duration, activity, stride)
plain = {n: {k: v for k, v in p.items() if k != 'witness'} for n, p in passes.items()}
flags = {n: bool(p.get('witness')) for n, p in passes.items()}

def flagged(timed):
    return {n: ({**p, 'witness': True} if flags[n] else p) for n, p in timed.items()}

def ticks_of(t1):
    """(shared time, clock time) for every word of a second engine that lines up with a main decode in a run."""
    ticks = set()
    for n in passes:
        if not flags[n]:
            continue
        raw = np.maximum.accumulate([w['start'] for w in passes[n]['words']])
        for w1, r in zip(t1[n]['words'], raw):
            if abs(w1['start'] - r) > 1e-6 or True:
                ticks.add((w1['start'], float(r)))
    return ticks

def report(tag, words):
    r = rate(refs, words, flags=[w['support'] > 0 for w in words]); c = clock(refs, words)
    cov = pipeline.coverage(words, activity, stride)
    print(f"{tag:34s} WER {r['all']:5.1f} (hi {r['hin-eng']}, te {r['tel-eng']}) CER {r['cer']['all']:5.1f} words {r['words']} | conf right {r['right_if_confirmed']} | not {r['right_if_not']} | inside clip {c['inside_clip']} over2 {c['over_2s']} over5 {c['over_5s']} | cov {cov}", flush=True)

t1 = pipeline.retime(plain)                      # step 1 only: nobody is flagged, so no clock map
wA, _ = pipeline.consensus(flagged(t1), cuts, activity, stride)
report('A no clock', wA)
t2 = pipeline.retime(passes)                     # as coded: clock before the vote
wB, _ = pipeline.consensus(t2, cuts, activity, stride)
report('B clock before the vote', wB)
# C: vote on the shared timeline, then move the result onto the clock with the same map the code builds
main = next(n for n in passes if not flags[n])
pairs = sorted(zip([w['start'] for w in t1[main]['words']], [w['start'] for w in t2[main]['words']]))
at = np.array([a for a, _ in pairs]); to = np.maximum.accumulate([b for _, b in pairs])
keep = np.concatenate(([True], np.diff(at) > 0)); at, to = at[keep], to[keep]
wC = [dict(w) for w in wA]
for w in wC:
    s = float(np.interp(w['start'], at, to)); w['start'], w['end'] = s, s + w['end'] - w['start']
report('C clock after the vote', wC)
