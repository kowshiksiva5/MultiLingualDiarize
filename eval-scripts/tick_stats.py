"""How much of a run's main decodes is anchored to the second engine. Usage: tick_stats.py <out folder> <second engine file> [n]"""
import json, sys
import numpy as np
from mixscribe import pipeline
from mixscribe.text import skeleton
out, second_file = sys.argv[1], sys.argv[2]; n_second = int(sys.argv[3]) if len(sys.argv) > 3 else 9
work = out + '/work'
doc = json.load(open(out + '/transcript.json')); duration = doc['receipt']['seconds']
second = json.load(open(f'{work}/{second_file}'))
engines = second['engines'][:n_second] if isinstance(second, dict) else [{'words': second, 'engine': 'old'}]
for name in [x for x in doc['receipt']['decodes'] if not x.startswith('second engine')][:2]:
    main = json.load(open(f'{work}/decode_{name}.json'))['words']
    ka = [skeleton(w['text']) for w in main]; ta = np.maximum.accumulate([w['start'] for w in main])
    for e in engines:
        sec = [w for w in e['words'] if w['text'].strip(' .,?!').lower() != 'nan']
        kb = [skeleton(w['text']) for w in sec]; tb = np.maximum.accumulate([w['start'] for w in sec])
        pairs = pipeline._runs(pipeline.align(ka, kb, ta, tb))
        at = np.array(sorted(tb[j] for _, j in pairs))
        gaps = np.diff(np.concatenate(([0.0], at, [duration])))
        print(f"{out.split('/')[-1]:14s} {name:8s} vs {e['engine'].split('/')[-1][:28]:28s}: main words {len(main)}, second words {len(sec)}, in shared runs {len(pairs)} = {100 * len(pairs) / len(main):.0f}% of main, {100 * len(pairs) / max(len(sec), 1):.0f}% of second | longest stretch without one {gaps.max():.0f} s | time in gaps over 20 s {gaps[gaps > 20].sum() / duration * 100:.0f}%")
