"""Rebuild a finished run's transcript from its cached decodes, with the installed package or an older copy of it
(--old <folder that holds a mixscribe package>), and with all decodes of the run or a chosen few. No model.
Usage: rebuild.py <out folder> <save.json> [--old <folder>] [--decodes a,b,c] [--near seconds] [--writes te,hi|none] [--sravaani words.json] [--route-share x] [--bodhan words.json] [--bodhan-writes te,hi]
--sravaani: SraVaani's words from this file instead of the run's; --route-share: pipeline.ROUTE_SHARE;
--bodhan: Bodhan's words (untimed writer of bodhan.BODHAN_WRITES, or of --bodhan-writes) added to the decodes;
without it a run's own Bodhan pass is left out.
--writes: the scripts SraVaani writes (default engines.SRAVAANI_WRITES); none = it only votes."""
import json, sys, time
args = sys.argv[1:]
if '--old' in args:
    sys.path.insert(0, args[args.index('--old') + 1])
import numpy as np
from mixscribe import pipeline, speakers
from mixscribe.engines import SRAVAANI_WRITES
from mixscribe.bodhan import BODHAN_WRITES

if '--route-share' in args:
    pipeline.ROUTE_SHARE = float(args[args.index('--route-share') + 1])
if '--near' in args:
    pipeline.NEAR = float(args[args.index('--near') + 1])
out, save = args[0], args[1]; work = out + '/work'
doc = json.load(open(out + '/transcript.json'))
names = args[args.index('--decodes') + 1].split(',') if '--decodes' in args else doc['receipt']['decodes']
d = np.load(work + '/speakers.npz'); stride = float(d['stride']); probs = d['probs']; activity = (probs > 0.5).any(1)
duration = doc['receipt']['seconds']
def rejoined(decode):
    """A saved decode as run_pass joins its windows now: what a window says again at a joint stands once."""
    kept = []
    for k, (a, b) in enumerate(decode['spans']):
        part = [w for w in decode['words'] if (not k or w['start'] >= a) and (k == len(decode['spans']) - 1 or w['start'] < b)]
        if kept and (again := pipeline.resaid(kept, part)):
            kept = kept[:again[0]]
        kept += part
    return {**decode, 'words': kept}

passes = {}
for name in names:
    if name == 'sravaani':
        writes = tuple(x for x in args[args.index('--writes') + 1].split(',') if x != 'none') if '--writes' in args else SRAVAANI_WRITES
        native = args[args.index('--sravaani') + 1] if '--sravaani' in args else work + '/sravaani.json'
        passes[name] = {'words': json.load(open(native)), 'spans': [[0.0, duration]], 'witness': True, 'writes': writes}
    elif name == 'bodhan':
        continue
    elif name.startswith(('second engine', 'whisper')):  # its name before and since 22 Dec 2026
        second = json.load(open(work + '/second_engine.json'))
        second = second['engines'][int(name.removeprefix('second engine').removeprefix('whisper') or 1) - 1]['words'] if isinstance(second, dict) else second
        passes[name] = {'words': [w for w in second if w['text'].strip(' .,?!').lower() != 'nan'], 'spans': [[0.0, duration]], 'witness': True}
    else:
        passes[name] = json.load(open(f'{work}/decode_{name}.json'))
        if hasattr(pipeline, 'resaid'):  # not in the versions before 22 Dec 2026, 16:15
            passes[name] = rejoined(passes[name])
if '--bodhan' in args:
    said = json.load(open(args[args.index('--bodhan') + 1]))
    passes['bodhan'] = {'words': said['words'] if isinstance(said, dict) else said, 'spans': [[0.0, duration]], 'witness': True,
                        'untimed': True, 'writes': tuple(args[args.index('--bodhan-writes') + 1].split(',')) if '--bodhan-writes' in args else BODHAN_WRITES}
cuts = pipeline.block_cuts(duration, activity, stride)
if 'bodhan' in passes and hasattr(pipeline, 'switch_borders'):  # not in the versions before 23 Dec 2026
    cuts = pipeline.switch_borders(cuts, passes['bodhan']['words'])
t0 = time.time()
words, rows = pipeline.consensus(pipeline.retime(passes), cuts, activity, stride)
took = time.time() - t0
speakers.assign(words, {'stride': stride, 'probs': probs})
gaps = np.diff([w['start'] for w in words])
todo = pipeline.unsettled(rows)
print(f"{'old' if '--old' in args else 'new'} | decodes {len(names)} | words {len(words)} | confirmed {sum(1 for w in words if w['support']) / len(words):.3f} | "
      f"second readings {sum(1 for w in words if 'other' in w)} | backwards {int((gaps < 0).sum())} | coverage {pipeline.coverage(words, activity, stride)} | "
      f"not settled {len(todo)} stretches, {sum(b - a for a, b in todo) / 60:.1f} min | {took:.1f} s")
json.dump({'words': words, 'rows': rows}, open(save, 'w'), ensure_ascii=False)
