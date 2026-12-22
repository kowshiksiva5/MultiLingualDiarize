"""Error rates of a mixscribe run on a ground-truth test recording, per language, for the final transcript and for
each ingredient. Lined up by word order, not by time (see truth.py). Usage: score_long.py <refs.json> <out folder>"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from truth import rate

refs, out = json.load(open(sys.argv[1])), sys.argv[2]
doc = json.load(open(out + '/transcript.json'))
print('receipt', {k: doc['receipt'].get(k) for k in ('words', 'confirmed_share', 'coverage', 'not_settled', 'second_readings', 'wall_seconds', 'decodes', 'second_engine')})
print(f"{'final transcript':22s}", rate(refs, doc['words'], flags=[w['support'] > 0 for w in doc['words']]))
for p in sorted(glob.glob(out + '/work/decode_*.json')):
    name = os.path.basename(p)[7:-5]
    if '-' not in name:
        print(f"{'decode ' + name:22s}", rate(refs, json.load(open(p))['words']))
second = json.load(open(out + '/work/second_engine.json'))
print(f"{'second engine alone':22s}", rate(refs, second['words'] if isinstance(second, dict) else second))
