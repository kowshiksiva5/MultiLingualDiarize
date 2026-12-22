"""Decode names of a run with its second engines as they are now in second_engine.json. Usage: names.py <out folder> [how many second engines]"""
import json, sys
out = sys.argv[1]
d = json.load(open(out + '/transcript.json'))['receipt']['decodes']
s = json.load(open(out + '/work/second_engine.json'))
n = len(s['engines']) if isinstance(s, dict) else 1
n = min(n, int(sys.argv[2])) if len(sys.argv) > 2 else n
main = [x for x in d if not x.startswith('second engine')]
at = next(i for i, x in enumerate(d) if x.startswith('second engine'))
print(','.join(main[:at] + ['second engine' + (f' {k + 1}' if k else '') for k in range(n)] + main[at:]))
