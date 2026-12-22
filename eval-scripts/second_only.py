"""Pick and run the second engine(s) for a finished run folder with the installed package; the old cache is kept
as second_engine.old.json. Usage: second_only.py <out folder> [languages]"""
import json, os, sys, time
from mixscribe import audio, cli

out = sys.argv[1]; work = out + '/work'
doc = json.load(open(out + '/transcript.json'))
languages = sys.argv[2].split(',') if len(sys.argv) > 2 else doc['receipt']['languages']
first = json.load(open(f"{work}/decode_{doc['receipt']['decodes'][0]}.json"))['words']
t0 = time.time()
second = cli.second_engines(languages, work + '/raw.wav', first, doc['receipt']['seconds'])
if os.path.exists(work + '/second_engine.json') and not os.path.exists(work + '/second_engine.old.json'):
    os.rename(work + '/second_engine.json', work + '/second_engine.old.json')
json.dump(second, open(work + '/second_engine.json', 'w'), ensure_ascii=False)
print(out.split('/')[-1], 'engines', [(e['engine'].split('/')[-1], e['language'], len(e['words'])) for e in second['engines']], f'{time.time() - t0:.0f} s', flush=True)
