"""Add one more second engine (by language name) to a finished run's second_engine.json. Usage: witness.py <out folder> <language>"""
import json, sys, time
from mixscribe import cli
from mixscribe.engines import HINGLISH, WHISPER, second_opinion
out, language = sys.argv[1], sys.argv[2]; work = out + '/work'
doc = json.load(open(out + '/transcript.json'))
second = json.load(open(work + '/second_engine.json'))
if any(e['language'] == language for e in second['engines']):
    sys.exit(f'{language} is already there')
code = cli.LANGUAGE_CODES[language]
model, code = (HINGLISH, 'en') if code == 'hi' else (WHISPER, code)
t0 = time.time()
words = second_opinion(model, code, work + '/raw.wav', [(0.0, doc['receipt']['seconds'])])[0]
second['engines'].append({'engine': model, 'language': language, 'words': words})
json.dump(second, open(work + '/second_engine.json', 'w'), ensure_ascii=False)
print(out.split('/')[-1], language, len(words), 'words', f'{time.time() - t0:.0f} s', flush=True)
