"""Ground-truth test recordings: CS-FLEURS read clips (Hindi-English and Telugu-English, human-checked text) joined
into one long file, clean and with the real room noise of a recorded call under it.
Usage: build_long.py <clips dir> <out dir> <noise wav> <speakers.npz of the noise wav>
<clips dir> holds hin-eng.json, tel-eng.json and audio/ (eval-data/csfleurs for tuning, eval-data/heldout-csfleurs)."""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf

S = Path(sys.argv[1])
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
rows = [r for pair in zip(json.load(open(S / 'hin-eng.json')), json.load(open(S / 'tel-eng.json'))) for r in pair]  # languages alternate
gap = np.zeros(int(0.8 * 16000), dtype=np.float32)
parts, refs, t = [], [], 0.0
for r in rows:
    x, sr = sf.read(S / 'audio' / Path(r['file_name']).name, dtype='float32'); assert sr == 16000
    refs.append({'id': r['id'], 'language': r['language'], 'start': round(t, 2), 'end': round(t + len(x) / sr, 2), 'text': r['text']})
    parts += [x, gap]; t += (len(x) + len(gap)) / sr
clean = np.concatenate(parts)
sf.write(out / 'mixed_clean.wav', clean, 16000, subtype='PCM_16')
json.dump(refs, open(out / 'refs.json', 'w'), ensure_ascii=False, indent=1)
# real noise: the stretches of a call where nobody speaks, looped, 8 dB under the read speech
noise, sr = sf.read(sys.argv[3], dtype='float32')
d = np.load(sys.argv[4]); stride = float(d['stride']); quiet = ~(d['probs'] > 0.5).any(1)
hop = int(sr * stride); keep = np.repeat(quiet[:len(noise) // hop], hop)
bed = noise[:len(keep)][keep]
bed = np.tile(bed, len(clean) // len(bed) + 1)[:len(clean)]
level = lambda x: np.sqrt((x ** 2).mean())
speech = clean[np.abs(clean) > 0.01]
bed *= level(speech) / level(bed) * 10 ** (-8 / 20)
noisy = clean + bed
sf.write(out / 'mixed_noisy.wav', noisy / max(1.0, np.abs(noisy).max()), 16000, subtype='PCM_16')
print(f'{len(rows)} clips, {t / 60:.1f} min; noise bed {len(noise[:len(keep)][keep]) / sr:.0f} s of room tone, 8 dB under speech')
