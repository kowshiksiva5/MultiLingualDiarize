"""Scoring against ground-truth test recordings without trusting word times (the main engine can place a sentence many
seconds late, so counting the words inside each clip's time window scores a correct transcript as wrong).
The whole reference and the whole transcript are lined up in order by edit distance; a word is its consonant
skeleton, so मीटिंग = meeting = miting. Importable: rate(refs, words) -> dict."""
import numpy as np
from mixscribe.text import skeleton, norm


def keys_of(words, a=None, b=None):
    out = []
    for n, w in enumerate(sorted(words, key=lambda w: w['start'])):
        if a is not None and not (a <= w['start'] < b):
            continue
        out += [(k, n) for k in map(skeleton, norm(w['text']).split()) if k]
    return out


def char_edits(a, b):
    """Edit distance between two strings."""
    if not a or not b:
        return len(a) + len(b)
    bk, prev, steps = np.array([ord(c) for c in b]), np.arange(len(b) + 1), np.arange(len(b) + 1)
    for i, ch in enumerate(a, 1):
        row = np.minimum(prev + 1, np.concatenate(([i], prev[:-1] + (bk != ord(ch)))))
        prev = np.minimum.accumulate(row - steps) + steps
    return int(prev[-1])


def rate(refs, words, a=None, b=None, flags=None):
    """Word error rate (%) of `words` against the reference clips that lie inside [a, b), in all and per language,
    plus how many of the transcript's words are right. `flags`: one bool per word; then also the share right among
    the flagged and the unflagged words (are the 'heard twice' words really more reliable?).
    'cer': the same per clip on letters instead of words (each clip gets the transcript words the word line-up gave
    it), which does not punish a word split or joined differently ("ballలో" against "ball lo")."""
    clips = [r for r in refs if (a is None or (r['start'] >= a and r['end'] <= b))]
    ref, ends = [], []
    for r in clips:
        ref += [(k, r['language']) for k in map(skeleton, norm(r['text']).split()) if k]
        ends.append(len(ref))
    slack = 0 if a is None else 6.0
    hyp = keys_of(words, None if a is None else a - slack, None if a is None else b + slack)
    errors, right, cut = align(ref, hyp, windowed=a is not None)
    R, H = len(ref), len(hyp)
    count = {}
    for _, lang in ref:
        count[lang] = count.get(lang, 0) + 1
    out = {lang: round(100 * errors.get(lang, 0) / n, 1) for lang, n in sorted(count.items())}
    out['all'] = round(100 * sum(errors.values()) / max(R, 1), 1)
    out['words'] = H
    letters, first = {}, 0
    for r, last in zip(clips, ends):
        want, got = ''.join(k for k, _ in ref[first:last]), ''.join(k for k, _ in hyp[cut[first]:cut[last]])
        tally = letters.setdefault(r['language'], [0, 0])
        tally[0], tally[1], first = tally[0] + char_edits(want, got), tally[1] + len(want), last
    out['cer'] = {lang: round(100 * e / max(n, 1), 1) for lang, (e, n) in sorted(letters.items())}
    out['cer']['all'] = round(100 * sum(e for e, _ in letters.values()) / max(sum(n for _, n in letters.values()), 1), 1)
    if flags is not None:
        flagged = np.array([bool(flags[n]) for _, n in hyp])
        for name, mask in (('right_if_confirmed', flagged), ('right_if_not', ~flagged)):
            out[name] = f'{100 * right[mask].mean():.1f}% of {int(mask.sum())}' if mask.any() else 'none'
    return out


def align(ref, hyp, windowed=False):
    """Edit-distance line-up of reference keys (key, language) against transcript keys (key, word index).
    Returns (errors per language, which transcript keys are right, cut) where cut[i] is how many transcript keys the
    first i reference keys took. `windowed`: the transcript may start and end mid-way for free."""
    R, H = len(ref), len(hyp)
    ids = {k: i for i, k in enumerate({k for k, _ in ref} | {k for k, _ in hyp})}
    rk, hk = np.array([ids[k] for k, _ in ref]), np.array([ids[k] for k, _ in hyp])
    table = np.zeros((R + 1, H + 1), dtype=np.int32)
    table[0] = 0 if windowed else np.arange(H + 1)          # a window may start and end mid-transcript for free
    steps = np.arange(H + 1)
    for i in range(1, R + 1):
        row = np.minimum(table[i - 1] + 1, np.concatenate(([i], table[i - 1, :-1] + (hk != rk[i - 1]))))
        table[i] = np.minimum.accumulate(row - steps) + steps
    j = int(np.argmin(table[R])) if windowed else H
    i, errors, right = R, {}, np.zeros(H, dtype=bool)
    cut = np.zeros(R + 1, dtype=int)  # cut[i]: how many transcript words the first i reference words took
    cut[R] = j
    while i > 0:
        lang = ref[i - 1][1]
        if j > 0 and table[i, j] == table[i - 1, j - 1] + (hk[j - 1] != rk[i - 1]):
            if hk[j - 1] == rk[i - 1]:
                right[j - 1] = True
            else:
                errors[lang] = errors.get(lang, 0) + 1
            i, j = i - 1, j - 1
            cut[i] = j
        elif j > 0 and table[i, j] == table[i, j - 1] + 1:
            errors[lang] = errors.get(lang, 0) + 1
            j -= 1
        else:
            errors[lang] = errors.get(lang, 0) + 1
            i -= 1
            cut[i] = j
    if not windowed and j > 0 and ref:
        errors[ref[0][1]] = errors.get(ref[0][1], 0) + j
    return errors, right, cut


def clock(refs, words):
    """How well the word times fit: of the words that line up with the reference (by order), the share stamped inside
    the clip they were spoken in, and the shares more than 2 s and 5 s outside it."""
    ref = [(k, r) for r in refs for k in map(skeleton, norm(r['text']).split()) if k]
    hyp = [(k, w['start']) for w in sorted(words, key=lambda w: w['start']) if (k := skeleton(w['text']))]
    ids = {k: i for i, k in enumerate({k for k, _ in ref} | {k for k, _ in hyp})}
    rk, hk = np.array([ids[k] for k, _ in ref]), np.array([ids[k] for k, _ in hyp])
    table = np.zeros((len(rk) + 1, len(hk) + 1), dtype=np.int32)
    for i in range(len(rk)):
        table[i + 1, 1:] = np.maximum.accumulate(np.maximum(np.where(hk == rk[i], table[i, :-1] + 1, 0), table[i, 1:]))
    i, j, off = len(rk), len(hk), []
    while i and j:
        if table[i, j] == table[i - 1, j]:
            i -= 1
        elif table[i, j] == table[i, j - 1]:
            j -= 1
        else:
            r, t = ref[i - 1][1], hyp[j - 1][1]
            off.append(max(r['start'] - t, t - r['end'], 0.0))
            i, j = i - 1, j - 1
    off = np.array(off)
    return {'matched': len(off), 'inside_clip': round(100 * float((off == 0).mean()), 1), 'over_2s': round(100 * float((off > 2).mean()), 1),
            'over_5s': round(100 * float((off > 5).mean()), 1)}


if __name__ == '__main__' and len(__import__('sys').argv) > 2:  # truth.py refs.json name=words.json ...
    import json, sys
    refs = json.load(open(sys.argv[1]))
    for arg in sys.argv[2:]:
        name, path = arg.split('=', 1)
        words = json.load(open(path)); words = words['words'] if isinstance(words, dict) else words
        print(f'{name:26s}', rate(refs, words, flags=[w.get('support', 0) > 0 for w in words] if words and 'support' in words[0] else None), '| times', clock(refs, words))
elif __name__ == '__main__':  # self-check: a perfect copy scores 0, a wrong word and a dropped word count once each
    refs = [{'language': 'x', 'start': 0, 'end': 5, 'text': 'रूमानियत में cultural determinism का बड़ा element था'},
            {'language': 'y', 'start': 6, 'end': 9, 'text': 'two dry powders mixed'}]
    words = [{'text': t, 'start': 40.0 + i} for i, t in enumerate('रूमानियत में cultural determinism का बड़ा element था two dry powders mixed'.split())]
    assert rate(refs, words)['all'] == 0.0, rate(refs, words)
    words[2]['text'], words = 'natural', words[:-1]
    got = rate(refs, words, flags=[True] * len(words))
    assert got['x'] == 12.5 and got['y'] == 25.0 and got['right_if_confirmed'].startswith('90.9'), got
    assert char_edits('kitten', 'sitting') == 3 and rate(refs, words)['cer']['all'] > 0
    split = [{'text': t, 'start': float(i)} for i, t in enumerate('two dry pow ders mixed'.split())]
    assert rate(refs[1:], split)['all'] == 50.0 and rate(refs[1:], split)['cer']['all'] == 0.0  # a split word costs words, not letters
    assert clock(refs, [{'text': t, 'start': 1.0 + 7 * (i > 7)} for i, t in enumerate('रूमानियत में cultural determinism का बड़ा element था two dry powders mixed'.split())])['inside_clip'] == 100.0
    print('truth ok')
