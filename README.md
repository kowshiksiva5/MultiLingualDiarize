# mixscribe

Transcribes recordings where people switch between Hindi, Telugu and English, on this Mac, with open models.
Audio in, transcript out: it works out by itself how much decoding each stretch needs.

```bash
mixscribe call.m4a                              # transcript in call.mixscribe/ next to the recording
mixscribe call.m4a --names "0=Asha,1=Me"        # name the speakers afterwards (instant, nothing is decoded again)
mixscribe focus call.mixscribe 05:10-05:50      # decode one passage 8 more times and show where the decodes agree
mixscribe selfcheck                             # built-in checks, no model needed
```

Options: `--out <folder>`, `--languages hindi,telugu,english` (the default; Tamil, Kannada, Malayalam, Bengali,
Gujarati, Punjabi, Marathi, Odia and Urdu are accepted but not measured), `--terms "Kubernetes,Sankranti"` (names
and jargon to bias toward), `--english` (adds a machine English translation), `--no-speakers`.

## What it does

1. **Audio**: any format ffmpeg reads; quiet recordings are lifted to a working level (a file 35 dB down scored as
   well as the normal one). In a noisy room (speech less than 20 dB over the noise floor) a filtered copy
   (MossFormer2 SE 48K) feeds SraVaani and the third decode; the first two decodes stay on the plain audio.
2. **Speakers**: a speaker model marks who talks when; speech without words around it is how the tool finds
   dropped stretches.
3. **Two full decodes** by NVIDIA Nemotron-3.5-Transcribe 30B (official NVFP4 weights, run with mlx-audio), on the
   raw and a high-passed copy of the audio, with different chunk lengths.
4. **Second engines, chosen by measurement**: four 45-second samples go to Whisper tuned for Hindi
   (Oriserve/Whisper-Hindi2Hinglish-Apex), Whisper large-v3 in Telugu and Whisper large-v3 in English. The one that
   shares the most words with the first decode is run on the whole file, plus any other that shares at least half as
   many, or that clearly wins a sample (a recording in two halves). Each runs in a process of its own: the two Whisper
   stacks together in one process crash it.
5. **Indic writers**: SraVaani 1.5 (ARTPARK-IISc, MIT) writes Telugu, and Bodhan Indic-Transcribe Core (Bodhan AI,
   Indic Open Model License) writes Hindi and Telugu, in the blocks where they hear those scripts; the Nemotron decodes
   vote there. Bodhan writes English in Indic script and has no word times: it takes times from the decodes, and an
   English word gets the Latin spelling a decode has in the same place. Against the same build without Bodhan,
   rebuilt from the same cached decodes on DiarBench real calls (tuning set), this cut strict letter errors from 40.3
   to 39.0 (Telugu) and 39.3 to 34.7 (Hindi). A block where Bodhan's words loop is written by the other engines.
6. **Vote**: per ~30-second block the decode that agrees most with the others is kept; a word nobody else has is
   replaced when two others agree on another, or shown as `⟨word | other⟩` when only one does; words the kept decode
   dropped come back when two others have them. Second engines confirm words but are never the text.
7. **Clock**: Nemotron stamps some words seconds late. When a second engine fits the recording, the timeline is moved
   onto its word times (words stamped inside their true clip: 63-86% before, 91-93% now, on the test files).
8. **Scale**: stretches that are still unsettled (few confirmed words, or two decodes that differ and no third) get
   more decodes, with different context and audio, up to 6 per stretch. If most of the recording is unsettled, a
   third full decode runs instead.
9. **Out**: `transcript.md` (⟨word⟩ = heard by one decode only; "Check these by ear" lists what never settled, with
   what the second engine heard there), `transcript.json` (words, blocks, receipt), `transcript.srt`, and `work/`
   (every decode cached: a re-run decodes nothing again; `work/run.json` ties the cache to the recording and settings).

## How good it is

The table below is history: the first version and the 16 December version, which is the frozen baseline the
current build is judged against. The current build's numbers follow it.

Test file: 120 read clips from CS-FLEURS (Hindi-English and Telugu-English code-switched speech), joined into one
25-minute recording, plus a noisy copy and a noisy copy 35 dB down. Scorer: `eval-scripts/truth.py`. Read speech is
easier than a phone call; use these to compare versions, not as a promise for a conversation.

| Test file | Version | Word error (Hindi-Eng / Telugu-Eng / all) | Letter error (all) | Words inside their clip |
|---|---|---|---|---|
| clean | first version (English Whisper as second engine) | 20.2 / 53.8 / 33.5 | 14.2 | 63% |
| clean | 16 Dec version (picks the Hindi-tuned and Telugu engines) | 16.1 / 53.1 / 30.7 | 11.1 | 91% |
| noisy | first version | 21.6 / 65.0 / 38.8 | 15.2 | 83% |
| noisy | 16 Dec version (same two engines) | 20.0 / 63.3 / 37.1 | 15.2 | 93% |
| noisy, 35 dB down | first version | 20.1 / 61.5 / 36.4 | 13.5 | 86% |
| noisy, 35 dB down | 16 Dec version (same two engines) | 19.0 / 59.6 / 35.0 | 13.0 | 92% |
| noisy, same clips regrouped: Hindi half, then Telugu half | 16 Dec version (picked both engines by itself) | 13.4 / 52.8 / 29.0 | 11.4 | 97% |

The Telugu engine on top of the Hindi-tuned one lowered word error 32.1 -> 30.7 (clean), 37.4 -> 37.1 (noisy) and
35.8 -> 35.0 (noisy, 35 dB down). The regrouped file scores better than the interleaved one (29.0 against 37.1),
likely because each language comes in one long stretch, as in a real conversation (not tested separately).

Telugu word error is inflated by spelling and word joins in the references; letter error is the fairer number there.
Words the tool marks as confirmed are right 72-77% of the time, unmarked words 6-26%.
Engines alone on the clean file: Nemotron's best single decode 36.3% word error, the Hindi-tuned Whisper 41.1%
(12.5% on the Hindi-English half, 84.9% on Telugu), Whisper large-v3 in Telugu 63.7%, in English 83.7%.

**Current build against the 16 Dec version.** On real phone calls (DiarBench held-out set: 42 Telugu and 42 Hindi
recordings, 139 samples, never used for tuning; scorer `eval-scripts/strict.py`, where vowels and the script count):

| Held-out calls | Letter error, 16 Dec -> now | Word error, 16 Dec -> now |
|---|---|---|
| Telugu | 77.6 -> 40.1 | 90.2 -> 54.7 |
| Hindi | 44.7 -> 33.2 | 49.2 -> 34.2 |

Most of the Telugu gain is the script: the 16 Dec version wrote much Telugu talk in Latin letters. With both sides
romanised the letter error still falls, 57.0 -> 33.1 (Telugu) and 34.7 -> 29.6 (Hindi). Time: 0.98x the 16 Dec
version's. These calls are hard; a third to a half of the words are still wrong. The run was made on commit 8bc5adb;
the fixes since then, applied to the same engine outputs, leave Telugu as it is and move Hindi by +0.01.

On the two read-speech test files above (they were used for tuning, so this is a check and no proof; scorer
`eval-scripts/regression.py`), word error Hindi-Eng / Telugu-Eng / all went 16.3 / 51.9 / 30.3 -> 13.4 / 37.4 /
22.9 (clean) and 20.4 / 59.5 / 35.9 -> 19.3 / 41.6 / 28.1 (noisy).

**Known limit.** In a stretch of pure English talk inside a Hindi or Telugu recording, Bodhan can write the English
in Indic letters (seen on one tuning call). A guard against it cost Hindi accuracy on the held-out calls, so it is
not in.

**Known limit.** A block where Bodhan repeats itself is given to the other engines, to keep a decode loop out of the
transcript. A speaker who really repeats a phrase five times triggers it too (once on the held-out calls), and that
block is then written less well.

**Known limit.** Votes count within one run. Two spellings of one word ("CEO", "chief executive officer") do
not merge, and `focus` decodes from an earlier run do not vote in a later one, so the transcript can print a
minority reading. Before quoting a word the decodes split on, run `focus` on that passage.

## Install

```bash
uv venv --python 3.12 && uv pip install -e .        # needs ffmpeg: brew install ffmpeg
HF_HUB_OFFLINE=0 mixscribe some.m4a                  # first run only: downloads the models (about 27 GB)
                                                     # and, on a noisy recording, clones the denoiser's code (pinned)
```

Bodhan is a gated model: accept its terms once at huggingface.co/bodhan-ai/indic-transcribe-core with the account
your Hugging Face token belongs to. Its first run makes it a Python environment of its own in
`~/.cache/mixscribe-ext/bodhan-venv` (torch 2.11, transformers 4.57; under transformers 5 its output is garbage). If
it cannot run, mixscribe says why and goes on without it.

After that the models are read from the local Hugging Face cache and the network is not used; the first noisy
recording still fetches the noise filter's code and weights once. `requirements.lock.txt` lists the exact package
versions the numbers here were measured with (`uv pip install -r requirements.lock.txt`).

Apple Silicon with 64 GB of memory: a run peaks at about 44 GB, counting the engines that run as processes of
their own (six calls of 10 to 60 minutes measured, two of them in noisy rooms: 41.6 to 44.1 GB). Time: 0.7 to 2.5 times the recording's length on calls of ten
minutes or more, 1.3 times over all of them (held-out run, other work on the Mac at times). When the run ends, or is
stopped or killed, those processes end with it. Run one recording at a time.

## Models and licences

| Model | Used for | Licence on its model card |
|---|---|---|
| nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4 | the full decodes | OpenMDW 1.1 |
| mlx-community/Nemotron-3-Diarization | who talks when | see its model card (not stated in the downloaded files) |
| mlx-community/whisper-large-v3-mlx | second engine | MIT |
| Oriserve/Whisper-Hindi2Hinglish-Apex | second engine, Hindi | Apache 2.0 |
| ARTPARK-IISc/SraVaani-1.5 | writes Telugu, word times | MIT |
| bodhan-ai/indic-transcribe-core | writes Hindi and Telugu | Indic Open Model License (gated; credit Bodhan AI) |
| starkdmi/MossFormer2_SE_48K_MLX | noise filter | Apache 2.0 |

Check each card before any use beyond running it on your own machine.

## Test data and credits

| Data | What this repository holds | Licence |
|---|---|---|
| CS-FLEURS (Yan et al., Interspeech 2025; `byan/cs-fleurs` on Hugging Face) | the reference sentences of the read clips in the test files (`eval-data/csfleurs`, `eval-data/heldout-csfleurs`, `eval-data/heldout2-csfleurs`, the `refs*.json` files) and transcripts of those clips | CC BY 4.0 for non-commercial use, as its dataset card states |
| Indic DiarBench (Mehendale et al., Interspeech 2026; `sarvamai/indic-diarbench` on Hugging Face) | its dataset card and the scores per recording (`eval-data/diarbench`); no reference transcripts | CC BY 4.0 |

No audio is in this repository.

## Licence

The code in this repository is under the MIT licence (see `LICENSE`). The models it downloads and the test data listed
above keep their own licences.

## Files

- `mixscribe/`: `cli.py` (the command and the auto-scaling loop), `pipeline.py` (decoding plans, retiming, the vote),
  `engines.py`, `bodhan.py` (Bodhan in its own environment), `child.py` (child engines end with the run), `audio.py`, `denoise.py` (MossFormer2 copy for noisy rooms), `speakers.py`, `text.py`, `selfcheck.py`.
- `eval-data/`: the test clips and their reference texts. `eval-scripts/`: the scorers and experiments
  (`truth.py`, `rebuild.py` to recombine cached decodes, `build_long.py` to rebuild the test files).
