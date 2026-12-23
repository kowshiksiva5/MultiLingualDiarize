# mixscribe in detail

The [README](../README.md) has the short version. This page holds every step, every number and every known limit.
Commit ids here and in the experiment log are from the private working copy this repository is published from.

## Every step

1. **Audio**: any format ffmpeg reads; quiet recordings are lifted to a working level (a file 35 dB down scored as
   well as the normal one). In a noisy room (speech less than 20 dB over the noise floor) a filtered copy
   (MossFormer2 SE 48K) feeds SraVaani and the third decode; the first two decodes stay on the plain audio.
2. **Speakers**: a speaker model marks who talks when; speech without words around it is how the tool finds
   dropped stretches.
3. **Language**: Whisper large-v3's detector listens to six stretches of talk. Only a clearly heard language other than
   the Indian ones and English changes the plan.
4. **Helpers, each in a process of its own that ends before the main model loads** (so memory never holds both):
   - SraVaani 1.5 (ARTPARK-IISc) writes Telugu with word times.
   - Bodhan Indic-Transcribe (Bodhan AI) writes Hindi (Core) and Telugu (Flex). It has no word times and takes them from
     the other engines. It is left out of talk that is only English, which it would write in Indian letters. It writes one
     language per window: with both Hindi and Telugu it runs after SraVaani and its windows end where the talk changes
     between them. Its own language check overrules SraVaani's where it is at least 98% sure.
   - BEATs, trained on AudioSet's strong labels (PretrainedSED), finds sounds that are not words. Of what it reports, about
     one in five is wrong, and quiet sounds such as a sniff or a gasp are mostly missed. A laugh or a cough is given to the
     speaker whose voice is heard in it, else to nobody.
5. **Two full decodes** by NVIDIA Nemotron-3.5-Transcribe 30B (official NVFP4 weights, run with mlx-audio), on the
   raw and a high-passed copy of the audio, with different chunk lengths. When Bodhan does not write every Indian
   language of the recording, or could not run, a Whisper that fits the language is run as one more voter.
6. **Vote**: per ~30-second block (and from one change of language to the next) the decode that agrees most with the others
   is kept; a word nobody else has is replaced when two others agree on another, or shown as `⟨word | other⟩` when only one
   does; words the kept decode dropped come back when two others have them. Where someone talks for two seconds or more and
   the kept decode has no word, another reading is written, marked as a guess. Telugu and Hindi are written by the
   Indian-language engines wherever they hear them, also in a block that holds a sentence of each; elsewhere those engines
   only vote. What SraVaani hears decides the script there, however few words it caught: Nemotron writes one language in the
   other's letters when a recording holds both. Talk that nobody could write is listed in the receipt (`speech_but_few_words`).
7. **Clock**: Nemotron stamps some words seconds late. When a second engine fits the recording, the timeline is moved
   onto its word times (words stamped inside their true clip: 63-86% before, 91-93% now, on the test files). Bodhan's
   words are placed last, by the word times of the second engine.
8. **Scale**: stretches that are still unsettled (few confirmed words, or two decodes that differ and no third) get
   more decodes, with different context and audio, up to 6 per stretch. If most of the recording is unsettled, a
   third full decode runs instead.
9. **Feelings**: an emotion model judges the voice of each finished turn, not its words. A turn is marked only when one
   feeling is likely enough. These are guesses: on real calls only "happy" could be tested (it marked 64% of the turns with a
   laugh and 8% of the others); the other feelings were tested on acted clips only.
10. **Out**: `transcript.md` (⟨word⟩ = heard by one decode only; "Check these by ear" lists what never settled, with
   what the second engine heard there; "Not in this transcript" names any step that could not run), `transcript.json` (words, blocks, sounds, feelings, receipt), `transcript.srt`, and `work/`
   (every decode cached: a re-run decodes nothing again; `work/run.json` ties the cache to the recording and settings).

## Measurements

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
recordings, 139 samples; scorer `eval-scripts/strict.py`, where vowels and the script count):

| Held-out calls | Letter error, 16 Dec -> now | Word error, 16 Dec -> now |
|---|---|---|
| Telugu | 77.6 -> 35.5 | 90.2 -> 48.2 |
| Hindi | 44.7 -> 32.9 | 49.2 -> 33.9 |

Most of the Telugu gain is the script: the 16 Dec version wrote much Telugu talk in Latin letters. With both sides
romanised the letter error still falls, 57.0 -> 30.6 (Telugu) and 34.7 -> 29.4 (Hindi). These calls are hard; a third
to a half of the words are still wrong. Against the version just before this one (44 GB of memory), word error went
54.7 -> 48.2 (Telugu, 95% interval of the change -7.7 to -5.4; 41 of 42 recordings better) and 34.2 -> 33.9 (Hindi, -0.7 to
-0.1). The pass rules were fixed before the runs. No setting was fitted to these calls, but versions were scored on them eight
times, and one earlier guard was left out because it did worse there. Measured with the decodes of commit a73e7e3 and the vote
of commit 531d2b0, the speaker marks and the SraVaani words kept from an earlier run.

**Recordings that hold both Hindi and Telugu.** The calls above hold one language each (with English). In a two-hour file made of
13 such calls and the noisy test file, the Telugu calls had 43.7% word errors against 34.8% when each is transcribed alone: the
votes had shut out the better Telugu engine. Now it is 35.4% there, and the Hindi calls 29.7%, the same as alone. These calls were
used for tuning. Left over: near a change of language a few words can still come out in the other language's letters.

On the two read-speech test files above (they were used for tuning, so this is a check and no proof; scorer
`eval-scripts/regression.py`), word error Hindi-Eng / Telugu-Eng / all went 16.3 / 51.9 / 30.3 -> 13.2 / 24.1 /
17.5 (clean) and 20.4 / 59.5 / 35.9 -> 18.6 / 29.0 / 22.7 (noisy), with 99.3% and 98.9% of the words inside their clip.

**Known limit.** In a stretch of pure English talk inside a Hindi or Telugu recording, Bodhan can write the English
in Indic letters (seen on one tuning call). A guard against it cost Hindi accuracy on the held-out calls, so it is
not in. Bodhan is left out only when nearly the whole recording is English.

**Known limit.** A block where Bodhan repeats itself is given to the other engines, to keep a decode loop out of the
transcript. A speaker who really repeats a phrase five times triggers it too (once on the held-out calls), and that
block is then written less well.

**Known limit.** Where one decode is made of two windows, a sentence that is really said twice, once on each side of the
joint, stands once in that decode. The other decodes join elsewhere and usually bring it back.

**Known limit.** Where the transcript goes from one decode to another and the two heard the same talk differently, that talk
can stand twice; the second reading is marked as a guess.

**Known limit.** Votes count within one run. Two spellings of one word ("CEO", "chief executive officer") do
not merge, and `focus` decodes from an earlier run do not vote in a later one, so the transcript can print a
minority reading. Before quoting a word the decodes split on, run `focus` on that passage.

## Other languages

Built and measured on Hindi, Telugu and English. A first look at four others, one three-minute file of joined read clips
each (FLEURS), word error: English 3.9%, Spanish 2.2%, Russian 10.6%, Tamil (named) 27.6%. Nemotron also writes the languages below. One of them is recognised by
itself when it is clearly heard, and is then transcribed together with English; or name it with `--languages`.

Arabic, Bulgarian, Croatian, Czech, Danish, Dutch, Estonian, Finnish, French, German, Greek, Hebrew, Hungarian,
Indonesian, Italian, Korean, Latvian, Lithuanian, Maltese, Norwegian, Polish, Portuguese, Romanian, Russian, Slovak,
Slovenian, Spanish, Swedish, Tagalog, Turkish, Ukrainian, Vietnamese.

Other Indian languages (Tamil, Kannada, Malayalam, Bengali, Gujarati, Punjabi, Odia, Marathi, Urdu) must be named; if
one is clearly heard and was not named, the tool says so. Chinese, Japanese and Thai are left out: they have no spaces between
words, and every step here counts words.

## Setup, memory and time

Bodhan's two models are gated: accept their terms once at huggingface.co/bodhan-ai/indic-transcribe-core and
huggingface.co/bodhan-ai/indic-transcribe-flex with the account your Hugging Face token belongs to. Its first run makes it a Python environment of its own in
`~/.cache/mixscribe-ext/bodhan-venv` (torch 2.11, transformers 4.57; under transformers 5 its output is garbage). If
it cannot run, mixscribe says why and goes on without it.

After that the models are read from the local Hugging Face cache and the network is not used; the first noisy
recording still fetches the noise filter's code and weights once. `requirements.lock.txt` lists the exact package
versions the numbers here were measured with. Install from it: with torch 2.16 SraVaani cannot run.

Apple Silicon with 64 GB of memory: a run peaks at 26 to 28.5 GB, counting the engines that run as processes of their
own (eighteen whole runs, 3 seconds to 2 hours 9 minutes, in six languages; the version before this one peaked at 44 GB).
Time: about a third of the recording's length on recordings of 25 minutes or more (M4 Max; 40 minutes for the two-hour file),
half a minute to two minutes for a short clip. When the run ends, or is stopped or killed, those processes end with it. Run one recording at a time.

## Models and licences

| Model | Job | Licence on its card |
|---|---|---|
| [Nemotron 3.5 Transcribe 30B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4) | the main decodes | OpenMDW 1.1 |
| [Bodhan Indic-Transcribe](https://huggingface.co/bodhan-ai) Core and Flex, by Bodhan AI | write Hindi (Core) and Telugu (Flex) | Indic Open Model License, gated |
| [SraVaani 1.5](https://huggingface.co/ARTPARK-IISc/SraVaani-1.5) | word times, language changes, a vote | MIT |
| [Whisper large-v3](https://huggingface.co/mlx-community/whisper-large-v3-mlx) | which language; a vote where Bodhan does not write | MIT |
| [Whisper Hindi2Hinglish Apex](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Apex) | stands in for Hindi when Bodhan cannot run | Apache 2.0 |
| [Nemotron 3 Diarization](https://huggingface.co/mlx-community/Nemotron-3-Diarization) | who talks when | see its card |
| [BEATs, PretrainedSED](https://github.com/fschmid56/PretrainedSED) | sounds that are not words | MIT |
| [WavLM emotion, 3loi](https://huggingface.co/3loi/SER-Odyssey-Baseline-WavLM-Categorical) | how a speaker sounds | MIT |
| [MossFormer2 SE 48K](https://huggingface.co/starkdmi/MossFormer2_SE_48K_MLX) | noise filter | Apache 2.0 |

Check each card before any use beyond running it on your own machine.

## Test data and credits

The test data keeps its own licences:

- **CS-FLEURS** (Yan et al., Interspeech 2025; `byan/cs-fleurs`): reference sentences and transcripts of its read clips are in
  `eval-data/`. CC BY 4.0 for non-commercial use, as its dataset card states.
- **Indic DiarBench** (Mehendale et al., Interspeech 2026; `sarvamai/indic-diarbench`): its card and scores per recording only.
  CC BY 4.0.

No audio is in this repository.

## Files

- `mixscribe/`: `cli.py` (the command and the auto-scaling loop), `pipeline.py` (decoding plans, retiming, the vote),
  `engines.py`, `bodhan.py` (Bodhan in its own environment), `child.py` (child engines end with the run), `audio.py`, `denoise.py` (MossFormer2 copy for noisy rooms), `speakers.py`, `sounds.py`
  (sounds that are not words), `feelings.py` (how a speaker sounds), `text.py`, `selfcheck.py`.
- `eval-data/`: the test clips and their reference texts. `eval-scripts/`: the scorers and experiments
  (`truth.py`, `rebuild.py` to recombine cached decodes, `build_long.py` to rebuild the test files).
- `eval-data/screen/LOG.md`: the experiment log, with everything that was tried and dropped.
