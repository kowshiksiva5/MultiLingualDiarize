# mixscribe

**Audio in, transcript out, on your own Mac.** Made for recordings where people switch between Hindi, Telugu and English,
often inside one sentence. It uses open models only, and the recording never leaves the machine.

```bash
mixscribe call.m4a
```

The transcript appears in `call.mixscribe/` as `.md`, `.json` and `.srt`. It looks like this (made-up example):

> **[00:12] Speaker 0:** నేను report పంపించాను, please check చేయండి
>
> **[00:16] Speaker 1:** हाँ, मैंने देखा. ⟨Friday⟩ तक finish हो जाएगा? [laughs]
>
> **[00:21] Speaker 0 (sounds happy):** Yes, definitely.

`⟨word⟩` was heard by one engine only, so check it by ear. Sounds and feelings are a model's guesses.

## Architecture

In our tests no single open model was best at all three languages. So mixscribe lets several read the same audio and vote.

```mermaid
flowchart TD
    A["Recording"] --> B["<b>1. Listen</b><br/>level, noise, speakers, languages"]
    B --> S & D & N & E
    subgraph read ["2. Read"]
        S["<b>SraVaani</b><br/>word times,<br/>language changes"]
        D["<b>Bodhan</b><br/>Hindi and<br/>Telugu text"]
        N["<b>Nemotron 30B</b><br/>the whole text,<br/>twice"]
        E["<b>BEATs</b><br/>laughs, phone,<br/>music"]
    end
    S & D & N --> V["<b>3. Vote</b><br/>on every 30 seconds;<br/>unsure parts are decoded again"]
    V --> W["<b>4. Finish</b><br/>feelings, list of what is unsure"]
    E --> W
    W --> O["Transcript"]
```

1. **Listen.** Set the level, filter noise in a noisy room, find who talks when (Nemotron Diarization) and which languages
   are spoken (Whisper large-v3).
2. **Read.** SraVaani, Bodhan and BEATs run first, in processes of their own, and are gone before the 30B model loads. That
   keeps the peak under 32 GB.
3. **Vote.** For each 30 seconds, the reading that agrees most with the others is kept; Hindi and Telugu come from the engines
   made for them. Clear speech gets two decodes, hard stretches up to six.
4. **Finish.** Talk that one reading skipped is taken from another and marked as a guess. WavLM guesses how each speaker
   sounds. What nobody could write is listed in the receipt (`transcript.json`), so nothing goes missing in silence.

Every step in full: [docs/DETAILS.md](docs/DETAILS.md).

## How good it is

Words wrong on 139 samples of real phone calls that were kept out of tuning
([Indic DiarBench](https://huggingface.co/datasets/sarvamai/indic-diarbench)); lower is better:

| | 16 Dec 2026 | 22 Dec 2026 | Now |
|---|---|---|---|
| Telugu calls | 90.2% | 54.7% | **48.2%** |
| Hindi calls | 49.2% | 34.2% | **33.9%** |
| Memory at peak | not measured | 44 GB | **26 to 28.5 GB** |

These calls are hard: a third to a half of the words are still wrong. Clear recordings do much better: 17.5% on clean read
sentences that mix English with Hindi or Telugu (used for tuning, scored more leniently). A run takes about a third of the
recording's length on an M4 Max.

Know before you rely on it:

- Check quotes by ear, above all words in `⟨ ⟩`. `mixscribe focus` decodes one passage eight more times.
- Near a change of language, a few words can come out in the other language's letters.
- About one reported sound in five is wrong. Of the feelings, only "happy" was tested on real calls.

## Install

Needs an Apple Silicon Mac (tested on one M4 Max with 64 GB of memory), [uv](https://docs.astral.sh/uv/) and ffmpeg.

```bash
brew install ffmpeg
git clone https://github.com/kowshiksiva5/mixscribe.git && cd mixscribe
uv venv --python 3.12
uv pip install -r requirements.lock.txt -e .     # the exact versions this was tested with
source .venv/bin/activate
hf auth login                                   # a free Hugging Face account
HF_HUB_OFFLINE=0 mixscribe some.m4a             # first run only: downloads the models, about 38 GB
```

Before the first run, accept the terms of Bodhan's two models with that account:
[core](https://huggingface.co/bodhan-ai/indic-transcribe-core) and
[flex](https://huggingface.co/bodhan-ai/indic-transcribe-flex). Without them mixscribe still runs, less well, and says so.

## Use

```bash
mixscribe call.m4a --names "0=Asha,1=Me"        # name the speakers afterwards; nothing is decoded again
mixscribe call.m4a --terms "Kubernetes,Sankranti"  # names and jargon to expect
mixscribe call.m4a --languages tamil,english    # other languages: see docs/DETAILS.md
mixscribe call.m4a --english                    # adds a machine translation to English
mixscribe focus call.mixscribe 05:10-05:50      # decode one passage 8 more times
mixscribe selfcheck                             # built-in checks, no model needed
```

## Licence and credits

The code is under the [MIT licence](LICENSE). The models are the work of NVIDIA, Bodhan AI (Indic-Transcribe), ARTPARK-IISc
(SraVaani), OpenAI (Whisper) and others, and keep their own licences: check the
[list](docs/DETAILS.md#models-and-licences) before any use beyond running them on your own machine. The test data comes from
CS-FLEURS (CC BY 4.0, non-commercial) and Indic DiarBench (CC BY 4.0); [credits](docs/DETAILS.md#test-data-and-credits).
No audio is in this repository.
