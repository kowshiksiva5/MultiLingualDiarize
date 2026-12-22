# Screening log (tuning file only: eval-data/long, T1; never the held-out sets)

Every configuration tried, with its scores (strict / roman CER from eval-scripts/strict.py). Baseline rb_clean_apex_te:
strict CER all 68.9, roman CER all 19.5 (Hindi-English 16.9, Telugu-English 22.5); it writes everything in Latin letters.

| # | date | engine | setup | words | strict CER all / hi / te | roman CER all / hi / te | speed |
|---|---|---|---|---|---|---|---|
| 1 | 18 Dec | SraVaani 1.5 (CPU) | 30 s quiet-point windows, scripts te+hi+Latin together | 1825 | 43.3 / 54.1 / 31.6 | 33.3 / 41.3 / 24.2 | 0.09x |
| 2 | 18 Dec | SraVaani 1.5 (CPU) | 15 s quiet-point windows; decode with te+hi, then again locked to the language whose script it used most | 2462 | 18.7 / 18.4 / 19.1 | 12.6 / 11.9 / 13.4 | 0.21x |
| 3 | 18 Dec | SraVaani 1.5 (CPU) | as #2, noisy file (baseline noisy: strict 68.0, roman 22.2 / 17.5 / 27.5) | 2378 | 26.1 / 26.2 / 26.0 | 16.8 / 17.0 / 16.6 | 0.29x |
| 4 | 18 Dec | mixscribe + SraVaani witness + drift fix (run sravaani-v1-clean; first decode, speakers, Whispers reused from 16 Dec) | SraVaani only votes | 2696 | 55.0 / 39.5 / 72.0 | 18.1 / 14.0 / 22.8 | skeleton WER 28.6 (14.3 / 50.5), CER 11.0 (9.7 / 12.4); 540 s, peak 33.7 GB |
| 5 | 18 Dec | rebuild of #4 (no new decodes) | SraVaani writes Telugu blocks (writes=te) | 2606 | 40.9 / 32.0 / 50.5 | 14.5 / 10.9 / 18.6 | skeleton WER 24.2 (12.5 / 42.0), CER 9.4 (7.6 / 11.3) |
| 6 | 18 Dec | rebuild of #4 | writes=te,hi | 2489 | 17.9 / 15.3 / 20.8 | 12.1 / 9.6 / 14.9 | skeleton WER 19.8 (13.2 / 30.1), CER 10.3 (7.8 / 13.0: over the 12.6 cap) |
| 7 | 18 Dec | rebuild of #4 | SraVaani as a plain candidate (no routing) | 2686 | 46.5 / 33.6 / 60.6 | 16.1 / 12.5 / 20.2 | Nemotron's five decodes outvote it |
| 8 | 18 Dec | mixscribe ae7f2cf, fresh run (first decodes, SraVaani, speakers, Whispers reused) | writes=te, clean | - | 38.5 / 28.5 / 49.6 | 13.9 / 9.9 / 18.5 | skeleton WER 23.8 (12.1 / 41.7), CER 9.3 (7.2 / 11.6); peak 33.8 GB; all within the bar |
| 9 | 18 Dec | mixscribe ae7f2cf, fresh run (first decode, speakers, Whispers reused from 16 Dec) | writes=te, noisy | - | 33.7 / 21.3 / 47.2 | 16.9 / 12.7 / 21.7 | skeleton WER 28.4 (16.8 / 46.3), CER 12.9 (10.7 / 15.2); peak 34.1 GB; all within the bar (37.1 / 20.0 / 63.3, 15.2 / 11.7 / 18.9) |
| 10 | 20 Dec | Bodhan indic-transcribe-core alone (MPS, own env: torch 2.11, transformers 4.57) | 15 s quiet-point windows, language picked per window among te/hi, mode "mixed" | 2515 | 42.4 / 47.6 / 36.7 | 17.6 / 18.6 / 16.4 | 0.18x |
| 11 | 20 Dec | as #10, noisy file | | 2475 | 49.1 / 56.9 / 40.5 | 21.7 / 24.5 / 18.4 | 0.16x |

SraVaani alone on the release bar's skeleton scorer: clean WER 21.0 (Hindi 15.7, Telugu 29.1), CER 10.6 (10.0 / 11.3); noisy WER 28.7 (26.3 / 32.4), CER 14.5 (14.8 / 14.3). Telugu far better than Nemotron, Hindi worse: hence routing by script.

Bodhan alone on the skeleton scorer (#10, #11): clean WER 20.9 (Hindi 18.9, Telugu 24.0), CER 9.2 (9.4 / 9.1); noisy
WER 29.6 (30.6 / 28.1), CER 13.4 (15.8 / 10.8). Best Telugu of every engine run (SraVaani 29.1 / 32.4, mixscribe
494acfb 39.6, fadec02 noisy 42.3); Hindi worse than mixscribe (13.2 clean, 16.8 noisy). Its strict and roman tiers are
poor because it writes English words in Indic script even in "mixed" mode ("कल्चरल डिटर्मिनिज़म" for "cultural
determinism"); the references write English in Latin. Under transformers 5.27 its generation returns garbage (weights
load clean; checked on CPU and MPS), hence the separate env ~/.cache/mixscribe-ext/bodhan-venv.

Contamination: SraVaani 1.5 was fine-tuned on Vaani plus unnamed open-source datasets and reports FLEURS as a test set; whether CS-FLEURS text or audio overlaps is unverified. DiarBench carries the claim.

## DiarBench tuning set (T2: 20 Telugu + 22 Hindi recordings; cap 12 configurations, all listed)

Scores: per-recording pooled strict / roman CER from eval-scripts/diarbench_run.py score.

| # | date | system | setup | Telugu strict / roman CER | Hindi strict / roman CER | notes |
|---|---|---|---|---|---|---|
| T2-1 | 18 Dec | SraVaani 1.5 alone (CPU) | 15 s windows, locked, blank penalty 0 | 45.6 / 40.8 | 42.1 / 39.6 | outputs 64-65% of the reference's words: deletions 30-56% per recording even at 7% overlap; substitutions 7-26% |
| T2-2..5 | 18 Dec | SraVaani alone, first 5 min of telugu_057, hindi_047, hindi_076 | blank penalty 0 / 1 / 2 / 3 | pooled strict CER 53.7 / 49.9 / 47.9 / 47.4 | words kept 52% / 59% / 64% / 68% | 2 taken (3 adds 0.5); Hindi Hinglish talk comes out in Latin letters |

Baseline vs SraVaani alone on the first baseline DiarBench recordings (strict / roman CER): telugu_029 85.7 / 64.0 vs
49.4 / 47.1; telugu_032 74.3 / 34.5 vs 20.0 / 15.0; telugu_033 79.7 / 31.1 vs 28.1 / 26.6; telugu_037 93.1 / 28.1 vs
9.4 / 9.3. On real Telugu talk the baseline also writes Telugu in Latin letters and also misses words (DiarBench
references run 6-8 words a second where people talk over each other).
| T2-6 | 19 Dec | mixscribe c64af0e (SraVaani writes Telugu, blank penalty 2), full run | vs frozen baseline-16dec same set | 40.3 / 34.8 (baseline 79.5 / 59.1) | 39.6 / 35.1 (baseline 48.9 / 37.3) | Telugu better on 20/20 recordings (roman); Hindi worse on 4/22 by at most 2.4; peak 35.2 GB both; wall 6.30 h vs 5.68 h (1.11x; baseline's first 7 recordings shared the CPU with SraVaani screening) |
| T2-7 | 19 Dec | rebuild of T2-6 caches | writes=te,hi | 40.5 / 34.8 | 37.3 / 34.2 | Hindi gain -2.26 strict, 95% CI [-5.83, +0.67], 9/22 worse: fails the routed-writing gate (and broke the Telugu CER cap on the tuning file, #6); not taken |
| T2-8 | 19 Dec | rebuild of T2-6 caches (ablation) | writes=none (SraVaani only votes; drift fix kept) | 50.9 / 41.3 | 39.6 / 35.1 | Telugu routing gain -10.57 strict, 95% CI [-18.15, -5.69], 1/20 worse: passes the gate (also passes on the tuning file: strict 55.0 -> 40.9) |

Rebuild with writes=te reproduces T2-6 exactly (checks the rebuild tool). Tuning configurations used on T2: 8 of 12.
Power gate (council rule: superiority only if MDE <= 2 CER points on the 42 held-out recordings): Telugu strict MDE 6.71
(measured -47.3), roman 4.15 (-24.1); Hindi strict 7.41 (-8.2), roman 1.57 (-2.1). Only Hindi roman qualifies for a
superiority claim; the rest are reported as non-inferiority plus the measured effect, as the rule says.
Frozen for held-out: c64af0e (~/.cache/mixscribe-eval/c64af0e).

## Speed (19 Dec)

Held-out clean, first run of the frozen c64af0e: accuracy passed every bar measure (WER 18.9 vs baseline 31.3, CER 5.8
vs 10.8), but wall 1219 s vs 774 s = 1.57x, over the 1.25x cap. Where the time went (work-file times): waiting for
SraVaani after the first decode 1.5 min; Whisper witnesses 7.8 vs 6.6 min; decodes for 'not settled' stretches 4.7 vs
0.4 min. Cause of the last: a block SraVaani writes has one candidate and disputes with the Latin decodes, so it stayed
unsettled and drew decodes, though other decodes only vote there and cannot change its text. Fix 2fe14e5: routed
blocks count as settled. Developed and checked on the tuning file only: after six decodes 8.6 unsettled min -> 0;
accuracy vs the 11-decode run Hindi WER 12.1 -> 12.5, CER 7.2 -> 7.7, Telugu strict WER 70.4 -> 67.9 (the repairs'
45-90 s lead-in had covered Hindi clips on this interleaved file). The held-out file is run again with 2fe14e5:
the held-out set was used twice, the second time after a speed-only change.
Speed check, tuning file, fresh runs the same morning (empty caches, nothing else running): baseline-16dec 865 s,
2fe14e5 1024 s = 1.18x (cap 1.25x); peak 35.4 / 34.8 GB. 2fe14e5 needed 3 decodes (13.9 unsettled min after decode 2,
0.4 after decode 3). Accuracy, same pair: skeleton WER 24.2 vs 30.3, Hindi WER 13.7 vs 16.3, Telugu WER 40.4 vs 51.9,
CER 9.3 vs 9.6, Hindi CER 7.6 vs 8.3, Telugu CER 11.2 vs 11.0 (skeleton scorer; roman 17.9 vs 21.2, strict 46.3 vs
72.9), inside-clip 94.7 vs 91.3. The baseline moves run to run (WER 30.3 today vs 30.7 in the bar).

## Held-out CS-FLEURS (H1), 19 Dec: frozen 2fe14e5 vs baseline-16dec (both empty caches)

| variant | wall (s) | ratio | regression test | notes |
|---|---|---|---|---|
| clean | 997 vs 774 | 1.29x | PASS (WER 19.0 vs 31.3, CER 6.4 vs 10.8, Hindi 7.0 vs 15.2, Telugu 36.4 vs 54.6, inside 95.9 vs 91.4) | baseline ran first on a cold machine: its Whisper step 396 s vs 464-480 s in every later run of either build |
| noisy | 983 vs 877 | 1.12x | FAIL: CER 12.1 vs 10.8, Hindi CER 11.2 vs 9.3, Telugu CER 13.1 vs 12.5 (Hindi WER 22.2 vs 17.8); WER 30.4 vs 31.7, Telugu WER 42.2 vs 51.8 better | |

Cause (mechanism read off the held-out output, not tuned on it): the test file alternates Hindi and Telugu clips every
~6 s, so a ~30 s block holds both; a block where most of SraVaani's Indic words are Telugu is routed whole, so SraVaani
wrote 265 (clean) / 465 (noisy) words inside Hindi clips; and its per-15 s-window language lock writes a Hindi clip
sharing a window with a Telugu one in Telugu letters (96 such words in noisy Hindi clips, 37 clean). Noise makes
SraVaani hear more Telugu. Second, smaller cause, measured on the tuning file: the settle fix leaves 3 decodes, and
Hindi gains from more (tuning noisy, rebuilt: Hindi WER 18.2 with 3 decodes, 17.4 with a 4th full decode, 16.8 with all 11).
H1 has now been run twice and read for a mechanism: final claims rest on H2 (DiarBench held-out, untouched) and H3.

## After H1 (19 Dec, tuning file only)

SraVaani rebuilt (494acfb): one encoder pass shared by both decodes (encoder = 89% of its time; 25 min in 77 s, was
~3.8 min; identical words on 22/22 single-script windows) and the lock per script run instead of per window.
Rebuilds of the ae7f2cf tuning caches at 3 decodes (raw@180, hp@90, hp@150 + witnesses), new SraVaani words:

| variant | setup | WER all / hi / te | CER all / hi / te | note |
|---|---|---|---|---|
| clean | no cuts | 23.2 / 12.5 / 39.6 | 8.5 / 7.2 / 9.8 | taken |
| clean | block borders at script switches (min run 3) | 19.2 / 13.6 / 27.9 | 8.0 / 8.0 / 8.1 | |
| noisy | no cuts | 27.6 / 16.8 / 44.0 | 12.0 / 9.9 / 14.3 | taken (old SraVaani: 28.4 / 18.2 / 44.2, CER 13.2 / 11.7 / 15.0) |
| noisy | script cuts, min run 3 / 6 / 10 / 15 | 25.7-26.5 / 21.3 / 20.6 / 19.7 / 18.4 | 11.8-12.2 / 12.0 / 11.6 / 11.2 / 10.6 | |

Script cuts dropped: Telugu gains a lot, but Hindi loses words at the new short borders (Nemotron's word times are
rough; clips missing words 32 -> 56 on clean) and SraVaani no longer covers weak Nemotron stretches (the first 6 s of
the file, which both early decodes missed). Worth trying again only on real recordings that switch language for
minutes at a time. More decodes still help Hindi (noisy, all 11 decodes: Hindi WER 15.8 vs 16.8 at 3).
494acfb fresh on the tuning file (19 Dec 10:12-10:50), regression test vs the baseline: clean PASS (WER 23.6 vs
30.3, Hindi 13.2 / CER 7.4 vs 16.3 / 8.3, Telugu 39.6 / CER 10.4 vs 51.9 / 11.0, CER 8.8 vs 9.6, inside 95.7 vs
91.3); noisy PASS against the 16 Dec baseline run (WER 28.4 vs 38.8, Hindi 18.9 / CER 11.4 vs 21.6 / 11.9, Telugu
43.1 / 13.6 vs 65.0 / 18.8, CER 12.4 vs 15.2, inside 96.9 vs 82.9). The baseline's accuracy repeats exactly run to run
(30.3 / 16.3 / 51.9 twice); its timing does not. Timing of these runs is void: another job (Docker and a VM) loaded
the Mac from ~10:22 (load average 26 over 15 min); the clean run's Whisper step took 13.7 min vs 6.2. A-B-B-A timing
with load sampling follows (scratch speed3.sh). Real cost seen: SraVaani finishes ~20-35 s after the first decode
but slows it by ~50 s (2:34-2:40 vs ~1:40).
A-B-B-A timing, clean tuning file, load sampled (19 Dec 11:05-12:05): baseline 903 / 915 s, 494acfb 867 / 886 s, load
mean 3.9-4.8 in every run: ratio 0.96x (mean 877 vs 909 s). The new build skips repair decodes the baseline still runs.
DiarBench tuning: the new SraVaani gives word-identical output on 5 of 5 recordings checked (telugu_032, telugu_057,
hindi_047, hindi_076, hindi_088; 6,105 words). The settle fix, simulated by replaying each c64af0e decode sequence until
nothing is unsettled under the new rule: 17 of 43 recordings (all Telugu) stop after 3 decodes instead of 4-6; scores
Telugu strict / roman CER 40.27 / 34.76 (c64af0e 40.28 / 34.77), Hindi 39.56 / 35.03 (39.57 / 35.05). T2 verdicts carry over.
Final candidate: 494acfb. Next: H1 (third run on that file, stated) and H2 (DiarBench held-out, first and only run).

## H1 with the final candidate 494acfb (third run on that file, 19 Dec 12:15)

| variant | wall | regression test |
|---|---|---|
| clean | 821 s vs 774 s (1.06x; baseline ran cold) | PASS: WER 18.9 vs 31.3, Hindi 7.0 / CER 4.1 vs 15.2 / 7.5, Telugu 36.0 / 8.0 vs 54.6 / 14.2, CER 6.0 vs 10.8, inside 96.6 vs 91.4 |
| noisy | 824 s vs 877 s (0.94x) | FAIL: Hindi WER 20.7 vs 17.8 (bar 20.0), Hindi CER 10.7 vs 9.3, CER 12.4->11.5 vs 10.8; WER 28.3 vs 31.7, Telugu 39.2 vs 51.8, inside 95.1 vs 93.1 better |

Mechanism (read, not tuned): in noise SraVaani writes 488 of 1,414 words in Hindi clips (35%; 81 in Telugu letters),
via blocks that mix a Hindi and a Telugu clip; clean 266 (17 Telugu letters). Strict and roman tiers favour the
candidate on noisy Hindi too (strict CER 38.8 vs 58.4, roman 13.4 vs 14.7); the skeleton bar does not.
Routing share, tuning data only (rebuild): CS-FLEURS tuning clean 0.5 -> 0.8: WER 23.6 -> 28.8, Hindi 13.2 -> 14.4,
Telugu 39.6 -> 51.1, CER 8.8 -> 11.6 (fails); noisy: Hindi 18.9 -> 14.0, Telugu 43.1 -> 54.5. DiarBench tuning 0.5 vs
0.8: Telugu strict / roman CER 40.28 / 34.77 vs 40.26 / 34.88, Hindi identical. The share only matters on the
6-second Hindi/Telugu alternation of the CS-FLEURS file; real recordings route the same either way.

## Noise filter (19 Dec, his rule "We need to filter noise also"; tuning file T1, configurations past the cap of 12, all listed)

Candidates: MossFormer2 SE 48K (ClearerVoice, Apache-2.0; MLX port starkdmi/mossformer_se_mlx 20146bf, weights ccd0ded)
and DeepFilterNet3 (MIT/Apache, pip deepfilternet 0.5.6, own venv). Both take 25 min in ~45 s; speech over the noise floor
on the noisy file 17.7 dB -> 68.4 (MossFormer2) / 66.0 (DFN3). Base: run fresh2-494acfb-<variant> caches.

| # | setup | noisy WER all / hi / te | noisy CER all / hi / te | clean WER all / hi / te |
|---|---|---|---|---|
| D0 | 494acfb, no denoise | 28.4 / 18.9 / 43.1 | 12.4 / 11.4 / 13.6 | 23.6 / 13.2 / 39.6 |
| D1 | SraVaani on MossFormer2 (rebuild) | 27.6 / 17.4 / 43.3 | 11.8 / 10.9 / 12.8 | 25.3 / 14.0 / 42.6 |
| D2 | SraVaani on DFN3 (rebuild) | 28.9 / 17.8 / 45.9 | 12.7 / 11.2 / 14.5 | 26.1 / 17.8 / 38.8 |
| D3 | D1 + decode 2 on MossFormer2 (new decodes) | 29.7 / 19.9 / 44.7 | 12.1 / 11.2 / 13.2 | - |
| D4 | D1 + decode 3 on MossFormer2 | 27.3 / 16.3 / 44.2 | 11.4 / 9.9 / 13.0 | - |
| D5 | SraVaani on MossFormer2 + 0.3 x original (rebuild) | 27.6 / 17.1 / 43.6 | 11.6 / 10.3 / 13.0 | - |
| D6 | D4 with D5's SraVaani (rebuild) | 27.3 / 15.5 / 45.5 | 11.2 / 9.0 / 13.6 | - |
| D7 | decode 3 and SraVaani both on MossFormer2 + 0.3 x original | **26.9 / 16.8 / 42.3** | **10.8 / 9.2 / 12.6** | - |

Taken: D7 (only setup better than D0 on all six), and only when speech is under 20 dB over the noise floor
(audio.NOISY_DB): the copy cost words on clean audio (D1, D2). Decodes 1-2 stay on plain audio (D3 lost: Nemotron
handles noise itself; enhancer artifacts cost more). Inside-clip share 95.4 vs 96.9 (bar 90).
Gate on real speech: DiarBench tuning recordings 12.6-62.8 dB (median 28.6); 5 of 43 under 20 (hindi_054, 055, 058,
059, 062); the company recording that gives the room tone: 11.8.
T2-9 (19 Dec, DiarBench tuning, the 5 recordings under 20 dB): D7 setup (fresh SraVaani and decode 3 on the copy,
c64af0e caches for decodes 1-2) vs 494acfb-sim. Strict / roman CER: hindi_054 35.3 / 33.6 -> 33.5 / 31.8, hindi_055
41.5 / 37.6 -> 40.6 / 36.6, hindi_058 39.0 / 36.2 -> 39.1 / 36.6, hindi_059 49.7 / 46.3 -> 49.7 / 46.4, hindi_062
30.0 / 28.0 -> 29.9 / 27.9; pooled strict CER 40.28 -> 39.59, WER 44.23 -> 43.50, roman CER 37.33 -> 36.66. Two better,
three level, none worse. T2 configurations used: 9 of 12. Fresh held-out draw H1b built (eval-data/heldout2-csfleurs:
60 + 60 clips, seed 20261219, sentence ids unused by T1 and H1, 25.3 min, same room tone).
D8 (19 Dec, tuning file, rebuild only, dropped): per-stretch routing, i.e. in a routed block that also holds another
Indic script, SraVaani writes only its Telugu stretches (script_runs) and the best plain decode the rest. Clean WER
23.6 -> 26.9, Hindi 13.2 -> 18.3, CER 7.4 -> 13.9; noisy 28.4 -> 29.4; with the noise filter 26.9 -> 28.4. SraVaani's
Hindi inside mixed blocks beats the plain decode's on clean audio; cutting at script switches loses it.

## Fresh held-out H1b (19 Dec 14:15-15:45; first and only runs on eval-data/heldout2-csfleurs/long, frozen code)

| variant | build | wall | WER all / hi / te | CER all / hi / te | inside |
|---|---|---|---|---|---|
| clean | baseline-16dec | 997 s | 31.1 / 20.1 / 46.8 | 10.4 / 10.3 / 10.5 | 91.2 |
| clean | fadec02 (noise filter; off at 75.9 dB) | 1036 s (1.04x) | **21.6 / 12.5 / 34.8** | **7.8 / 6.2 / 9.5** | 95.1 |
| noisy | baseline-16dec | 1066 s | 36.3 / **23.6** / 54.7 | 12.9 / 12.4 / 13.5 | 90.9 |
| noisy | 494acfb (no filter) | 1128 s | 32.0 / 26.7 / 39.6 | 12.9 / 13.4 / 12.3 | 95.7 |
| noisy | fadec02 (filter on at 17.6 dB) | 1112 s (1.04x) | **30.7** / 25.4 / **38.3** | **11.5 / 11.9 / 11.1** | 95.5 |

Regression test: clean PASS. Noisy FAIL on one measure: Hindi skeleton WER 25.4 vs baseline 23.6 (the baseline itself is
over the caps here: Hindi WER 23.6 > 20.0, Hindi CER 12.4 > 11.7). Every other noisy measure better, Hindi CER included;
strict / roman Hindi CER 45.6 / 16.1 vs baseline 60.7 / 17.8. The noise filter improved all six noisy measures over
494acfb on these fresh clips (Hindi gap to baseline 3.1 -> 1.8). Peak 35.0-35.2 GB. Same cause as H1: SraVaani writes
470 of 1,534 words in Hindi clips (78 in Telugu letters) through blocks that hold a Hindi and a Telugu clip.

## New engines on DiarBench tuning (20 Dec, his "Pause, test first"; T2-10 to T2-12 use the last of the 12, T2-12b is past the cap)

Held-out H2 for fadec02 paused at 4/139 first. Scores: strict / roman CER, per-recording pooled (diarbench_run.py score).
Comparison point: fadec02-tune (the frozen candidate on T2) Telugu 40.27 / 34.76, Hindi 39.31 / 34.79.

| # | system | setup | Telugu strict / roman CER | Hindi strict / roman CER | notes |
|---|---|---|---|---|---|
| T2-10 | Bodhan indic-transcribe-core alone (MPS, bodhan-venv) | 30 s quiet-point windows, language per window among te/hi, mode "mixed" | 44.47 / 33.50 | 34.96 / 31.26 | vs c64af0e paired: Hindi strict CER -4.6 [-7.7, -2.0]; Telugu strict +4.2 [+0.6, +8.8] (English in Indic script), roman -1.3 [-3.9, +1.4]; 0.18x |
| T2-11 | IndicConformer 600M alone (CPU ONNX, RNNT) | 30 s windows, recording's own language given | 69.28 / 64.28 | 63.52 / 61.38 | collapses on long windows: on hindi_047's first 2 min 55 / 175 / 338 words at 30 / 15 / 8 s windows (RNNT; CTC at 4 s 352) vs Bodhan 465: out, its card itself recommends Bodhan |
| T2-12 | rebuild of the fadec02 caches (c64af0e; 494acfb-dn20 for the 5 noisy) + Bodhan's T2-10 words as an untimed writer of te,hi | retime lends Bodhan times (it gives none); its English in Indic script takes a decode's Latin spelling when the Latin word is in /usr/share/dict/words | 39.01 / 32.51 | 35.62 / 31.72 | better on all 8 measures vs fadec02-tune, 7 of 8 intervals exclude 0; but 10-15% of conversions were romanised Hindi/Telugu ('hain', 'agar', 'bahut', 'anta', 'andi') |
| T2-12b | as T2-12, bug fix of the English test (past the cap) | Latin word taken only when likelier English than the Indic word is Hindi (wordfreq Zipf); for Telugu (not in wordfreq) English Zipf >= 4.0, 'anna' excluded | 38.96 / 32.57 | 34.66 / 31.63 | vs fadec02-tune: Telugu strict CER -1.31 [-2.62, +0.11], WER -2.63 [-4.38, -0.62]; Hindi strict CER -4.66 [-7.90, -1.85], WER -6.11 [-9.81, -2.97]; roman CER -2.19 / -3.16 (intervals exclude 0); converted words now English only |

Rebuild check: without Bodhan the rebuild reproduces fadec02-tune word for word (telugu_029, hindi_047, hindi_054).
T2-12b beats every single engine run on both languages (Telugu strict CER: Bodhan alone 44.47, SraVaani alone 45.58;
Hindi: Bodhan alone 34.96). Contamination: Bodhan's card names no training sets; whether DiarBench audio overlaps is
unverified. H2 held-out judges the built version.

### Built version on the tuning file (T1), 20 Dec
Fresh runs of 1b9434b (Bodhan built in): Telugu skeleton WER 34.6 clean / 34.3 noisy (494acfb 39.6, fadec02 42.3) but
Hindi 15.8 / 21.1 (13.2 / 16.8): regression FAIL (noisy Hindi word 21.1, bar 20.0; clean Hindi letter 8.4 vs 8.3).
Cause, from rebuilds of those runs' cached decodes: Bodhan limited to Telugu blocks gave the same Hindi loss (15.7 /
21.1), so it was not Bodhan's Hindi. The file switches Hindi and Telugu clips every 6 s, so a 30 s block holds both,
and Bodhan (one language per window) wrote Hindi clips in Telugu letters. Fix 8bc5adb: an untimed writer also needs
the other engines to have written one Indic script (80%) in the block. Rebuild on the same decodes: clean all / Hindi /
Telugu WER 22.9 / 13.4 / 37.4, noisy 27.2 / 18.2 / 41.1, regression PASS against the frozen baseline. DiarBench tuning
simulation unchanged (Telugu strict CER 38.97, Hindi 34.66): its recordings hold one Indic language each.
Speed 1b9434b clean 1579 s vs baseline 1702 s (0.93x); peak 35.2 / 35.4 GB. Fresh runs of 8bc5adb then H2: chain.sh.

## Light profile (21 Dec, his rule "best that can do less RAM and CPU"; T2 configurations past the cap, all listed)

From cached engine outputs only (scratch light/sim_light.py; c64af0e / 494acfb-dn20 work folders + bodhan-w30), no model run.
Strict CER / WER, roman CER / WER, diarbench_run.py score.

| # | system | Telugu strict | Telugu roman | Hindi strict | Hindi roman |
|---|---|---|---|---|---|
| ref | full, bodhan-route-sim4 (Nemotron decodes + Whisper + SraVaani + Bodhan) | 38.97 / 54.84 | 32.58 / 53.78 | 34.66 / 36.39 | 31.63 / 35.86 |
| T2-13 | light-sb: SraVaani timed text (writes te) + Bodhan untimed writer (te,hi); no Nemotron, no Whisper | 38.60 / 55.04 | 31.98 / 53.90 | 34.58 / 36.32 | 31.48 / 35.80 |
| T2-14 | light-sbw: T2-13 + the cached Whisper second engine as witness and clock | 40.58 / 56.84 | 34.54 / 55.82 | 34.58 / 36.32 | 31.48 / 35.79 |

T2-13 is taken to the held-out look (rule in HANDOFF, fixed first). T2-14 is out: Whisper's clock hurts Telugu.

### Light profile on held-out H2 (21 Dec ~19:55; rule fixed first in HANDOFF c8e8975; second use of H2)

light-sb simulated from the 8bc5adb H2 runs' work/sravaani.json + work/bodhan.json (139 samples, 42 + 42 recordings) vs
8bc5adb itself, recording-level paired bootstrap, light minus full (scratch light/judge-light-h2.json):

| language | tier | full CER / WER | light CER / WER | CER diff [95%] | WER diff [95%] | rule (+0.3 / +0.5) |
|---|---|---|---|---|---|---|
| Telugu | strict | 40.13 / 54.70 | 38.41 / 53.51 | -1.72 [-2.61, -0.87] | -1.19 [-2.17, -0.18] | PASS, light better |
| Telugu | roman | 33.08 / 53.43 | 31.72 / 52.30 | -1.36 [-2.19, -0.65] | -1.14 [-2.12, -0.14] | |
| Hindi | strict | 33.18 / 34.16 | 34.04 / 34.72 | +0.86 [-0.28, +2.12] | +0.56 [-0.34, +1.47] | FAIL (not shown equal; interval holds 0) |
| Hindi | roman | 29.56 / 33.46 | 29.78 / 34.07 | +0.22 [-0.16, +0.65] | +0.61 [-0.17, +1.47] | |

Verdict by the fixed rule: light-sb is NOT accepted as a drop-in replacement (Hindi non-inferiority not shown).

### Light profile on the mixed tuning file T1 (from fresh6-8bc5adb caches; skeleton WER / CER, regression.py measures)

| variant | measure | full 8bc5adb | light-sb | bar |
|---|---|---|---|---|
| clean | all / Hindi / Telugu WER | 22.9 / 13.4 / 37.4 | 18.1 / 12.8 / 26.3 | 30.7 / 16.1 / 53.1 |
| clean | all / Hindi / Telugu CER | 8.7 / 7.4 / 10.1 | 7.6 / 7.0 / 8.2 | 11.1 / 9.7 / 12.6 |
| clean | words inside their clip | 95.5 | 99.8 | 90 |
| noisy | all / Hindi / Telugu WER | 27.9 / 18.2 / 42.7 | 26.1 / 21.5 / 33.1 | 37.1 / 20.0 / 63.3 |
| noisy | all / Hindi / Telugu CER | 12.8 / 9.8 / 16.1 | 11.6 / 11.6 / 11.6 | 15.2 / 11.7 / 18.9 |

Reading: without the 35 GB model Telugu is clearly better and clean Hindi the same; noisy Hindi is worse (T1 noisy Hindi
WER 21.5 vs 18.2, over the 20.0 bar). The 35 GB model earns its memory on noisy Hindi only.
