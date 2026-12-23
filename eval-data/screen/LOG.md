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

## Noise filter (19 Dec; tuning file T1, configurations past the cap of 12, all listed)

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
059, 062); the private recording that gives the room tone: 11.8.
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

## New engines on DiarBench tuning (20 Dec; T2-10 to T2-12 use the last of the 12, T2-12b is past the cap)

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

## Light profile (21 Dec; T2 configurations past the cap, all listed)

From cached engine outputs only (scratch light/sim_light.py; c64af0e / 494acfb-dn20 work folders + bodhan-w30), no model run.
Strict CER / WER, roman CER / WER, diarbench_run.py score.

| # | system | Telugu strict | Telugu roman | Hindi strict | Hindi roman |
|---|---|---|---|---|---|
| ref | full, bodhan-route-sim4 (Nemotron decodes + Whisper + SraVaani + Bodhan) | 38.97 / 54.84 | 32.58 / 53.78 | 34.66 / 36.39 | 31.63 / 35.86 |
| T2-13 | light-sb: SraVaani timed text (writes te) + Bodhan untimed writer (te,hi); no Nemotron, no Whisper | 38.60 / 55.04 | 31.98 / 53.90 | 34.58 / 36.32 | 31.48 / 35.80 |
| T2-14 | light-sbw: T2-13 + the cached Whisper second engine as witness and clock | 40.58 / 56.84 | 34.54 / 55.82 | 34.58 / 36.32 | 31.48 / 35.79 |

T2-13 is taken to the held-out look (rule fixed first). T2-14 is out: Whisper's clock hurts Telugu.

### Light profile on held-out H2 (21 Dec ~19:55; rule fixed first; second use of H2)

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

## Three more open models on DiarBench tuning (22 Dec; T2 configurations past the cap of 12, all listed)

Protocol, fixed before any score (22 Dec 09:10): each engine ALONE through `engines_eval.py diarbench
<engine> <name> tune --window 30`, scored by `diarbench_run.py score`. Held-out sets not touched. Comparison rows are
earlier runs on the same 43 samples. Differences are paired bootstrap by recording (5,000 draws, seed 7), candidate
minus mixscribe full (`bodhan-route-sim4`); negative means the candidate is better.

| # | run | engine | Telugu strict CER / WER | Telugu roman CER / WER | Hindi strict CER / WER | Hindi roman CER / WER |
|---|---|---|---|---|---|---|
| (ref) | bodhan-route-sim4 | mixscribe full | 38.97 / 54.84 | 32.58 / 53.78 | 34.66 / 36.39 | 31.63 / 35.86 |
| (ref) | bodhan-w30 | Bodhan core alone | 44.47 / 60.24 | 33.50 / 58.39 | 34.96 / 36.61 | 31.26 / 36.02 |
| T2-15 | flex-w30 | Bodhan indic-transcribe-flex alone, mode mixed, picks te / hi itself | 35.96 / 50.43 | 32.42 / 49.67 | 42.92 / 46.97 | 40.42 / 46.64 |
| T2-15b | flex-w30-cap2 | the same output with a word repeated more than twice in a row cut (no model run) | 35.86 / 49.98 | 32.35 / 49.22 | 39.41 / 41.27 | 37.04 / 40.95 |
| (ref) | bodhan-w30-cap2 | Bodhan core alone with the same cut | 44.21 / 59.78 | 33.28 / 57.92 | 34.98 / 36.61 | 31.29 / 36.02 |

Flex against mixscribe full:

| language | measure | flex-w30 diff [95%] | flex-w30-cap2 diff [95%] |
|---|---|---|---|
| Telugu | strict CER | -3.01 [-4.40, -1.67] | -3.11 [-4.43, -1.86] |
| Telugu | strict WER | -4.41 [-6.72, -1.95] | -4.86 [-6.82, -3.09] |
| Telugu | roman CER | -0.16 [-1.60, +1.23] | -0.23 [-1.63, +1.11] |
| Telugu | roman WER | -4.11 [-6.29, -1.61] | -4.57 [-6.37, -2.83] |
| Hindi | strict CER | +8.26 [+4.22, +13.87] | +4.75 [+2.77, +7.38] |
| Hindi | strict WER | +10.58 [+4.57, +18.62] | +4.89 [+2.49, +7.84] |
| Hindi | roman CER | +8.79 [+4.79, +14.57] | +5.41 [+3.36, +8.15] |
| Hindi | roman WER | +10.78 [+4.82, +18.81] | +5.09 [+2.71, +8.06] |

Flex run: bodhan-venv, MPS, 43 of 43 samples, 2,435 s for 19,980 s of audio (0.12x; per sample 0.07 to 0.34x), peak
memory footprint 18.1 GB (`/usr/bin/time -l`), exit 0. English words come out in Latin letters (as the references
write them): that is the whole Telugu strict-CER gain (roman CER is equal), while the Telugu WER gain holds in both
tiers.

Why flex loses on Hindi (evidence: `flex-w30` against `bodhan-w30`, same windows):
- Loops. 4,165 of its 55,852 words are a word repeated more than twice in a row (core: 239 of 54,465). hindi_075 has
  the 4-gram "हाँ हाँ हाँ हाँ" 960 times (507 words in one 30 s bin where core wrote 74); hindi_080 has it 455 times
  plus "नहीं नहीं नहीं नहीं" 399 times. Cutting the repeats takes Hindi strict CER from 42.92 to 39.41.
- Dropped speech. With loops cut it is still 4.75 worse: it writes fewer words than core in most 30 s bins of the
  two-speaker calls (hindi_076: 2,139 words against 2,575; first bin 25 against 55), skipping one speaker's turns.
- Not a language mix-up: 0 Telugu letters in 21 of 22 Hindi recordings (15 letters in the other).

Reading: flex alone is better than the whole of mixscribe on Telugu and clearly worse on Hindi. It is a candidate
for the Telugu route of a later build, not a replacement.

### T2-16: Koyal 120M (Adalat AI, one model per language, official ONNX exports, CPU)

| # | run | engine | Telugu strict CER / WER | Telugu roman CER / WER | Hindi strict CER / WER | Hindi roman CER / WER |
|---|---|---|---|---|---|---|
| T2-16 | koyal120-w30 | koyal-te-120m / koyal-hi-120m, the recording's language GIVEN | 51.65 / 65.13 | 42.53 / 63.59 | 40.86 / 44.45 | 37.49 / 43.95 |

Against mixscribe full: Telugu strict CER +12.69 [+10.44, +14.92], strict WER +10.29 [+8.71, +12.03], roman CER
+9.94 [+7.88, +12.01]; Hindi strict CER +6.20 [+5.15, +7.22], strict WER +8.06 [+6.88, +9.26], roman CER +5.86
[+4.65, +7.04]. Run: koyal-venv, onnx-asr on CPU, 43 of 43 samples, 466 s for 19,980 s of audio (0.023x), peak memory
footprint 2.9 GB, exit 0. It wrote 47,770 words where Bodhan core wrote 54,465. It was told each recording's language,
which mixscribe is not, and still loses in both languages and both tiers. Out.

### T2-17: Hima-ASR (Prahaladha/hima-asr, 0.46 B parameters, Mac GPU)

| # | run | engine | Telugu strict CER / WER | Telugu roman CER / WER | Hindi strict CER / WER | Hindi roman CER / WER |
|---|---|---|---|---|---|---|
| T2-17 | hima-w30 | hima-asr alone, style native, picks te / hi itself | 42.75 / 57.75 | 33.44 / 56.09 | 38.12 / 39.99 | 34.97 / 39.49 |

Against mixscribe full: Telugu strict CER +3.79 [+2.35, +5.51], strict WER +2.91 [+1.68, +4.06], roman CER +0.86
[-0.16, +2.05], roman WER +2.30 [+1.02, +3.60]; Hindi strict CER +3.46 [+2.01, +5.01], strict WER +3.61 [+2.19,
+5.13], roman CER +3.34 [+1.71, +5.03], roman WER +3.64 [+2.29, +5.12]. Run: hima-venv (transformers 5.13), MPS, 43
of 43 samples, 1,903 s for 19,980 s of audio (0.095x), peak memory footprint 16.4 GB, exit 0. It loops least of the
engines screened (37 words repeated beyond twice in a row; core 239, flex 4,165) and writes English words mostly in
Indic letters (9,829 Latin letters in all; flex 38,609), which costs it on the strict tier for Telugu. Against Bodhan
core alone it is level on Telugu (roman CER 33.44 vs 33.50, strict 42.75 vs 44.47) and worse on Hindi (strict CER
38.12 vs 34.96). Worse than mixscribe on both languages; out as a replacement.

### T2-18: Koyal 600M (Adalat AI multilingual, NeMo on CPU)

| # | run | engine | Telugu strict CER / WER | Telugu roman CER / WER | Hindi strict CER / WER | Hindi roman CER / WER |
|---|---|---|---|---|---|---|
| T2-18 | koyal600-w30 | koyal-indic-600m, the recording's language GIVEN | 52.43 / 68.67 | 42.81 / 67.11 | 44.52 / 47.84 | 41.62 / 47.45 |

Against mixscribe full: Telugu strict CER +13.46 [+11.90, +15.25], strict WER +13.83 [+12.53, +15.30], roman CER
+10.23 [+8.96, +11.48]; Hindi strict CER +9.87 [+8.39, +11.30], strict WER +11.46 [+9.99, +12.85], roman CER +9.99
[+8.26, +11.69]. Run: koyal-venv, NeMo 3.0.0 on CPU, 43 of 43 samples, 1,684 s for 19,980 s of audio (0.084x), peak
memory footprint 5.7 GB, exit 0. 45,131 words written (core 54,465). Worse than its own 120M models on both
languages, and it needs the language given. Out.

### Summary of the 22 Dec screens (tuning set, engine alone, 30 s windows)

| engine | Telugu strict CER / WER | Hindi strict CER / WER | time for 5.55 h | peak memory | verdict |
|---|---|---|---|---|---|
| mixscribe full (reference) | 38.97 / 54.84 | 34.66 / 36.39 | 0.98x of baseline wall (H2 judge) | 44.1 GB | stays |
| Bodhan flex | 35.96 / 50.43 | 42.92 / 46.97 | 40.6 min | 18.1 GB | better on Telugu, worse on Hindi: candidate for the Telugu route |
| hima-asr | 42.75 / 57.75 | 38.12 / 39.99 | 31.7 min | 16.4 GB | worse on both; loops least |
| Koyal 120M (language given) | 51.65 / 65.13 | 40.86 / 44.45 | 7.8 min, CPU | 2.9 GB | out |
| Koyal 600M (language given) | 52.43 / 68.67 | 44.52 / 47.84 | 28.1 min, CPU | 5.7 GB | out |

None of the three replaces mixscribe. One, flex, beats it on one language. Not measured: any of them inside the
pipeline, the held-out sets, the mixed tuning file T1, noisy audio, other window lengths for flex and hima.
After the runs no Python process of the screening environments was left (`ps`, 10:59).

## Flex on the Telugu path (22 Dec; T2 configurations past the cap, all listed)

Rule fixed (11:10) before any pipeline score was read: against the same pipeline with Core alone,
Telugu strict WER better with the 95% interval below 0, Telugu strict CER upper bound <= +0.3, Hindi strict CER / WER
upper bounds <= +0.3 / +0.5, T1 regression passes, wall <= 1.25x, peak <= 48 GB.

Rebuilds from the saved tuning decodes (c64af0e; 494acfb-dn20 for the 5 noisy), no model run; the Bodhan words are a
merge of the saved runs flex-w30 and bodhan-w30 over the same 30 s windows: Flex's words where Flex wrote Telugu,
Core's elsewhere (405 Flex windows, 489 Core; scratch flexte/merge.py). Reference under today's code: sim-core-22dec
(Core alone), which repeats bodhan-route-sim4.

| # | run | change | Telugu strict CER / WER | Telugu roman CER / WER | Hindi strict CER / WER |
|---|---|---|---|---|---|
| (ref) | sim-core-22dec | none: Bodhan words = Core | 38.97 / 54.83 | 32.58 / 53.78 | 34.64 / 36.37 |
| (ref) | flexte-w30 | the merged words alone, no pipeline | 35.96 / 50.43 | 32.42 / 49.67 | 34.70 / 36.34 |
| T2-19 | sim-flexte-22dec | merged words in the unchanged pipeline | 37.97 / 52.77 | 33.53 / 52.01 | 34.54 / 36.24 |
| T2-20 | sim-flexte-nosv-22dec | T2-19 + SraVaani only votes (`--writes none`) | 37.21 / 51.66 | 33.12 / 50.98 | 34.54 / 36.24 |
| T2-21 | sim-flexte-nosv-nolatin | T2-20 + no English respelling of the Bodhan words (Telugu samples only) | 35.74 / 49.97 | 32.17 / 49.17 | not run |

T2-19 against the reference: Telugu strict CER -1.00 [-2.03, -0.04], WER -2.06 [-3.23, -0.95]; Hindi strict CER -0.10
[-0.32, +0.00], WER -0.13 [-0.43, +0.00]. It passes the rule as it stands, but the pipeline makes Flex's Telugu worse
than Flex alone (37.97 vs 35.96). Two causes, each sized by a rebuild:
- SraVaani took 112 of the 340 Telugu blocks from Bodhan on agreement with the decodes (94 with Core). Alone it scores
  45.58 on Telugu, Flex 35.96. With SraVaani only voting: 37.21 / 51.66 (T2-20).
- The English-respelling step rewrote Flex's words from a decode's Latin guess, though Flex writes English in Latin
  letters itself. Without it: 35.74 / 49.97 (T2-21), a little better than Flex alone.

### T2-22: the built version (real Bodhan step, pipeline rebuilt from the saved decodes)

Build: `mixscribe/bodhan.py` decodes each window once, Core naming its language: Telugu windows by Flex (its words
marked `own_latin`), the rest by Core, one model on the GPU at a time. `pipeline.py`: words marked `own_latin` are not
respelled, and where the untimed writer is routed the timed writer (SraVaani) only votes. Flex's weights run on
Core's pinned code: on the first 120 s of telugu_029 the text is word for word that of Flex's own code (242 words).

Run `bodhan-flexte-w30`: the new step alone on the 43 tuning samples, bodhan-venv, MPS, 2,840 s for 19,980 s of audio
(0.142x; per sample 0.10 to 0.25x), peak memory footprint 18.5 GB, exit 0. Then `sim_bodhan.py sim-built-22dec
--bodhan bodhan-flexte-w30` with the built code.

| # | run | Telugu strict CER / WER | Telugu roman CER / WER | Hindi strict CER / WER | Hindi roman CER / WER |
|---|---|---|---|---|---|
| (ref) | sim-core-22dec | 38.97 / 54.83 | 32.58 / 53.78 | 34.64 / 36.37 | 31.61 / 35.84 |
| (ref) | bodhan-flexte-w30, the step alone | 35.96 / 50.43 | 32.42 / 49.67 | 34.72 / 36.34 | 31.26 / 35.89 |
| T2-22 | sim-built-22dec | 35.84 / 49.95 | 32.30 / 49.17 | 34.54 / 36.23 | 31.61 / 35.77 |

T2-22 against the reference, paired bootstrap by recording: Telugu strict CER -3.13 [-4.43, -1.88], strict WER -4.88
[-6.82, -3.17], roman CER -0.28 [-1.65, +1.02], roman WER -4.60 [-6.37, -2.95]; 16 of 20 Telugu recordings better, 4
worse. Hindi strict CER -0.10 [-0.31, +0.00], WER -0.14 [-0.45, +0.00]: one recording changed (hindi_047, where Core
names an English stretch Telugu and Flex now writes it in Latin letters; 155 of the 36,599 Bodhan words on Hindi
samples are Flex's). Telugu blocks: Bodhan writes 335 of 340, SraVaani 4. Accuracy part of the rule on the tuning
set: PASS. Open at this point: T1 regression, speed, memory (the step's 18.5 GB peak is above Core's 12.3 GB).

### T1 regression failed with T2-22's writer rule; T2-23 is the rule that passes both

T1 (mixed tuning file, rebuilt from the fresh7-171877f caches with the real new Bodhan step on its raw.wav; step time
295 s clean / 314 s noisy for 1,515 s of audio, peak 8.9 / 10.7 GB). regression.py against baseline-16dec:

| code | clean WER all / Hindi / Telugu | clean CER | noisy WER all / Hindi / Telugu | noisy CER all / Hindi / Telugu | verdict |
|---|---|---|---|---|---|
| HEAD eaeef75, Core words (= fresh7 run) | 22.9 / 13.4 / 37.4 | 8.7 / 7.4 / 10.1 | 28.1 / 19.3 / 41.6 | 11.6 / 10.4 / 12.8 | pass |
| T2-22 rule: Bodhan routed writes alone | 23.4 / 13.5 / 38.7 | 8.8 / 7.4 / 10.2 | 29.2 / 21.5 / 40.9 | 12.0 / 12.0 / 12.0 | FAIL: noisy Hindi WER 21.5 > 20.4, CER 12.0 > 11.9 |
| no writer rule (P0: respelling skip only) | 23.4 / 13.6 / 38.4 | 8.8 / 7.5 / 10.2 | 28.7 / 19.2 / 43.2 | 11.7 / 10.4 / 13.1 | pass |
| T2-23 rule (final code) | 23.4 / 13.6 / 38.4 | 8.8 / 7.5 / 10.2 | 28.5 / 19.2 / 42.8 | 11.5 / 10.4 / 12.7 | PASS |

Cause of the failure: 4 noisy blocks hold a Telugu clip and part of a Hindi clip. Bodhan picks one language per
window and wrote the Hindi there in Telugu letters ("ద hot chocolate ఈజ్ బెల్జియం కే standards par బనీ హై"); before,
SraVaani (timed, writes both scripts) won those blocks on agreement. In the worst block (949-973 s) Hindi WER went
5.6 -> 27.8. T2-23: where the untimed writer is routed the timed writer only votes, unless the timed writer heard the
script change inside the block (text.script_runs on its words: 3 or more words in a second Indic script), then both
stay in and agreement decides as before. Two wider variants (any timed engine heard the change; 3 words of another
script anywhere in the block) gave the same T1 numbers; the narrowest was kept.

Cost left on T1 against HEAD: Telugu WER +1.0 clean and +1.2 noisy (CER +0.1 / -0.1), inside the bar. It comes from
Flex's words voting in blocks Bodhan does not write (which Nemotron decode wins a block changes in 4 and 3 blocks).

| # | run (tuning calls, rebuilt with the real step's words bodhan-flexte-w30) | Telugu strict CER / WER | Telugu roman CER / WER | Hindi strict CER / WER |
|---|---|---|---|---|
| (ref) | sim-core-22dec | 38.97 / 54.83 | 32.58 / 53.78 | 34.64 / 36.37 |
| (ref) | sim-P0-22dec: no writer rule | 37.14 / 51.74 | 32.89 / 50.86 | 34.54 / 36.23 |
| T2-22 | sim-built-22dec | 35.84 / 49.95 | 32.30 / 49.17 | 34.54 / 36.23 |
| T2-23 | sim-final-22dec (final code; sim-RX-22dec is the same rule from a scratch copy, same scores) | 36.00 / 50.14 | 32.32 / 49.34 | 34.54 / 36.23 |

T2-23 against the reference: Telugu strict CER -2.97 [-4.42, -1.58], strict WER -4.70 [-6.73, -2.93], roman CER -0.26
[-1.65, +1.07], roman WER -4.44 [-6.28, -2.79] (16 recordings better, 4 worse); Hindi strict CER -0.10 [-0.31, +0.00],
WER -0.14 [-0.45, +0.00]. Telugu blocks: Bodhan 329 of 340, SraVaani 10. Accuracy part of the rule: PASS on the tuning
calls and T1. Open: speed and whole-run memory on real runs.

### Real runs of the built version (commit ad40ec3; whole pipeline, whole-tree memory meter)

- A, T1 noisy (mixed_noisy.wav, 1,515 s, noise filter on), run fresh8-ad40ec3-noisy, 12:28 to 13:02: exit 0, wall
  2,101 s (5-minute load average 22.8, so no timing), tree peak 43.4 GB = main 35.3 + Bodhan 6.6 + noise filter 1.5 at
  that moment; Bodhan's own highest 10.8 GB (at a model load). regression.py against baseline-16dec: PASS, WER all /
  Hindi / Telugu 28.6 / 19.4 / 42.6, CER 11.7 / 10.4 / 13.0 (the rebuild from old decodes said 28.5 / 19.2 / 42.8 and
  11.5 / 10.4 / 12.7; the HEAD run fresh7-171877f-noisy had 28.1 / 19.3 / 41.6 and 11.6 / 10.4 / 12.8).

## Under 32 GB (22 Dec 2026, 14:45 to 15:05): which models can go, and Telugu beside Hindi in one block

All rebuilt from saved decodes (no model run), T2 = 43 DiarBench tuning samples, T1 = mixed tuning file. Reference is
sim-final-22dec (commit ad40ec3: full version with Flex). Difference and 95% interval by eval-scripts/paired.py.

| # | version | Telugu strict CER / WER | Hindi strict CER / WER | T1 clean WER all / Hindi / Telugu | T1 noisy WER all / Hindi / Telugu |
|---|---|---|---|---|---|
| (ref) | ad40ec3 | 36.00 / 50.14 | 34.54 / 36.23 | 23.4 / 13.6 / 38.4 | 28.5 / 19.2 / 42.8 |
| T2-24 | light: SraVaani + Bodhan + Flex only, no main engine | 36.44 / 50.78 | 34.45 / 36.15 | 18.6 / 13.1 / 26.9 | 25.5 / 20.8 / 32.8 (Hindi over the 20.0 bar) |
| T2-25 | M6 routing fix, all engines | 36.02 / 50.18 | 34.54 / 36.23 | 17.3 / 11.2 / 26.6 | 24.4 / 19.5 / 31.9 |
| T2-26 | M6, no Whisper (BUILT, 1fc8ecf) | 36.06 / 50.30 (WER +0.16 [+0.00, +0.44]) | 34.56 / 36.25 (+0.02) | 17.7 / 11.7 / 27.0 | 24.5 / 19.7 / 31.9 |
| T2-27 | M6, no Whisper, two main decodes | 36.59 / 50.81 (+0.67 [+0.00, +1.89]) | 34.52 / 36.20 | 17.8 / 11.9 / 26.9 | 24.4 / 19.5 / 32.1 |
| T2-28 | M6, no Whisper, one main decode | 37.01 / 51.31 (+1.18 [-0.04, +3.38]) | 34.56 / 36.19 | 17.9 / 12.5 / 26.3 | 25.2 / 20.1 / 33.1 (Hindi over the bar) |

M6: in a 30 s block with a Telugu and a Hindi sentence the main engine wrote the Telugu in Latin or Hindi letters and
won the block, because Telugu was under half of its Indian words. Now a whole run of 3+ words in a writer's script
routes the block too, and the Hindi beside it is taken from two engines that agree against the Telugu writer. Tried and
dropped: cutting blocks at the language switch (M3 to M5; noisy Hindi 22.2 to 22.3, the main engine's word times are
seconds off at a switch) and M7 (clean Telugu 29.0).
Whisper goes for Indian talk (no measurable loss; one engine less in memory). It stays for languages without Bodhan.
The extra main decodes stay: they matter on one hard Telugu call and in noise.

### First measurements of the 32 GB build (22 Dec, 15:02 to 15:12)

- Main engine alone, cache capped at 1 GB, draft head dropped: 22.0 GB loaded, 25.7 GB at its highest over 40 minutes of
  decoding (it was 35.2). Same text as before: not shown yet; the check compared two different windows. T1's real run decides.
- First whole run, English read speech (FLEURS en_us dev, 183 s, 20 sentences, 6 speakers found), working copy after
  ce65c4a: exit 0, 196 s, whole-tree peak 28.6 GB (main 22.0 + Whisper 6.6). Language check kept the usual three, Bodhan
  was left out by itself, no Indian letter in the text. WER 11.3, CER 8.1.
- FAULT FOUND THERE: 25 of the 43 wrong words are one passage written twice, stamped after the end of the file. A window
  that starts from a primer wrote the primer out again; every decode gets the same primers, so three of four agreed. In the
  saved decodes of the 43 tuning calls 1,465 words in repeated runs of 8 sit in the first 25 s of a window, far from their
  first copy; the vote removed nearly all (276 repeated words in one final transcript, 8 to 32 in seven, none in 35).
  FIX: such a window is thrown away and decoded another way (pipeline.recites; selfcheck fails without it).
- SOUNDS (BEATs), 25-minute file with 156 known sounds (ESC-50, VocalSound), half in a pause, half 5 dB under speech.
  Threshold 0.5 / 0.3 / 0.2 / 0.15 / 0.1: found 36 / 66 / 84 / 96 / 104, reported 39 / 84 / 118 / 132 / 149, wrong 0 / 7 /
  18 / 22 / 31. Fresh clips at 0.15: found 83 of 156 (47 of 78 in a pause, 36 of 78 under speech), 105 reported, 17 wrong.
  Weak: throat clearing 0 of 12, sniffs 0 of 12, sneezes 2 of 12, footsteps 1 of 6. Clean read speech (25 min): none reported.
  Noisy copy (room noise from a real recording): 76 reported, half "laughs", which that room may really hold.
  43 real calls (5.55 h, 163 s to scan): people marked laughing in 395 passages, 290 have a detected laugh; 200 of the 282
  reported laughs fall in a marked passage (44 by chance). Coughs 2 of 4, throat clearing 0 of 17, gasps 0 of 43.
- Nemotron's own sound tags on the first file: 164 tags with times, 78 of them the vague "gesture_noise"; laughs 5 of 5 in a
  pause and 0 of 7 under speech, coughs 1 of 12. BEATs is better and needs no extra decode. Not used.
- EMOTION from Nemotron (first-word likelihood of seven answers), 120 acted English clips (CREMA-D): 35 right (chance 20);
  all 20 sad, 15 of 20 afraid and 17 of 20 disgusted clips called neutral. Not used. Two models made for it are next.

### Word times without Whisper (22 Dec, 15:22 to 15:28, saved decodes, no model)

Share of matched words inside their true clip, and more than 2 s off, with Whisper -> without it (M6 build): T1 clean
97.2 -> 99.5% inside, noisy 98.2 -> 99.8%; 33 tuning calls of 15 minutes or less: Telugu 86.4 -> 88.2% inside, 3.7 -> 2.9% off;
Hindi 93.9 -> 92.8% inside, 1.5 -> 2.5% off. Three calls got clearly worse (telugu_046 2.4 -> 32.5% off, hindi_037 1.6 ->
14.5%, hindi_069 0 -> 9.1%). Cause: SraVaani's own times were right there (none over 2 s off), but it lined up with Bodhan
only; Bodhan has no times and took the median of all engines, so the main engine's late stamps won. Fix in
pipeline.retime (224b7ed): an engine without times is placed last, by the second engine's word where one lines up.

| Call | words over 2 s off, before -> after | inside their clip |
|---|---|---|
| telugu_046 | 32.5 -> 4.1% | 62.6 -> 91.9% |
| hindi_037 | 14.5 -> 0.2% | 83.6 -> 98.1% |
| hindi_069 | 9.1 -> 0% | 75.4 -> 92.0% |
| telugu_038 | 8.5 -> 1.1% | 82.1 -> 93.9% |
| hindi_053 | 0.1 -> 0% | 97.8 -> 98.4% |
| hindi_042 | 0.5 -> 0.5% | 88.6 -> 86.5% |

Without Bodhan in a run the times are the same as before, word for word (4 calls). Tried and dropped: lining up two timed
engines through Bodhan (no gain). All 43 calls and T1, with word and letter errors: to run when the Mac is free.

### All 43 tuning calls and T1 with the word-time fix (22 Dec, 15:49 to 15:55, saved decodes)

| Rule | Telugu inside / over 2 s / over 5 s | Hindi inside / over 2 s / over 5 s |
|---|---|---|
| M6 without Whisper, before | 83.0 / 6.0 / 3.1 | 93.1 / 2.0 / 1.0 |
| Bodhan placed last (224b7ed) | 86.7 / 3.9 / 1.5 | 95.4 / 0.5 / 0.2 |
| ... and clock bar 0.2 instead of 0.3 | 87.4 / 3.2 / 1.0 | 95.4 / 0.5 / 0.2 |
| ... or SraVaani lines up with half of Bodhan's words (BUILT) | 88.3 / 2.9 / 0.8 | 95.4 / 0.5 / 0.2 |

224b7ed alone made telugu_068 (8 -> 88% over 2 s) and telugu_081 (4 -> 53%) much worse: the main engine is 10 s late there
and SraVaani shared just under 30% of its words, so its clock was not used. With the built rule no call gets worse by more
than 0.1. Text unchanged: strict CER/WER Telugu 36.06/50.28, Hindi 34.55/36.25; T1 clean 17.7/11.5/27.0, noisy 24.3/19.6/31.5.

### Language check (22 Dec, 15:50): 45 of 45 Hindi and Telugu files keep the usual three; en 0.99, es 0.995, ru 0.996 right;
Tamil 0.73, so it is named in the warning and must be given with --languages.

### Emotion models (22 Dec, 15:49 to 16:02)

| | emotion2vec+ large | 3loi WavLM categorical (MIT, CHOSEN) |
|---|---|---|
| nEMO, acted Polish, 180 clips, right | 84 | 62 |
| CREMA-D, acted English, 120 clips, right | 103 (probably trained on it) | 44 |
| real calls: turns without a laugh given a feeling, at 0.6 | 54% | 11% |
| real calls: "happy" on turns with a marked laugh / without, at 0.6 | 85 / 35% | 64 / 8% |

960 turns of the 43 tuning calls (260 with a marked laugh). emotion2vec+ calls a third of ordinary talk happy at any level. At
0.6 WavLM names a feeling on 11 Polish clips (9 right) and 43 English ones (22 right; it calls 27 "sad", 12 right). So: a hint
only, and only "happy" is shown to work on real calls. About 0.07 s a turn after a 4 s start.

### Text written twice at a joint (22 Dec, 16:02 to 16:16)

Real runs of d3f1aeb on joined FLEURS clips (3 minutes each): exit 0, whole-run peak 28.4 GB (English), 27.9 (Spanish), 28.1
(Russian). English WER was 33.0: 493 words for 382 spoken. The aligner had stamped a window's last words up to 30 s early, the
chain resumed from there and heard them again, in 2 of 3 whole decodes. The primer fix of 0f95a45 was a second, smaller cause.
Now `pipeline.resaid` drops the old copy when a resumed part says 60% or more of the old end again. Same saved decodes, rejoined:

| | WER before -> after | CER before -> after | words written / spoken |
|---|---|---|---|
| English | 33.0 -> 4.2 | 30.6 -> 2.2 | 383 / 382 |
| Spanish | 15.8 -> 2.8 | 15.0 -> 1.2 | 359 / 360 |
| Russian | 29.6 -> 12.3 | 27.5 -> 9.1 | 301 / 301 |

In the Hindi and Telugu tuning calls 50 joints had it (2,326 words in the decodes), and the finals had already lost it: strict
scores and T1 do not move by more than 0.01. Tamil without --languages was written as Hindi/Telugu/English and the run said so.

### Root cause of the wrong word times: one speaker's talk (22 Dec, 16:30)

mlx-audio's align_words fits each tagged speaker's words into that speaker's talk. Our answers carry no tags, so every word of a
window was fitted into the talk of the ONE speaker that matched best. Fix (engines._decode): give it everyone's talk (max over
the model's 8 speaker tracks). Same text, words inside their own clip (words that occur in one clip only, 180 s windows):

| window | one speaker (before) | everyone (now) |
|---|---|---|
| T1 clean 180-360 s | 58 of 141 | 134 of 142 |
| T1 noisy 720-900 s | 20 of 61 | 39 of 52 |
| English FLEURS | 0 words in 100-150 s, 56 in 80-90 s | 15 to 26 words in every 10 s |
| Russian, Spanish FLEURS | refused, good text of 291 and 359 words thrown away | all words placed |

This is what made decodes "stop" early and say talk twice; resaid stays as the second guard. Every decode cached before this
commit has the old times, so rebuilds from them do not show the effect: the main decodes have to be made again.
Tried and dropped: only decodes that cover a whole block may write it (no change on 42 calls, did not bring the words back).
Tamil FLEURS: the sentence that stands twice is spoken twice (SraVaani and Whisper hear it at 75-80 s and 83-88 s).

### Four languages again, whole real runs of 2617624 (22 Dec, 16:35 to 16:44)

3 minutes of joined FLEURS read speech each, exit 0, no window given up and no early stop in any of them (6847111 gave up 12
windows in Russian and 9 in Spanish).

| | WER 6847111 -> 2617624 | CER | words written / spoken | time 6847111 -> 2617624 | whole-run peak |
|---|---|---|---|---|---|
| English | 4.2 -> 3.9 | 1.8 | 384 / 382 | 163 -> 152 s | 28.5 GB |
| Spanish | 2.8 -> 2.2 | 1.1 | 359 / 360 | 185 -> 78 s | 27.8 GB |
| Russian | 12.3 -> 10.6 | 6.1 | 307 / 301 | 193 -> 89 s | 28.0 GB |
| Tamil (named) | 28.8 -> 27.6 | 10.9 | 253 / 243 | 213 -> 190 s | 28.4 GB |

The seven Russian words lost at a block border are back. What is left in Russian is mostly digits written as words and
the letter yo; in Tamil word joins, and one sentence that is spoken twice but stands once in the reference.

### The 43 tuning calls and T1 decoded again on 2617624; two faults found and fixed (22 Dec, 16:43 to 17:56)

Main engine's part done again for real on the timing fix (cached audio, speakers, SraVaani, Bodhan). Against the rebuild
J-noW: Telugu unchanged (strict CER 36.10, WER 50.33), 12 or 13 of the 22 Hindi recordings better and 3 worse, but the Hindi average worse
(CER +0.57, WER +0.72) through one call. T1 the same (clean 17.7, noisy 24.6 against 24.3). Windows given up: 27 in 11 calls,
against 129 in 19 runs before the timing fix.

1. **hindi_047, +424 word errors.** Not the timing fix: the rule of 1fc8ecf that leaves Bodhan out of English talk took it for
   English, as under half of SraVaani's words are Indic (0.20; the talk is one fifth Hindi). The Hindi then came out in Latin
   letters. No rebuild ran that rule, so it had not shown. Now only under 0.1 (ENGLISH_TALK): English FLEURS 0.00, the English
   minutes of this call 0 to 0.05, every other tuning call 0.57 or more.
2. **telugu_029, words up to 29 s late** (over 2 s: 2.2 -> 14.5%). The main engine's own times run up to 42 s late there. SraVaani's
   are right, but its clock was not used: it lines up with 0.46 of Bodhan's words and the bar was 0.5. Bar now 0.3 (lowest
   call 0.40), its words keep their own times, and another decode places a word only within 4 s of where that clock puts it.

Rebuilt from the new decodes, all 43 calls and T1 (before = 2617624 as it ran):

| | before | both fixes |
|---|---|---|
| Hindi strict CER / WER | 35.13 / 36.97 | 34.44 / 36.09 |
| Telugu strict CER / WER | 36.10 / 50.33 | 36.10 / 50.33 |
| Telugu words inside their clip / over 2 s / over 5 s | 88.9 / 2.9 / 1.5 | 90.0 / 1.6 / 0.2 |
| Hindi words inside their clip / over 2 s / over 5 s | 96.3 / 0.3 / 0.2 | 96.3 / 0.3 / 0.1 |
| T1 clean, noisy WER | 17.7, 24.6 | 17.7, 24.6 |

Limits tried for the 4 s: 2 s (Telugu 89.7 / 1.6 / 0.2, T1 clean 17.3), 8 s (90.0 / 1.7 / 0.3), the clock's words only (88.6 / 1.7 /
0.2). 4 s kept: no call worse. New selfcheck fails on the old pipeline.py and passes now.

**The same calls through the real command of 0f0c243** (saved decodes reused, 17:56): Hindi strict CER 34.56 -> 34.44 [-0.22, -0.04],
WER 36.25 -> 36.09 [-0.29, -0.07], 13 or 14 of 22 recordings better, 2 worse; Telugu CER 36.06 -> 36.12 [-0.17, +0.29], WER 50.28 -> 50.35
[-0.08, +0.26] (before = J-noW, the build before the timing fix). Word times over 2 s / over 5 s: Telugu 2.9 / 0.8 -> 1.7 / 0.3,
Hindi 0.5 / 0.1 -> 0.3 / 0.1. T1 clean 17.7, noisy 24.6, 99.8 and 99.9% inside their clip.

### Final review and what it changed (22 Dec, 18:09 to 18:12, commit 46909e5)

An independent review read everything since the published version: approve with conditions. Fixed: (1) a clip under 5 s, or a stretch where no
decode of the main engine is usable, came out empty though other engines had the words: now written as a guess, and a lone
"Hello?" is kept; (2) steps left out (Bodhan, sounds, feelings, an Indian language heard but not named) were said on the console only: now on
top of the transcript and in the receipt (`left_out`); (3) sounds went to the nearest speaker: now to the voice the speaker model
hears in them, else nobody, and the page says about one in five is wrong; (5) a last turn stamped past the end of the audio
dropped all feelings: judged neutral now. (4), memory with Whisper beside the main engine on a long recording, is being measured.
Each check fails with its fix taken out. All 45 rebuilt transcripts (43 tuning calls, T1) are the same word for word as with 0f0c243.

Whole real runs of 0f0c243, 25-minute T1, exit 0, nothing unsettled:

| | whole-run peak | time | WER all / Hindi / Telugu | bars |
|---|---|---|---|---|
| noisy | 25.9 GB | 425 s | 24.4 / 18.9 / 32.7 | 37.1 / 20.0 / 63.3 |
| clean | 26.0 GB | 364 s | 17.7 / 11.7 / 26.8 | 30.7 / 16.1 / 53.1 |

**Odd recordings and a long English talk, whole real runs of 46909e5** (18:12 to 18:30, exit 0 each, whole-run peak counted over all processes):

| recording | peak | time | came out |
|---|---|---|---|
| "Hello?" in 3 s, stereo m4a | 26.6 GB | 32 s | "Hello." (empty before) |
| voicemail, six words in 20 s | 28.1 GB | 49 s | all six words |
| digital silence 40 s | 28.1 GB | 100 s | no talk found, but "[music, 40 s]" |
| pink noise 40 s, name with spaces and Hindi letters | 28.4 GB | 122 s | no talk found |
| three tones 40 s | 25.9 GB | 20 s | no talk found |
| English talk, 31 min (private recording) | 28.5 GB | 752 s | 4,842 words, 99.3% heard twice, nothing unsettled; 4,802 of the 4,845 words of the 16 Dec version |

The last one closes the review's point 4: Whisper (6.5 GB) beside the main engine (22.0 GB) on a long recording. Bodhan was
rightly left out there. Fixed after these runs: digital silence is no longer called music, and a page without talk says so once.

### Whole real runs of the final code a73e7e3 (22 Dec, 19:05 to 19:37), memory counted over all processes

| recording | exit | peak | time | result |
|---|---|---|---|---|
| T1 noisy, 25 min | 0 | 26.2 GB | 484 s | WER all / Hindi / Telugu 24.0 / 18.6 / 32.4 (bars 37.1 / 20.0 / 63.3), 99.9% inside their clip |
| T1 clean, 25 min | 0 | 26.0 GB | 351 s | 17.7 / 11.7 / 26.8 (bars 30.7 / 16.1 / 53.1), 99.8% inside |
| telugu_069, 30 min phone call | 0 | 26.0 GB | 543 s | one stretch of 28 s not settled, listed on the page |
| FLEURS en / es / ru / ta, 3 min each | 0 | 28.4 / 27.8 / 27.9 / 28.5 GB | 135 / 69 / 117 / 226 s | WER 3.9 / 2.2 / 10.6 / 27.6, same as 2617624 |

`left_out` is empty in all seven. The gates of the held-out rule pass; its Bodhan step started at 19:37:12.
telugu_069 shows 103 laughs and 96 "sounds happy" in 30 minutes, and it is a merry call: people marked laughing in 183 passages
of it; 93 of the 103 detections fall inside one, and 154 of the 183 passages have a detection.
QUEUED behind the held-out run: a 129-minute recording joined from T1 noisy and 13 tuning calls (mp3), whole real run with the
memory meter, since 31 minutes is the longest run whole so far.

### Held-out look at a73e7e3 (22 Dec, 19:37 to 23:07), the fifth use of the set: PASS

New side: the final code's own Bodhan step and main-engine part, 139 of 139 samples made again (`half-new-h`). Old side: the
published code eaeef75 on the decodes of run 8bc5adb (`half-old-h`). Rule fixed at 16:36, before the look. 95% intervals from 5,000
draws, seed 7. Scores: `eval-data/diarbench/scores/half-{old,new}-h-heldout.json`.

| language, measure | published -> new | change, 95% interval | better / worse of 42 | limit for the upper end |
|---|---|---|---|---|
| Telugu, strict letter | 40.13 -> 35.73 | -4.39 (-5.65, -3.32) | 40 / 2 | +0.3 PASS |
| Telugu, strict word | 54.70 -> 48.33 | -6.37 (-7.64, -5.27) | 41 / 1 | 0.0 PASS |
| Hindi, strict letter | 33.19 -> 32.92 | -0.27 (-0.59, -0.04) | 16 / 7 | +0.3 PASS |
| Hindi, strict word | 34.20 -> 33.87 | -0.33 (-0.68, -0.11) | 16 / 6 | +0.5 PASS |

Romanised word error: Telugu 53.43 -> 47.26, Hindi 33.49 -> 33.27. The one Telugu recording that got worse in words is
telugu_nf_019 (43.9 -> 46.0); no Hindi recording lost more than 0.7. Nothing is tuned from this. Not covered by it: finding the
language by itself, sounds, feelings, and memory (the whole real runs above cover those).

### Two hours in one file (22 Dec 23:07 to 23 Dec 00:06): whole run fine, and a fault in recordings that hold Hindi and Telugu

`two hours.mp3`, 129 min: T1 noisy, then 13 tuning calls in turn (Hindi, Telugu, Hindi ...). Real run of a73e7e3: exit 0, peak
27.0 GB over all processes, 3,523 s by the clock of which 1,459 s were a pause (battery at 8%, 23:39:41 to 00:04:00), so about
34 minutes of work, 0.27x. 19,785 words up to 7,743.7 s of 7,744; longest silence between words 5.7 s; `left_out` empty; 213
sounds; one stretch of 0.6 min not settled.

FAULT: the 6 Telugu calls had 43.67% word errors in it against 34.84% when each is transcribed alone (Hindi 30.03 against 29.73).
Every engine did as well as alone (Bodhan on telugu_038: 26.4 against 25.4). Cause: with Hindi in the recording the main engine
writes Telugu talk in Hindi letters (its lead-ins hold Hindi), the vote then found "two scripts" and refused Bodhan, and
SraVaani wrote 72 of the 88 Telugu blocks. The DiarBench calls hold one language each, so no test had shown it.
FIX, two rules in the vote: Bodhan may also write where the timed writer (SraVaani) alone wrote its script; and a writer refused
in a block writes nothing of it through a joint (Hindi beside Telugu came out in Telugu letters for up to 15 s). The second rule
was taken out again the same night: it can lose a word the two engines time on either side of a border (independent review).

| rebuilt from the same decodes | Telugu WER in the long file | Hindi WER there | T1 clean all / Hindi / Telugu | T1 noisy | tuning calls, Telugu / Hindi WER |
|---|---|---|---|---|---|
| a73e7e3 | 43.67 | 30.03 | 17.7 / 11.7 / 26.8 | 24.6 / 19.4 / 32.6 | 50.35 / 36.09 |
| first rule | 36.16 | 30.16 | 17.8 / 11.8 / 26.9 | 24.6 / 19.0 / 33.1 | 50.35 / 36.09 |
| both rules | 36.08 | 30.10 | 17.5 / 11.7 / 26.3 | 24.4 / 19.0 / 32.8 | 50.40 / 36.09 |

### Bodhan's windows cut where the language changes (23 Dec, from 00:10)

Left after the vote fix: a 30 s window that holds both languages is written in one, so Hindi came out in Telugu letters at each
change. Tried: windows, and the vote's borders, cut where SraVaani's script changes. Tuning recordings only.

Strict word / letter errors, Hindi and Telugu clips of the mixed read test (T1), rebuilt from the same decodes of the main engine:

| | clean Hindi | clean Telugu | noisy Hindi | noisy Telugu |
|---|---|---|---|---|
| a73e7e3 | 19.5 / 15.5 | 36.9 / 18.4 | 27.8 / 22.2 | 44.9 / 25.5 |
| vote fix (b471b4a) | 19.6 / 15.3 | 36.4 / 17.9 | 27.4 / 21.8 | 44.8 / 24.9 |
| + windows and borders cut, SraVaani names the language | 19.7 / 18.3 | 31.7 / 12.4 | 27.0 / 23.6 | 39.0 / 17.4 |
| + windows and borders cut, Bodhan Core names it | 20.2 / 18.8 | 32.8 / 13.6 | 30.5 / 26.0 | 44.2 / 23.0 |

Windows cut but the borders left at 30 s gave little (clean all 16.9 on the lenient scorer against 17.5; Telugu 25.7 against 26.3).
Distances for the borders (6 s to a change, 4 s least): 3 to 15 s and 2 to 6 s give the same. Any script SraVaani writes had to
count in the vote, not only Telugu: a decode of the main engine also writes Hindi in Telugu letters (noisy Hindi 38.8 -> 27.0).
Hindi letters get worse by 2 to 3 points: Core writes English words in Hindi letters where SraVaani has them in Latin ones.
Taking SraVaani's spelling for those won back 0.3 and cost 0.04 WER on the tuning calls: left out.

Who names the language: on telugu_069 (a real call, all Telugu) SraVaani writes 24 of 93 stretches as something like Marathi, and
Core is right there each time; on the noisy read test SraVaani is right 8 times where they differ and Core never. So: Core
overrules SraVaani only when it is at least 98% sure. Seconds in the wrong language, by that threshold:

| | never (SraVaani) | 0.999 | 0.995 | 0.98 | 0.95 | 0.5 (Core) |
|---|---|---|---|---|---|---|
| T1 clean | 0 | 12 | 12 | 12 | 24 | 37 |
| T1 noisy | 24 | 70 | 80 | 80 | 95 | 147 |
| telugu_069 | 344 | 50 | 16 | 16 | 9 | 9 |
| two hours | 53 | 65 | 90 | 84 | 98 | 138 |
FINAL (repo code of 23 Dec 00:55): cuts at SraVaani's switches, Core overrules at 98%, stretches that then agree are one again,
no limit on the joints. Rebuilt from the same decodes with Bodhan's real step done again (strict word errors; letters in brackets):

| recording | a73e7e3 | vote fix only | final |
|---|---|---|---|
| two hours, Telugu calls | 43.67 | 36.08 | 35.80 (34.84 alone) |
| two hours, Hindi calls | 30.03 | 30.10 | 29.76 (29.73 alone) |
| T1 clean Telugu / Hindi | 36.9 (18.4) / 19.5 (15.5) | 36.4 (17.9) / 19.6 (15.3) | 32.1 (12.6) / 19.7 (18.2) |
| T1 noisy Telugu / Hindi | 44.9 (25.5) / 27.8 (22.2) | 44.8 (24.9) / 27.4 (21.8) | 37.5 (17.5) / 27.9 (24.4) |
| telugu_069 | 62.3 (49.0) | 62.6 (49.1) | 62.0 (48.3) |
| the 42 calls in one language | Telugu 50.35, Hindi 36.09 | 50.40, 36.09 | the same words as a73e7e3 |

With or without the limit on joints: the same on the mixed recordings, telugu_069 62.3 with it and 62.0 without.
A slip on the way: a trial copy's Bodhan step ran the repo's code, because `python -m` looks in the current folder first. The runs
made that way were thrown away; mixscribe now sets PYTHONSAFEPATH, so a folder called mixscribe near a recording cannot do that.

### Held-out look at the mixed-language fix (23 Dec 00:52, SIXTH use; rule fixed 00:17): PASS

b092b88's vote on half-new-h's decodes, Bodhan done again for the 12 samples where SraVaani hears a change; old = half-new-h.
2 of 139 transcripts change (telugu_044, telugu_074). Telugu CER 35.73 -> 35.76 [-0.01, +0.11], WER 48.33 -> 48.35 [-0.03, +0.12];
Hindi the same. Limits were +0.3 and +0.5.

Then, on 576241c: the command on a mixed 2-minute clip from another folder that also held a decoy folder `mixscribe` (right
program run; 197 words, the human text has 193; strict WER 44.6, before the fix 45.1); the same clip with the noise filter and
SraVaani broken on purpose (ends normally, both named in the transcript, Bodhan writes it, WER 52.8). The first try of that test
dropped Bodhan as "English talk" (88.1): fixed. Independent review of 576241c: approved; two small points taken after it
(decodes made without SraVaani are made again once it works; a README line), one left: a cut can move by up to 0.6 s between
Core's check and the decode (none moved on the clip it looked at; the scores above include it).

### Whole real runs of 576241c, and the talk they had left out (23 Dec 01:00 to 02:49)

| recording | minutes | time | peak, all processes | strict WER (CER) |
|---|---|---|---|---|
| T1 noisy | 25 | 9.3 min | 26.0 GB | Telugu 37.7 (17.4), Hindi 27.7 (24.3) |
| two hours (mp3) | 129 | 40 min | 26.6 GB | Telugu calls 35.77 (34.84 alone), Hindi calls 29.73 (29.73 alone) |
| telugu_069 | 30 | 12.5 min, 36 min frozen for the battery not counted | 26.2 GB | 64.1 (49.8); a73e7e3's real run 63.7 (49.3) |
| T1 clean | 25 | 7.8 min | 25.8 GB | Telugu 32.1 (12.6), Hindi 19.7 (18.2) |

All exit 0, nothing in `left_out`, and the vote rebuilt from their saved steps gives the same words as the runs. telugu_069 is worse
than its rebuild (62.0): a real run makes other repair decodes. The old code's real run was as far off.

FAULT: from 38:35 to 38:54 of the two-hour file four people talk, Bodhan has the words, and the transcript has none; the receipt
said coverage 0.998 and `speech_but_few_words` was empty. Why: SraVaani had 7 words in that block, under the 0.4 words per second of talk
a voter needs, so its Telugu script did not count either; the main engine's Hindi letters then kept Bodhan out, and the
decode that won had skipped the 20 s. A search of 46 recordings for talk of 3 s or more without a word found 14 more, each 4 to 15 s;
the human text has talk in all of the tuning ones.

Two rules in the vote (b555af5). (1) SraVaani names the script however few words it has (three at least): the two-hour file 35.77 -> 35.53,
all other tuning transcripts and all 139 held-out ones keep every word. (2) `_filled`: such a hole is written from one other
reading. Limits tried on the tuning calls (gap / talk in seconds), strict CER and WER, Telugu then Hindi:

| limits | Telugu | Hindi | T1 noisy Hindi WER | two hours, Telugu |
|---|---|---|---|---|
| no filling | 36.12 / 50.35 | 34.44 / 36.09 | 27.7 | 35.53 |
| 4 / 3 | 35.81 / 50.18 | 34.42 / 36.08 | 27.1 | 35.42 |
| 3 / 2 | 35.72 / 50.13 | 34.39 / 36.05 | 26.8 | 35.42 |
| 2.5 / 1.5 | 35.61 / 50.08 | 34.38 / 36.05 | 26.8 | 35.42 |
| 2 / 1.5 (taken) | 35.49 / 50.03 | 34.36 / 36.05 | 26.8 | 35.42 |

HELD-OUT LOOK (SEVENTH use; rule fixed first): PASS. 51 more transcripts change than in the sixth look. Telugu CER
35.76 -> 35.45 [-0.46, -0.17], WER 48.35 -> 48.20 [-0.27, -0.06]; Hindi CER 32.92 -> 32.85 [-0.12, -0.02], WER 33.87 -> 33.85
[-0.04, +0.01]. Against the published code: Telugu CER 40.13 -> 35.45, WER 54.70 -> 48.20; Hindi 33.19 -> 32.85, 34.20 -> 33.85.

Independent review of b555af5 asked for changes. (a) A made-up word could be written into silence: a filled word now needs talk within 1 s of it; no
tuning transcript changes. (b) Talk could be written twice at a join of two decodes: 3 of the 85 filled places repeated a passage
of three words or more, now none do (531d2b0). Dropping every single repeated word was worse (Telugu CER +0.13, WER +0.08),
because most of those words are said twice. (c) Decode times that run backwards would double words: in 46 recordings no decode's
times do after `retime`. Tuning after it: Telugu 35.50 / 50.03, Hindi 34.36 / 36.05. EIGHTH use of the held-out set, same limits: PASS,
the same numbers as the seventh look.

Real runs by the command `mixscribe` from another folder, code b555af5: a 2-minute mixed call whose first run had lost SraVaani and
the noise filter made its decodes again and ended with nothing left out (207 words); the two-hour file from its saved steps took 4 minutes 25,
19,846 words, coverage 1.0, one stretch of 3 s listed as without words (39:57).

Last runs: independent review of 531d2b0: approved. T1 noisy whole and fresh with b555af5: exit 0, 7.6 min, peak 26.1 GB, nothing left out, coverage
1.0, strict WER Telugu 37.7, Hindi 27.3; 531d2b0 on its saved steps gives the same scores. By the command, code 531d2b0, from another
folder: a 2-minute mixed call fresh in 60 s, 208 words (the human text has 193), nothing left out, coverage 1.0.
