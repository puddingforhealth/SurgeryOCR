# Finding and fixing Machine 1/2 OCR weak points

`tools/ocr_weakness.py` turns analysed videos into labelled training data for the
Machine 1/2 numeric recognizer, retrains it and checks the result on videos the
training never saw. Run it again whenever new videos show a reading error: the
work directory accumulates, and videos once held out stay held out.

```mermaid
flowchart LR
    A[Analysed videos] -->|harvest| B[ROI crops + doubt score]
    B -->|sheets| C[Anonymous contact sheets]
    C -->|label| D[Transcriptions]
    D -->|dataset| E[Units split by video]
    E -->|train| F[machine12.onnx]
    F -->|build_ocr_bundle| G[Bundle]
    G -->|accept / whole-video| H{Better on held-out videos?}
    H -->|yes| I[install_ocr_bundle]
```

## Why the recognizer needed it

Bundle `2026.12.02.onnx.1` read VAC `110` as `10` and `650` as `550` for minutes
at a time. Two causes, both measured on Machine 2:

| Cause | Evidence |
| --- | --- |
| The values were never trained | 0 of its 432 training crops were `110` or `650`; `10` had 11 |
| Cubic shrinking weakens thin strokes | VAC crops are 75 px tall and shrink to 48 px. Switching to area averaging alone raised `110` from 4/114 to 94/114 correct with the same weights |

Bundles now carry `"machine12_downscale": "area"` when their recognizer was
trained that way; a bundle without the key keeps cubic shrinking, so older
bundles still reproduce their recorded results.

## Run it

All commands take `--work DIR`, a directory outside version control (crops are
patient video frames). Training needs the scene environment
(`python scripts/setup_ocr_scene.py`); the other stages run in the regular one.

```powershell
# 1. Sample crops. videos.json lists {"vid", "video", "result_dir", "machine"} per analysed video.
python tools/ocr_weakness.py harvest --work build/ocr-weakness --videos build/ocr-weakness/videos.json --alt-bundle PREVIOUS_BUNDLE --threads 4
# 2. Lay out the most doubtful unlabelled crops, 40 per sheet.
python tools/ocr_weakness.py sheets --work build/ocr-weakness --round r5 --limit 2000
# 3. Transcribe them. The profile decides which Claude account is used.
python tools/ocr_weakness.py label --work build/ocr-weakness --round r5 --claude-config-dir PATH_TO_CLAUDE_PROFILE
# 4. Keep corroborated labels and cut them the way the runtime does.
python tools/ocr_weakness.py dataset --work build/ocr-weakness
# 5. Fine-tune from the current recognizer.
.venv-ocr-scene\Scripts\python tools/ocr_weakness.py train --work build/ocr-weakness --output build/ocr-weakness/fit --init CURRENT_BEST.pth --base-records EARLIER_FIT/records.jsonl
# 6. Package, then compare against the installed bundle.
python tools/build_ocr_bundle.py --machine12-weights build/ocr-weakness/fit/machine12.onnx --machine12-route onnx_numeric --machine12-downscale area --machine12-evidence build/ocr-weakness/acceptance.json --machine3-bundle models/trained_ocr --version VERSION --output build/ocr-weakness/bundle
python tools/ocr_weakness.py accept --work build/ocr-weakness --bundle installed=models/trained_ocr --bundle candidate=build/ocr-weakness/bundle --output build/ocr-weakness/acceptance.json
python tools/ocr_weakness.py whole-video --work build/ocr-weakness --videos build/ocr-weakness/videos.json --vid w007 --bundle installed=models/trained_ocr --bundle candidate=build/ocr-weakness/bundle --output build/ocr-weakness/whole-video.json
```

Each stage prints its counts; `dataset` ends with the panel and unit totals per
split, `train` with exact-match counts per evaluation set, and `accept` with
`correct/total` per split and machine/region for every bundle.

## Commands

| Command | Reads | Writes | Main options |
| --- | --- | --- | --- |
| `harvest` | videos, their stored `regionN_ocr_testing.jsonl` | `crops/`, `rows.jsonl` | `--min-frames 6`, `--max-frames`, `--per-value 24`, `--frames-per-segment 1`, `--blanks`, `--alt-bundle`, `--tag`, `--threads 4` |
| `sheets` | `rows.jsonl` | `sheets/ROUND/b*.png`, `manifest.json` | `--round`, `--limit 2000`, `--tag`, `--images LIST.json` |
| `label` | one round of sheets | `sheets/ROUND/answers/` | `--claude-config-dir`, `--model claude-opus-5-5`, `--workers 2` |
| `dataset` | rows, all answers | `dataset/units/`, `units.jsonl`, `panels.jsonl`, `split.json`, `pending.json` | `--seed` |
| `train` | `dataset/units.jsonl`, earlier fit | `OUTPUT/machine12.onnx`, `best.pth`, `summary.json` | `--init`, `--base-records`, `--base-extra`, `--epochs 12`, `--lr 5e-5`, `--device`, `--gpu-memory-gib 2`, `--threads 4` |
| `accept` | `dataset/panels.jsonl`, bundles | `--output` JSON | `--bundle NAME=DIR` (repeat), `--stress-panels 60` |
| `whole-video` | videos, bundles, panels | pipeline runs under `whole-video/`, `--output` JSON | `--vid` (repeat), `--bundle NAME=DIR` (repeat), `--ocr-device` |

## Rules the tool enforces

- **Sampling is per value run, not per frame.** A value that stays on screen for
  a thousand frames contributes one crop (up to three with
  `--frames-per-segment`). The quota per machine/region/value is filled
  round-robin across videos. `--max-frames 5` selects the short runs where one
  value is turning into another.
- **Doubt orders the labelling queue.** A crop scores when the reader differs
  from the stored result (+3), two bundles disagree (+3), confidence is below
  0.9 (+2), a stored value reads blank (+1) or the value is not yet in the
  training units (+1). Each value is capped so common values cannot crowd out
  rare ones.
- **Sheets carry no identity.** Cells show a number only; file names stay in
  `manifest.json` on the local machine.
- **A transcription alone is not ground truth.** It becomes a label when a
  reader or the stored result agrees with it, or when a second transcription
  matches. `?` (unreadable) is always dropped. Crops that need a second pass are
  listed in `dataset/pending.json`; pass that file to `sheets --images`.
- **Units mirror the runtime.** Panels answered by the blank gate produce no
  unit, and multi-value panels are cut with `split_multi_value_boxes`, so the
  recognizer trains on exactly the crops it sees in production.
- **Splits are per video and permanent.** `dataset/split.json` is extended, never
  reshuffled, so a video used for acceptance never becomes training data.
- **Training input is the runtime function.** `train` builds tensors with
  `paddle_crop_input(..., downscale="area")`; only augmentation differs.
- **Model selection ignores the test split.** The saved epoch is the best on
  `base_val + new_val`.

## What acceptance covers and does not

`accept` feeds stored crops through `Machine12ONNXOCR.recognize_region`, so it
includes the blank gate, sub-box splitting and the format gate. It does not
include the pipeline's change detection. `whole-video` does: it runs
`run_pipeline.py` per bundle and looks up each labelled panel's frame in the
resulting value timeline, then counts the region-frames on which the two
timelines differ.

A panel that both bundles get wrong in `whole-video` but right in `accept` is a
pipeline problem, not a recognizer problem. The known case is a change smaller
than the 1% binary-difference threshold (`60` to `38` differs by 0.99%), which
never triggers a new read; `--ocr-sensitivity exact` reads on any pixel change.

## Result: bundle `2026.12.17.onnx.1`

A one-page illustrated summary (Traditional Chinese) is in
[`reports/2026-12-17-vac-misread-retraining.zh-TW.html`](reports/2026-12-17-vac-misread-retraining.zh-TW.html).

Trained on 2026-12-17 from the `2026.12.02.onnx.1` weights: 6,799 distinct
training crops (397 replayed from the earlier fit, 6,402 new units), 12 epochs,
epoch 12 selected. Labels are Claude Opus 5.5 transcriptions of 8,848 crops from
107 videos, of which 8,022 were corroborated and 817 unreadable. Videos are split
81 train / 9 val / 17 test.

Panels from the 17 test videos, read through the runtime (`accept`):

| Panels | `2026.12.02.onnx.1` | same weights, area shrinking | `2026.12.17.onnx.1` |
| --- | --- | --- | --- |
| All (1,599) | 1,527 (95.5%) | 1,571 (98.2%) | 1,599 (100%) |
| VAC `110` (52) | 1 | 34 | 52 |
| VAC `650` (14) | 0 | 10 | 14 |
| Everything else (1,533) | 1,526 | 1,527 | 1,533 |
| 60 panels x 16 perturbations (960) | 906 | 928 | 960 |
| Earlier fresh sample (285, `docs/ocr-single-model-trial.md`) | 285 | 285 | 285 |

The test crops were chosen for doubt, so `110` and `650` are far more frequent
than in a typical video; the first row is not the old bundle's everyday accuracy.

Six test videos run end to end (`whole-video`, 212,816 frames, 1,109 labelled
panels): 1,039 correct before, 1,096 after, and no video got worse. In the video
with both weak values, 29,841 region-frames changed from `10` to `110` or from
`550` to `650`.

Known limits:

- The 13 whole-video misses are the same for both bundles and come from the
  pipeline, not the recognizer: four are the sub-threshold `60` to `38` change
  above, nine are Machine 1 live values that change faster than they are re-read.
- Machine 1 is represented by 4 videos.
- Of 1,600 crops from value runs of five frames or fewer, 457 were unreadable
  even to the transcriber; the bundles disagree mostly on those, and no label
  exists to say which is right.
- One of 135 validation crops of the earlier fit reads `230` against a label of
  `234`; it was not reviewed.
- Labels are model transcriptions corroborated by a second reader, not
  independent human review.
