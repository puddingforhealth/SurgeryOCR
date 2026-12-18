# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed
- Machine 2 VAC `110` read as `10` and `650` read as `550` by bundle `2026.12.02.onnx.1`. The recognizer had no training crop of either value, and cubic shrinking of 75 px crops to 48 px weakened thin strokes. Bundle `2026.12.17.onnx.1` is retrained on 6,799 crops (was 432) and shrinks with area averaging; on 17 videos held out from training it reads 1,599/1,599 labelled panels where the previous bundle read 1,527.

### Added
- `tools/ocr_weakness.py` (`harvest`, `sheets`, `label`, `dataset`, `train`, `accept`, `whole-video`): collects doubtful Machine 1/2 crops from analysed videos, has them transcribed on anonymous contact sheets, keeps only corroborated labels, retrains the recognizer and compares bundles on videos held out from training. See `docs/ocr-weakness-retraining.md`.
- Bundle manifest key `machine12_downscale` (`cubic` when absent, or `area`) and `build_ocr_bundle.py --machine12-downscale`; `paddle_crop_input` takes a `downscale` argument, and `run_stats.json` records it under `ocr.downscale`.
- `utils.scene_ocr.build_scene_model(architecture)`: the recognizer architecture without pretrained-weight transfer.
- Replaced default Machine 1/2 OCR bundle with `2026.12.02.onnx.1` (`"machine12_route": "onnx_numeric"`, `Machine12ONNXOCR`), running a 2.14 MB `PP-OCRv6_rec_tiny` RGB ONNX recognizer on `region1`–`region6` with 2D connected-component left-to-right sub-box batching (`split_multi_value_boxes`) while retaining `region7` (BSS) fallback and `--ocr-bundle` rollback support.
- Added real-video timeline refinements for enhanced Machine 1/2 runs: transient `STAGE` banner latching across ultrasound stages with header-template fallback, `0.002` binary diff threshold on `region6` CDE, `deactivate` emission on visibly cleared panels, and malformed transition diversion to `ocr_review.jsonl`.
- Cleared cached region records in `VideoAnnotator._preload_ocr_data` when opening a video whose result folder omits previously loaded fields.
- Project scaffolded from `_claude-starter` on 2026-11-12.
