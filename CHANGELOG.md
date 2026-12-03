# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Replaced default Machine 1/2 OCR bundle with `2026.12.02.onnx.1` (`"machine12_route": "onnx_numeric"`, `Machine12ONNXOCR`), running a 2.14 MB `PP-OCRv6_rec_tiny` RGB ONNX recognizer on `region1`–`region6` with 2D connected-component left-to-right sub-box batching (`split_multi_value_boxes`) while retaining `region7` (BSS) fallback and `--ocr-bundle` rollback support.
- Added real-video timeline refinements for enhanced Machine 1/2 runs: transient `STAGE` banner latching across ultrasound stages with header-template fallback, `0.002` binary diff threshold on `region6` CDE, `deactivate` emission on visibly cleared panels, and malformed transition diversion to `ocr_review.jsonl`.
- Cleared cached region records in `VideoAnnotator._preload_ocr_data` when opening a video whose result folder omits previously loaded fields.
- Project scaffolded from `_claude-starter` on 2026-11-12.
