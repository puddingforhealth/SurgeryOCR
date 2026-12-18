"""Production route, RGB temporal behavior and bundle regression checks."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from unittest.mock import Mock
from types import SimpleNamespace
import threading

import numpy as np

from surgery_analysis_process import OCRProcessor
from tools.install_ocr_bundle import install
from utils.ocr_runtime import (
    cde_needs_detector_fallback,
    decode_scene,
    file_sha256,
    has_multi_value_layout,
    is_visibly_blank_panel,
    load_bundle,
    machine12_numeric_valid,
    paddle_crop_input,
    resolve_ocr_profile,
    scalar_valid,
    scene_input,
    split_multi_value_boxes,
    ConservativeEasyOCR,
    Machine12ONNXOCR,
    SingleNumericEasyOCR,
    SceneNumericOCR,
    configured_machine_id,
)
from utils.scene_ocr import scene_partitions
from tools.compare_pipeline_runs import (
    value_timeline,
    value_at,
    metrics,
    load_plan,
    stage_rule_allows,
)
from utils.pipeline_utils import FrameSpool


class FakeScene:
    def __init__(self, values):
        self.values = iter(values)
        self.calls = 0

    def recognize_regions(self, crops):
        if not crops:
            return {}
        self.calls += 1
        value = next(self.values)
        return {
            region: {
                "text": value,
                "raw_text": value,
                "confidence": 0.9,
                "source": "scene_numeric",
                "needs_review": False,
            }
            for region in crops
        }


class RGBTemporalTests(unittest.TestCase):
    def test_standard_trigger_retains_original_threshold_with_exact_cache(self):
        reader = SimpleNamespace(recognize_region=Mock(return_value=("10", 0.9)))
        processor = OCRProcessor(
            {},
            {},
            {},
            ocr_runtime=reader,
            exact_cache_regions=["region1"],
            exact_change_regions=[],
        )
        first = np.zeros((32, 32, 3), np.uint8)
        second = first.copy()
        second[0, 0] = 255
        with (
            patch(
                "surgery_analysis_process.binarize",
                side_effect=lambda image: image[:, :, 0],
            ),
            patch("surgery_analysis_process.is_single_digit", return_value=False),
        ):
            processor.process_frame(first, 0, {"region1": [0, 0, 32, 32]})
            processor.process_frame(second, 1, {"region1": [0, 0, 32, 32]})
        self.assertEqual(reader.recognize_region.call_count, 1)

    def test_exact_recognition_cache_also_covers_single_digit_path_without_losing_events(
        self,
    ):
        reader = SimpleNamespace(
            recognize_region=Mock(
                side_effect=lambda image, region, allowlist: (
                    "1" if image.any() else "0",
                    0.9,
                )
            )
        )
        processor = OCRProcessor(
            {}, {}, {}, ocr_runtime=reader, exact_cache_regions=["region1"]
        )
        with (
            patch(
                "surgery_analysis_process.binarize",
                side_effect=lambda image: image[:, :, 0],
            ),
            patch("surgery_analysis_process.is_single_digit", return_value=True),
        ):
            for frame, value in enumerate([0, 255, 0]):
                processor.process_frame(
                    np.full((4, 4, 3), value, np.uint8),
                    frame,
                    {"region1": [0, 0, 4, 4]},
                )
        self.assertEqual(reader.recognize_region.call_count, 2)
        self.assertEqual(
            [r["ocr_text"] for r in processor.single_digit_results["region1"]],
            ["0", "1", "0"],
        )
        self.assertEqual(
            [r["frame"] for r in processor.single_digit_results["region1"]], [0, 1, 2]
        )
        self.assertEqual(processor.exact_prediction_cache_hits, 1)

    def test_legacy_keeps_original_cache_and_event_contract(self):
        reader = SimpleNamespace(
            recognize=lambda image, allowlist=None: ("10" if image.any() else "0", 0.9)
        )
        with (
            patch("surgery_analysis_process.get_ocr_model", return_value=reader),
            patch(
                "surgery_analysis_process.binarize",
                side_effect=lambda image: image[:, :, 0],
            ),
            patch("surgery_analysis_process.is_single_digit", return_value=False),
        ):
            processor = OCRProcessor({}, {}, {})
            for frame, value in enumerate([0, 255, 0]):
                processor.process_frame(
                    np.full((4, 4, 3), value, np.uint8),
                    frame,
                    {"region1": [0, 0, 4, 4]},
                )
        self.assertEqual(
            processor.multi_digit_groups["region1"],
            [
                {
                    "type": "multi_digit_group",
                    "source_frame": 0,
                    "ocr_text": "0",
                    "confidence": 0.9,
                    "matched_frames": [0, 2],
                    "setting": True,
                },
                {
                    "type": "multi_digit_group",
                    "source_frame": 1,
                    "ocr_text": "10",
                    "confidence": 0.9,
                    "matched_frames": [1],
                    "setting": True,
                },
            ],
        )

    def test_empty_enhanced_region_clears_stale_result_file(self):
        processor, _ = self.processor([""])
        processor.process_frame(np.zeros((4, 4, 3), np.uint8), 0, {"ASP": [0, 0, 4, 4]})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ASP_ocr_testing.jsonl"
            path.write_text('{"ocr_text":"stale"}\n', encoding="utf-8")
            processor.save_results(Path(folder))
            self.assertEqual(path.read_text(encoding="utf-8"), "")

    def test_invalid_scalar_clears_display_and_preserves_raw_review(self):
        class InvalidScene:
            def recognize_regions(self, crops):
                return {
                    r: {
                        "text": "",
                        "raw_text": "--10",
                        "confidence": 0.9,
                        "source": "scene_numeric",
                        "needs_review": True,
                    }
                    for r in crops
                }

        processor = OCRProcessor({}, {}, {}, ocr_runtime=InvalidScene())
        processor.initialize_regions({"PEL": [0, 0, 4, 4]})
        processor.last_text["PEL"] = "-10"
        result = processor.process_frame(
            np.zeros((4, 4, 3), np.uint8), 5, {"PEL": [0, 0, 4, 4]}
        )
        self.assertEqual(result["PEL"][0]["type"], "deactivate")
        self.assertIsNone(processor.last_text["PEL"])
        self.assertEqual(processor.review_results[0]["raw_text"], "--10")

    def test_reactivation_of_identical_value_emits_a_fresh_event(self):
        class FakeNumeric:
            def recognize_region(self, image, region, allowlist):
                return "10", 0.9

        processor = OCRProcessor(
            {}, {}, {}, ocr_runtime=FakeNumeric(), exact_cache_regions=["region1"]
        )
        with (
            patch.object(processor, "_check_active", side_effect=[True, False, True]),
            patch(
                "surgery_analysis_process.binarize",
                side_effect=lambda image: image[:, :, 0],
            ),
            patch("surgery_analysis_process.is_single_digit", return_value=False),
        ):
            for frame in range(3):
                processor.process_frame(
                    np.zeros((4, 4, 3), np.uint8), frame, {"region1": [0, 0, 4, 4]}
                )
        self.assertEqual(
            [g["source_frame"] for g in processor.multi_digit_groups["region1"]], [0, 2]
        )
        self.assertEqual(processor.single_digit_results["region1"][0]["frame"], 1)

    def test_scene_layout_resolution_must_match_calibration(self):
        processor = OCRProcessor(
            {}, {}, {}, ocr_runtime=FakeScene(["0"]), scene_frame_size=[1920, 1080]
        )
        with self.assertRaisesRegex(ValueError, "calibrate"):
            processor.process_frame(
                np.zeros((4, 4, 3), np.uint8), 0, {"ASP": [0, 0, 4, 4]}
            )

    def test_discovery_spool_retains_exact_pixels_and_order_when_spilling(self):
        import cv2

        spool = FrameSpool(memory_bytes=1)
        try:
            images = [
                np.random.default_rng(i).integers(0, 256, (20, 30, 3), dtype=np.uint8)
                for i in range(2)
            ]
            for i, image in enumerate(images):
                success, encoded = cv2.imencode(".png", image)
                self.assertTrue(success)
                spool.append((i, encoded))
            self.assertLessEqual(spool.used_bytes, 1)
            self.assertEqual(len(spool), 2)
            for index, encoded in spool:
                np.testing.assert_array_equal(
                    cv2.imdecode(encoded, cv2.IMREAD_COLOR), images[index]
                )
        finally:
            spool.clear()
        self.assertEqual(len(spool), 0)

    def processor(self, values):
        runtime = FakeScene(values)
        processor = OCRProcessor({}, {}, {}, ocr_runtime=runtime, stable_frames=4)
        return processor, runtime

    def test_rgb_changes_are_not_hidden_by_binary_or_stability_gate(self):
        processor, runtime = self.processor(["0.00", "0.01"])
        with patch(
            "surgery_analysis_process.binarize",
            side_effect=AssertionError("RGB path must not binarize"),
        ):
            for frame, value in enumerate([0, 1]):
                processor.process_frame(
                    np.full((4, 4, 3), value, np.uint8), frame, {"CDE": [0, 0, 4, 4]}
                )
        self.assertEqual(runtime.calls, 2)
        self.assertEqual(
            [r["ocr_text"] for r in processor.multi_digit_groups["CDE"]],
            ["0.00", "0.01"],
        )

    def test_identical_rgb_reuses_only_inference(self):
        processor, runtime = self.processor(["0.00"])
        for i in range(3):
            processor.process_frame(
                np.zeros((4, 4, 3), np.uint8), i, {"CDE": [0, 0, 4, 4]}
            )
        self.assertEqual(runtime.calls, 1)
        group = processor.multi_digit_groups["CDE"][0]
        self.assertEqual(group["matched_frames"], [0])
        self.assertEqual(group["last_observed_frame"], 2)
        self.assertEqual(group["observed_frame_count"], 3)

    def test_blank_clears_previous_value_and_reappearance_starts_new_event(self):
        processor, _ = self.processor(["0", "", "0"])
        for i in range(3):
            processor.process_frame(
                np.full((4, 4, 3), i, np.uint8), i, {"ASP": [0, 0, 4, 4]}
            )
        self.assertEqual(
            [r["source_frame"] for r in processor.multi_digit_groups["ASP"]], [0, 2]
        )
        self.assertEqual(processor.single_digit_results["ASP"][0]["type"], "deactivate")
        self.assertEqual(processor.single_digit_results["ASP"][0]["frame"], 1)

    def test_out_of_frame_roi_fails_instead_of_partial_crop(self):
        processor, _ = self.processor(["0"])
        with self.assertRaisesRegex(ValueError, "outside"):
            processor.process_frame(
                np.zeros((4, 4, 3), np.uint8), 0, {"ASP": [0, 0, 5, 4]}
            )

    def test_exact_binary_cache_does_not_hide_dot_sized_change_or_recurrence(self):
        class FakeNumeric:
            def recognize_region(self, image, region, allowlist):
                return ("10" if image.any() else "0"), 0.9

        processor = OCRProcessor(
            {}, {}, {}, ocr_runtime=FakeNumeric(), exact_cache_regions=["region1"]
        )
        with (
            patch(
                "surgery_analysis_process.binarize", side_effect=lambda x: x[:, :, 0]
            ),
            patch("surgery_analysis_process.is_single_digit", return_value=False),
        ):
            images = [np.zeros((32, 32, 3), np.uint8) for _ in range(3)]
            images[1][0, 0] = 255
            for i, image in enumerate(images):
                processor.process_frame(image, i, {"region1": [0, 0, 32, 32]})
        self.assertEqual(
            [r["ocr_text"] for r in processor.multi_digit_groups["region1"]],
            ["0", "10", "0"],
        )
        self.assertEqual(
            [r["source_frame"] for r in processor.multi_digit_groups["region1"]],
            [0, 1, 2],
        )


class BundleTests(unittest.TestCase):
    def test_doctor_in_bare_python_reports_setup_command_without_traceback(self):
        import subprocess
        import sys

        script = Path(__file__).resolve().parents[1] / "tools" / "install_ocr_bundle.py"
        result = subprocess.run(
            [sys.executable, "-S", str(script), "--doctor"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("setup", result.stderr)
        self.assertIn("torch", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_shipped_default_requires_selected_weights_for_all_machines(self):
        from utils.ocr_runtime import default_ocr_profile

        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(default_ocr_profile(), "enhanced")
            for machine in (1, 2, 3):
                profile, _, manifest = resolve_ocr_profile(
                    machine, default_ocr_profile()
                )
                self.assertEqual(profile, "enhanced")
                self.assertEqual(manifest["machine12_route"], "onnx_numeric")
            with tempfile.TemporaryDirectory() as missing:
                with self.assertRaises(FileNotFoundError):
                    resolve_ocr_profile(1, default_ocr_profile(), missing)

    def test_open_stream_without_decodable_frames_is_not_success(self):
        import run_pipeline as pipeline

        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 1
        stage = SimpleNamespace(template_compares=0)
        ocr = SimpleNamespace(
            stats={}, provenance={}, ocr_iface=SimpleNamespace(), save_results=Mock()
        )
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(pipeline, "MachineDetector"),
            patch.object(
                pipeline,
                "_initialize_machine_components",
                return_value=(stage, {}, ocr, {}),
            ),
            patch.object(pipeline.cv2, "VideoCapture", return_value=capture),
            patch.object(pipeline, "iter_video_frames", return_value=iter([])),
        ):
            with self.assertRaisesRegex(RuntimeError, "No decodable frames"):
                pipeline.run_pipeline(
                    Path("fixture.mp4"), Path(folder), mode="ram", machine_id_override=1
                )
            self.assertFalse((Path(folder) / "fixture/run_stats.json").exists())
            ocr.save_results.assert_not_called()
        capture.release.assert_called_once()

    def test_cli_missing_input_and_empty_folder_fail(self):
        import run_pipeline as pipeline
        import sys

        with tempfile.TemporaryDirectory() as folder:
            for target in [Path(folder) / "missing.mp4", Path(folder)]:
                with patch.object(
                    sys, "argv", ["run_pipeline.py", "--video", str(target)]
                ):
                    with self.assertRaises(SystemExit) as error:
                        pipeline.main()
                    self.assertNotEqual(error.exception.code, 0)

    def test_unopenable_video_fails_and_releases_capture(self):
        import run_pipeline as pipeline

        capture = Mock()
        capture.isOpened.return_value = False
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(pipeline, "MachineDetector"),
            patch.object(
                pipeline,
                "_initialize_machine_components",
                return_value=(Mock(), {}, Mock(), {}),
            ),
            patch.object(pipeline.cv2, "VideoCapture", return_value=capture),
        ):
            with self.assertRaisesRegex(RuntimeError, "Cannot open video"):
                pipeline.run_pipeline(
                    Path("fixture.mp4"), Path(folder), mode="ram", machine_id_override=3
                )
        capture.release.assert_called_once()

    def test_recognizer_exception_does_not_write_success_artifacts(self):
        import run_pipeline as pipeline

        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 1
        stage, ocr = Mock(), Mock()
        stage.process_frame.return_value = {"STAGE": {"pattern_id": 1}}
        ocr.process_frame.side_effect = RuntimeError("recognizer failed")
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(pipeline, "MachineDetector"),
            patch.object(
                pipeline,
                "_initialize_machine_components",
                return_value=(stage, {}, ocr, {"region1": [0, 0, 4, 4]}),
            ),
            patch.object(pipeline.cv2, "VideoCapture", return_value=capture),
            patch.object(
                pipeline,
                "iter_video_frames",
                return_value=iter([(0, np.zeros((4, 4, 3), np.uint8), 0.0)]),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "recognizer failed"):
                pipeline.run_pipeline(
                    Path("fixture.mp4"), Path(folder), mode="ram", machine_id_override=1
                )
            self.assertFalse((Path(folder) / "fixture/run_stats.json").exists())
            ocr.save_results.assert_not_called()
        capture.release.assert_called_once()

    def test_model_initialization_error_stops_detail_writer(self):
        import run_pipeline as pipeline

        writer = Mock()
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(pipeline, "MachineDetector"),
            patch.object(pipeline, "AsyncImageSaver", return_value=writer),
            patch.object(
                pipeline,
                "_initialize_machine_components",
                side_effect=FileNotFoundError("model missing"),
            ),
        ):
            with self.assertRaisesRegex(FileNotFoundError, "model missing"):
                pipeline.run_pipeline(
                    Path("fixture.mp4"),
                    Path(folder),
                    mode="detail",
                    machine_id_override=3,
                )
        writer.stop.assert_called_once()

    def test_explicit_machine_precedes_mapping_without_mutating_it(self):
        mapping = {"clip": 1}
        self.assertEqual(configured_machine_id(mapping, "clip", 3), 3)
        self.assertEqual(mapping, {"clip": 1})
        self.assertEqual(configured_machine_id(mapping, "clip"), 1)
        self.assertIsNone(configured_machine_id(mapping, "unknown"))
        with self.assertRaises(ValueError):
            configured_machine_id(mapping, "clip", 4)

    def test_known_machine_initialization_failure_keeps_original_error(self):
        import run_pipeline as pipeline

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(pipeline, "MachineDetector"),
            patch.object(
                pipeline,
                "_initialize_machine_components",
                side_effect=FileNotFoundError("verified model missing"),
            ),
        ):
            with self.assertRaisesRegex(FileNotFoundError, "verified model missing"):
                pipeline.run_pipeline(
                    Path("fixture.mp4"),
                    Path(folder),
                    mode="ram",
                    ocr_profile="enhanced",
                    machine_id_override=3,
                )

    def test_setup_declares_tested_recognizer_and_cpu_runtime_versions(self):
        root = Path(__file__).resolve().parents[1]
        full = (root / "requirements.txt").read_text(encoding="utf-16")
        release = (root / "requirements_release.txt").read_text(encoding="utf-8")
        self.assertIn("easyocr==1.7.2", full.splitlines())
        self.assertIn(
            "onnxruntime==1.25.1; python_version >= '3.11'", full.splitlines()
        )
        self.assertIn(
            "onnxruntime==1.25.1; python_version >= '3.11'", release.splitlines()
        )

    def test_artifact_keys_cannot_escape_installation_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = self.bundle(root)
            manifest["artifacts"]["../escape"] = manifest["artifacts"]["machine12"]
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "artifact key"):
                load_bundle(root)

    def test_failed_candidate_does_not_poison_reader_for_next_region(self):
        runtime = ConservativeEasyOCR.__new__(ConservativeEasyOCR)
        runtime.lock = threading.RLock()
        runtime.baseline, runtime.candidate = object(), object()
        runtime.reader = SimpleNamespace(
            reader=SimpleNamespace(recognizer=runtime.baseline), skip_detector=False
        )
        runtime.machine_id = 1
        runtime._read = Mock(
            side_effect=[("10", 0.9), RuntimeError("candidate failed")]
        )
        with self.assertRaisesRegex(RuntimeError, "candidate failed"):
            runtime.recognize_region(np.zeros((4, 4), np.uint8), "region1")
        self.assertIs(runtime.reader.reader.recognizer, runtime.baseline)
        self.assertFalse(runtime.reader.skip_detector)

    def test_untrained_region7_never_uses_numeric_candidate(self):
        runtime = ConservativeEasyOCR.__new__(ConservativeEasyOCR)
        runtime.lock = threading.RLock()
        runtime.baseline, runtime.candidate = object(), object()
        runtime.reader = SimpleNamespace(
            reader=SimpleNamespace(recognizer=runtime.baseline), skip_detector=False
        )
        runtime.machine_id = 1
        runtime._read = Mock(return_value=("12", 0.8))
        self.assertEqual(
            runtime.recognize_region(np.zeros((4, 4), np.uint8), "region7"), ("12", 0.8)
        )
        self.assertEqual(runtime._read.call_count, 1)
        self.assertEqual(runtime.last_decision["source"], "original_untrained_region")

    def test_nonfinite_model_output_is_not_treated_as_a_confident_blank(self):
        runtime = SceneNumericOCR.__new__(SceneNumericOCR)
        runtime.model = None
        runtime.characters = "+-0123456789. "
        runtime.inference_batches = 0
        runtime.input_name = "image"
        runtime.session = SimpleNamespace(
            run=Mock(return_value=[np.full((1, 5, 15), np.nan)])
        )
        with self.assertRaisesRegex(RuntimeError, "Non-finite"):
            runtime.recognize_regions({"ASP": np.zeros((4, 4, 3), np.uint8)})

    def test_single_numeric_uses_one_model_for_each_region_including_blank(self):
        runtime = SingleNumericEasyOCR.__new__(SingleNumericEasyOCR)
        runtime.lock = threading.RLock()
        runtime.baseline, runtime.candidate = object(), object()
        runtime.reader = SimpleNamespace(reader=SimpleNamespace(recognizer=None))
        paths = []

        def read(image, allowlist):
            paths.append(
                (runtime.reader.reader.recognizer, runtime.reader.skip_detector)
            )
            return "", 0.0

        runtime._read = read
        for region in ("region6", "region7", "region2"):
            self.assertEqual(runtime.recognize_region(None, region), ("", 0.0))
            self.assertEqual(runtime.last_decision, {})
        self.assertEqual(
            paths,
            [
                (runtime.candidate, True),
                (runtime.baseline, False),
                (runtime.candidate, True),
            ],
        )

    def test_multi_value_layout_gate_separates_2d_setting_panels_from_single_numbers(
        self,
    ):
        single = np.zeros((72, 196), dtype=np.uint8)
        single[18:56, 74:82] = 255  # first '1'
        single[18:56, 98:106] = 255  # second '1' (16 px gap, aligned baseline)
        self.assertFalse(has_multi_value_layout(single))

        negative = np.zeros((72, 196), dtype=np.uint8)
        negative[34:39, 58:70] = 255  # minus sign
        negative[18:56, 76:96] = 255
        negative[18:56, 102:122] = 255
        self.assertFalse(has_multi_value_layout(negative))

        ramp_two = np.zeros((66, 153), dtype=np.uint8)
        ramp_two[44:62, 6:18] = 255  # bottom-left '0'
        ramp_two[6:24, 96:118] = 255  # top-right '60'
        self.assertTrue(has_multi_value_layout(ramp_two))

        trapezoid_three = np.zeros((75, 196), dtype=np.uint8)
        trapezoid_three[48:68, 8:52] = 255  # bottom-left '350'
        trapezoid_three[14:34, 58:106] = (
            255  # top-center '700+' (small x-gap, large y-jump)
        )
        trapezoid_three[48:68, 128:176] = 255  # bottom-right '600'
        self.assertTrue(has_multi_value_layout(trapezoid_three))

    def test_single_numeric_enables_craft_for_multi_value_panels_and_cde_fallback(self):
        runtime = SingleNumericEasyOCR.__new__(SingleNumericEasyOCR)
        runtime.lock = threading.RLock()
        runtime.baseline, runtime.candidate = object(), object()
        runtime.reader = SimpleNamespace(
            reader=SimpleNamespace(recognizer=runtime.baseline), skip_detector=False
        )
        calls = []

        def fake_read(image, allowlist):
            calls.append(
                (runtime.reader.reader.recognizer, runtime.reader.skip_detector)
            )
            if len(calls) == 1:
                return "28 36", 0.96
            if len(calls) == 2:
                return "10.8", 0.99
            return "10.82", 0.95

        runtime._read = fake_read

        panel = np.zeros((72, 196), dtype=np.uint8)
        panel[46:66, 8:36] = 255
        panel[8:28, 140:172] = 255
        self.assertEqual(runtime.recognize_region(panel, "region2"), ("28 36", 0.96))

        cde = np.full((28, 95), 255, dtype=np.uint8)
        cde[4:24, 8:88] = 0
        self.assertTrue(cde_needs_detector_fallback(cde, "10.8"))
        self.assertFalse(cde_needs_detector_fallback(cde, "0.00"))
        self.assertFalse(cde_needs_detector_fallback(np.zeros((28, 95), np.uint8), ""))
        self.assertEqual(runtime.recognize_region(cde, "region6"), ("10.82", 0.95))

        self.assertEqual(
            calls,
            [
                (runtime.candidate, False),  # multi-value panel uses CRAFT + candidate
                (runtime.candidate, True),  # CDE starts with fast whole-ROI
                (
                    runtime.candidate,
                    False,
                ),  # truncated '10.8' falls back to CRAFT + candidate
            ],
        )
        self.assertIs(runtime.reader.reader.recognizer, runtime.baseline)
        self.assertFalse(runtime.reader.skip_detector)

    def test_single_numeric_rejects_malformed_transition_strings_into_review_decision(
        self,
    ):
        runtime = SingleNumericEasyOCR.__new__(SingleNumericEasyOCR)
        runtime.lock = threading.RLock()
        runtime.baseline, runtime.candidate = object(), object()
        runtime.reader = SimpleNamespace(
            reader=SimpleNamespace(recognizer=runtime.baseline), skip_detector=False
        )
        for text, region in [
            ("0", "region1"),
            ("-35", "region2"),
            ("350 700+ 600", "region3"),
            ("10.82", "region6"),
        ]:
            self.assertTrue(machine12_numeric_valid(text, region))
        for bad, region in [
            ("--10", "region2"),
            ("00", "region1"),
            ("35-", "region2"),
            ("10.8", "region6"),
            ("1..42", "region6"),
            ("042", "region6"),
        ]:
            self.assertFalse(machine12_numeric_valid(bad, region))

        cde = np.full((28, 95), 255, dtype=np.uint8)
        cde[4:24, 8:88] = 0
        self.assertFalse(is_visibly_blank_panel(cde, "region6"))
        self.assertTrue(
            is_visibly_blank_panel(np.zeros((72, 196), np.uint8), "region5")
        )

        runtime._read = Mock(side_effect=[("1..42", 0.91), ("1..42", 0.88)])
        out, conf = runtime.recognize_region(cde, "region6")
        self.assertEqual(runtime._read.call_count, 2)
        self.assertEqual((out, conf), ("", 0.91))
        self.assertTrue(runtime.last_decision["needs_review"])
        self.assertEqual(runtime.last_decision["raw_text"], "1..42")
        self.assertEqual(runtime.last_decision["reason"], "invalid_format")

    def test_stage_latching_keeps_ultrasound_active_after_banner_fades_and_until_next_stage(
        self,
    ):
        class FakeNumeric:
            last_decision = {}
            last_call_count = 1

            def recognize_region(self, image, region, allowlist):
                return ("38" if image.any() else "25 60"), 0.98

        with tempfile.TemporaryDirectory() as folder:
            hdr_dir = Path(folder)
            import cv2

            tmpl = np.zeros((20, 40), dtype=np.uint8)
            tmpl[4:16, 6:34] = 255
            cv2.imwrite(str(hdr_dir / "region5.png"), tmpl)

            processor = OCRProcessor(
                {"region5": [1, 2, 15, 18, 19, 22, 25]},
                {"region5": [0, 0, 40, 20]},
                {},
                header_template_dir=hdr_dir,
                ocr_runtime=FakeNumeric(),
                exact_cache_regions=["region5"],
                latch_stage=True,
                emit_blank_deactivate=True,
            )
            with (
                patch(
                    "surgery_analysis_process.binarize",
                    side_effect=lambda img: img[:, :, 0],
                ),
                patch("surgery_analysis_process.is_single_digit", return_value=False),
            ):
                f0 = np.zeros((60, 80, 3), np.uint8)
                f0[0:20, 0:40] = tmpl[:, :, None]
                # Frame 0: mid-surgery clip before any banner (pattern_id=None), header visible -> active!
                processor.process_frame(
                    f0, 0, {"region5": [0, 20, 80, 60]}, {"STAGE": {"pattern_id": None}}
                )
                # Frame 1: Chop (19) banner appears
                f1 = f0.copy()
                f1[25:55, 10:60] = 255
                processor.process_frame(
                    f1, 1, {"region5": [0, 20, 80, 60]}, {"STAGE": {"pattern_id": 19}}
                )
                # Frame 2: Banner fades out (pattern_id=None) -> stays active via latched Chop (19)!
                f2 = f0.copy()
                processor.process_frame(
                    f2, 2, {"region5": [0, 20, 80, 60]}, {"STAGE": {"pattern_id": None}}
                )
                # Frame 3: Cortex (24) banner appears -> non-phaco stage deactivates region5!
                processor.process_frame(
                    f2, 3, {"region5": [0, 20, 80, 60]}, {"STAGE": {"pattern_id": 24}}
                )

            self.assertEqual(
                [
                    (g["source_frame"], g["ocr_text"])
                    for g in processor.multi_digit_groups["region5"]
                ],
                [(0, "25 60"), (1, "38"), (2, "25 60")],
            )
            self.assertEqual(
                [
                    (d["frame"], d["type"])
                    for d in processor.single_digit_results["region5"]
                ],
                [(3, "deactivate")],
            )

    def test_fine_region6_threshold_catches_single_decimal_step_without_changing_region1(
        self,
    ):
        calls = []

        class FakeNumeric:
            last_decision = {}
            last_call_count = 1

            def recognize_region(self, image, region, allowlist):
                calls.append(region)
                return ("3.22" if image[10, 10] else "3.20"), 0.99

        processor = OCRProcessor(
            {},
            {},
            {},
            ocr_runtime=FakeNumeric(),
            exact_cache_regions=["region1", "region6"],
            exact_change_regions=[],
            region_diff_thresholds={"region6": 0.002},
        )
        with (
            patch(
                "surgery_analysis_process.binarize",
                side_effect=lambda img: img[:, :, 0],
            ),
            patch("surgery_analysis_process.is_single_digit", return_value=False),
        ):
            base = np.zeros((28, 95, 3), np.uint8)
            processor.process_frame(
                base, 0, {"region1": [0, 0, 95, 28], "region6": [0, 0, 95, 28]}
            )
            # Change 10 pixels out of 2,660 (diff = 0.00376: >= 0.002 for region6, < 0.01 for region1)
            step = base.copy()
            step[10, 10:20] = 255
            processor.process_frame(
                step, 1, {"region1": [0, 0, 95, 28], "region6": [0, 0, 95, 28]}
            )
        self.assertEqual(calls, ["region1", "region6", "region6"])
        self.assertEqual(
            [g["ocr_text"] for g in processor.multi_digit_groups["region6"]],
            ["3.20", "3.22"],
        )

    def test_blank_panel_emits_deactivate_and_allows_same_value_reappearance_on_machine12(
        self,
    ):
        class FakeNumeric:
            last_decision = {}
            last_call_count = 1

            def recognize_region(self, image, region, allowlist):
                return ("38" if image.any() else ""), 0.99

        processor = OCRProcessor(
            {},
            {},
            {},
            ocr_runtime=FakeNumeric(),
            exact_cache_regions=["region5"],
            emit_blank_deactivate=True,
        )
        with (
            patch(
                "surgery_analysis_process.binarize",
                side_effect=lambda img: img[:, :, 0],
            ),
            patch("surgery_analysis_process.is_single_digit", return_value=False),
        ):
            lit = np.zeros((32, 64, 3), np.uint8)
            lit[6:26, 12:36] = 255
            dark = np.zeros((32, 64, 3), np.uint8)
            for idx, frame in enumerate([lit, dark, lit]):
                processor.process_frame(frame, idx, {"region5": [0, 0, 64, 32]})
        self.assertEqual(
            [g["source_frame"] for g in processor.multi_digit_groups["region5"]],
            [0, 2],
        )
        self.assertEqual(
            [
                (d["frame"], d["type"])
                for d in processor.single_digit_results["region5"]
            ],
            [(1, "deactivate")],
        )

    def test_transition_invalid_format_logs_review_without_false_deactivate_or_lost_next_frame(
        self,
    ):
        seq = iter(
            [
                ("2.46", 0.98, {}),
                (
                    "",
                    0.85,
                    {
                        "source": "single_invalid_format",
                        "raw_text": "2.4",
                        "needs_review": True,
                        "reason": "invalid_format",
                    },
                ),
                ("2.51", 0.97, {}),
            ]
        )

        class FakeNumeric:
            last_call_count = 1

            def __init__(self):
                self.last_decision = {}

            def recognize_region(self, image, region, allowlist):
                text, conf, dec = next(seq)
                self.last_decision = dec
                return text, conf

        processor = OCRProcessor(
            {},
            {},
            {},
            ocr_runtime=FakeNumeric(),
            exact_cache_regions=["region6"],
            region_diff_thresholds={"region6": 0.002},
            emit_blank_deactivate=True,
        )
        with (
            patch(
                "surgery_analysis_process.binarize",
                side_effect=lambda img: img[:, :, 0],
            ),
            patch("surgery_analysis_process.is_single_digit", return_value=False),
        ):
            f0 = np.zeros((28, 95, 3), np.uint8)
            f1 = f0.copy()
            f1[4:14, 10:20] = 255  # 100 px diff vs f0 -> triggers (rejected '2.4')
            f2 = f1.copy()
            f2[4, 20:22] = (
                255  # Only 2 px diff vs f1 (< 0.002), but 102 px vs f0 -> STILL triggers!
            )
            for idx, frame in enumerate([f0, f1, f2]):
                processor.process_frame(frame, idx, {"region6": [0, 0, 95, 28]})

        self.assertEqual(
            [
                (g["source_frame"], g["ocr_text"])
                for g in processor.multi_digit_groups["region6"]
            ],
            [(0, "2.46"), (2, "2.51")],
        )
        self.assertEqual(processor.single_digit_results["region6"], [])
        self.assertEqual(len(processor.review_results), 1)
        self.assertEqual(processor.review_results[0]["raw_text"], "2.4")

    def bundle(self, root):
        (root / "weights.pth").write_bytes(b"fixture")
        manifest = {
            "schema_version": 1,
            "version": "fixture",
            "artifacts": {
                "machine12": {
                    "file": "weights.pth",
                    "sha256": file_sha256(root / "weights.pth"),
                }
            },
        }
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    def test_auto_without_bundle_preserves_legacy(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(
                resolve_ocr_profile(1, "auto", folder), ("legacy", None, None)
            )

    def test_single_numeric_bundle_requires_explicit_versioned_route(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = self.bundle(root)
            manifest.update(schema_version=2, machine12_route="single_numeric")
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(
                resolve_ocr_profile(1, "auto", root)[2]["machine12_route"],
                "single_numeric",
            )
            for version, route in ((1, "single_numeric"), (2, None), (2, "unknown")):
                manifest.update(schema_version=version, machine12_route=route)
                path.write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "machine12_route"):
                    load_bundle(root)

    def test_explicit_enhanced_never_silently_falls_back(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "install_ocr_bundle"):
                resolve_ocr_profile(1, "enhanced", folder)

    def test_corrupt_auto_bundle_is_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.bundle(root)
            (root / "weights.pth").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                resolve_ocr_profile(1, "auto", root)

    def test_manifest_cannot_escape_bundle_root(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = self.bundle(root)
            manifest["artifacts"]["machine12"]["file"] = "../outside.pth"
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "escapes"):
                load_bundle(root)

    def test_install_is_idempotent_and_rechecks_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source"
            source.mkdir()
            self.bundle(source)
            first = install(source, root / "installed")
            second = install(source, root / "installed")
            self.assertEqual(first, second)
            self.assertEqual(len(list((root / "installed").glob("*.pth"))), 1)

    def test_split_multi_value_boxes_sorts_staggered_2d_panels_left_to_right(self):
        trapezoid = np.zeros((75, 196), dtype=np.uint8)
        trapezoid[48:68, 8:50] = 255  # bottom-left '350'
        trapezoid[14:34, 58:96] = 255  # top-center '700'
        trapezoid[19:29, 100:110] = 255  # top-center '+' merged with '700'
        trapezoid[48:68, 132:178] = 255  # bottom-right '600'
        boxes = split_multi_value_boxes(trapezoid)
        self.assertEqual(len(boxes), 3)
        self.assertLess(boxes[0][0], boxes[1][0])
        self.assertLess(boxes[1][0], boxes[2][0])
        self.assertGreaterEqual(boxes[1][2], 110)

        negative = np.zeros((72, 196), dtype=np.uint8)
        negative[34:39, 58:70] = 255
        negative[18:56, 76:96] = 255
        negative[18:56, 102:122] = 255
        neg_boxes = split_multi_value_boxes(negative)
        self.assertEqual(len(neg_boxes), 1)
        self.assertLessEqual(neg_boxes[0][0], 58)
        self.assertGreaterEqual(neg_boxes[0][2], 122)

    def test_machine12_onnx_batches_multi_value_rgb_crops_and_lazily_falls_back_for_bss(
        self,
    ):
        chars = "+-0123456789. "

        def encode_token(token):
            steps = [0]
            for ch in token:
                steps.extend([chars.index(ch) + 1, 0])
            probs = np.zeros((max(len(steps), 12), len(chars) + 1), dtype=np.float32)
            for idx, cls_id in enumerate(steps):
                probs[idx, cls_id] = 0.99
            for idx in range(len(steps), probs.shape[0]):
                probs[idx, 0] = 0.99
            return probs

        runtime = Machine12ONNXOCR.__new__(Machine12ONNXOCR)
        runtime.lock = threading.RLock()
        runtime.characters = chars
        runtime.downscale = "cubic"
        runtime.model = None
        runtime._bss_reader = None
        runtime.device = "cpu"
        runtime.inference_batches = 0
        runtime.last_call_count = 0
        runtime.last_decision = {}
        runtime.input_name = "x"
        batch_shapes = []

        def fake_run(_outs, feed):
            arr = feed["x"]
            batch_shapes.append(arr.shape)
            if arr.shape[0] == 3:
                return [
                    np.stack(
                        [encode_token("350"), encode_token("700+"), encode_token("600")]
                    )
                ]
            return [encode_token("1..42")[None, ...]]

        runtime.session = SimpleNamespace(run=fake_run)
        runtime._read_bss_fallback = Mock(return_value=("85", 0.93))

        panel_bgr = np.zeros((75, 196, 3), dtype=np.uint8)
        panel_bgr[48:68, 8:50] = 255
        panel_bgr[14:34, 58:110] = 255
        panel_bgr[48:68, 132:178] = 255
        text, conf = runtime.recognize_region(panel_bgr, "region3")
        self.assertEqual(text, "350 700+ 600")
        self.assertGreater(conf, 0.95)
        self.assertEqual(batch_shapes, [(3, 3, 48, 320)])
        self.assertIsNone(runtime._bss_reader)

        # Blank panel short-circuits before ONNX session run
        blank_bgr = np.zeros((72, 196, 3), dtype=np.uint8)
        self.assertEqual(runtime.recognize_region(blank_bgr, "region5"), ("", 1.0))
        self.assertEqual(len(batch_shapes), 1)

        # Invalid transition string diverts to review decision
        cde_bgr = np.full((28, 95, 3), 255, dtype=np.uint8)
        cde_bgr[4:24, 8:88] = 0
        self.assertEqual(runtime.recognize_region(cde_bgr, "region6")[0], "")
        self.assertTrue(runtime.last_decision["needs_review"])
        self.assertEqual(runtime.last_decision["raw_text"], "1..42")

        # BSS region7 delegates exclusively to lazy fallback reader
        self.assertEqual(runtime.recognize_region(panel_bgr, "region7"), ("85", 0.93))
        runtime._read_bss_fallback.assert_called_once()

    def test_ocr_processor_passes_rgb_crop_when_runtime_declares_uses_rgb_crop(self):
        seen = []

        class FakeRGBONNX:
            uses_rgb_crop = True
            accepts_binary_mask = True
            handles_retries = True
            last_decision = {}
            last_call_count = 1

            def recognize_region(self, image, region, allowlist, binary_mask=None):
                seen.append((region, image.ndim, binary_mask is not None))
                return "24", 0.99

        processor = OCRProcessor(
            {},
            {},
            {},
            ocr_runtime=FakeRGBONNX(),
            exact_cache_regions=["region2"],
        )
        with (
            patch(
                "surgery_analysis_process.binarize",
                side_effect=lambda img: img[:, :, 0],
            ),
            patch("surgery_analysis_process.is_single_digit", return_value=False),
        ):
            frame = np.zeros((40, 80, 3), dtype=np.uint8)
            frame[8:32, 16:64] = (40, 180, 255)
            processor.process_frame(
                frame, 0, {"region2": [0, 0, 80, 40], "region7": [0, 0, 80, 40]}
            )
        self.assertEqual(paddle_crop_input(frame).shape, (3, 48, 320))
        self.assertEqual(seen, [("region2", 3, True), ("region7", 2, True)])

    def test_onnx_numeric_bundle_schema_and_build_tool(self):
        from tools import build_ocr_bundle

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            m3_src = root / "m3_bundle"
            m3_src.mkdir()
            (m3_src / "m3.onnx").write_bytes(b"m3-onnx")
            m3_manifest = {
                "schema_version": 2,
                "version": "prev",
                "scene_characters": "+-0123456789. ",
                "machine12_route": "onnx_numeric",
                "artifacts": {
                    "machine12_onnx": {
                        "file": "m3.onnx",
                        "sha256": file_sha256(m3_src / "m3.onnx"),
                    },
                    "machine3_onnx": {
                        "file": "m3.onnx",
                        "sha256": file_sha256(m3_src / "m3.onnx"),
                    },
                },
                "machine3_training_samples": 428,
            }
            (m3_src / "manifest.json").write_text(
                json.dumps(m3_manifest), encoding="utf-8"
            )
            m12_onnx = root / "tiny.onnx"
            m12_onnx.write_bytes(b"m12-onnx")
            ev = root / "evidence.json"
            ev.write_text("{}", encoding="utf-8")
            built = root / "built"
            build_ocr_bundle.main(
                [
                    "--machine12-weights",
                    str(m12_onnx),
                    "--machine12-route",
                    "onnx_numeric",
                    "--machine12-evidence",
                    str(ev),
                    "--machine3-bundle",
                    str(m3_src),
                    "--version",
                    "test.onnx.1",
                    "--output",
                    str(built),
                ]
            )
            profile, _, loaded = resolve_ocr_profile(1, "enhanced", built)
            self.assertEqual(profile, "enhanced")
            self.assertEqual(loaded["machine12_route"], "onnx_numeric")
            self.assertIn("machine12_onnx", loaded["artifacts"])
            self.assertNotIn("machine12", loaded["artifacts"])

    def test_area_downscale_keeps_thin_strokes_stable_and_leaves_upscaling_alone(self):
        def stroke_peak_spread(mode):
            peaks = []
            for row in range(10, 65):
                crop = np.zeros((75, 196, 3), dtype=np.uint8)
                crop[row, 20:170] = 255
                peaks.append(
                    float(paddle_crop_input(crop, downscale=mode)[0, :, 40].max())
                )
            return max(peaks) - min(peaks)

        self.assertLess(stroke_peak_spread("area"), stroke_peak_spread("cubic") / 2)
        small = np.random.default_rng(0).integers(0, 255, (30, 60, 3), dtype=np.uint8)
        np.testing.assert_array_equal(
            paddle_crop_input(small), paddle_crop_input(small, downscale="area")
        )
        tall = np.random.default_rng(1).integers(0, 255, (75, 196, 3), dtype=np.uint8)
        np.testing.assert_array_equal(
            paddle_crop_input(tall), paddle_crop_input(tall, downscale="cubic")
        )
        self.assertFalse(
            np.array_equal(
                paddle_crop_input(tall), paddle_crop_input(tall, downscale="area")
            )
        )

    def test_machine12_downscale_travels_from_build_tool_to_recognizer_input(self):
        from tools import build_ocr_bundle

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            m3_src = root / "m3_bundle"
            m3_src.mkdir()
            (m3_src / "m3.onnx").write_bytes(b"m3-onnx")
            sha = file_sha256(m3_src / "m3.onnx")
            (m3_src / "manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "version": "prev",
                        "scene_characters": "+-0123456789. ",
                        "machine12_route": "onnx_numeric",
                        "artifacts": {
                            "machine12_onnx": {"file": "m3.onnx", "sha256": sha},
                            "machine3_onnx": {"file": "m3.onnx", "sha256": sha},
                        },
                    }
                ),
                encoding="utf-8",
            )
            (root / "tiny.onnx").write_bytes(b"m12-onnx")
            (root / "evidence.json").write_text("{}", encoding="utf-8")
            build_ocr_bundle.main(
                [
                    "--machine12-weights",
                    str(root / "tiny.onnx"),
                    "--machine12-route",
                    "onnx_numeric",
                    "--machine12-downscale",
                    "area",
                    "--machine12-evidence",
                    str(root / "evidence.json"),
                    "--machine3-bundle",
                    str(m3_src),
                    "--version",
                    "test.onnx.2",
                    "--output",
                    str(root / "built"),
                ]
            )
            _, _, built = resolve_ocr_profile(1, "enhanced", root / "built")
            self.assertEqual(built["machine12_downscale"], "area")
            _, _, previous = resolve_ocr_profile(1, "enhanced", m3_src)
            self.assertNotIn("machine12_downscale", previous)
            broken = json.loads((m3_src / "manifest.json").read_text(encoding="utf-8"))
            broken["machine12_downscale"] = "nearest"
            (m3_src / "manifest.json").write_text(json.dumps(broken), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "machine12_downscale"):
                resolve_ocr_profile(1, "enhanced", m3_src)

        runtime = Machine12ONNXOCR.__new__(Machine12ONNXOCR)
        runtime.lock = threading.RLock()
        runtime.characters = "+-0123456789. "
        runtime.model = None
        runtime.inference_batches = 0
        runtime.input_name = "x"
        fed = []

        def fake_run(_outs, feed):
            fed.append(feed["x"])
            probs = np.zeros((1, 12, 15), dtype=np.float32)
            probs[:, :, 0] = 0.99
            return [probs]

        runtime.session = SimpleNamespace(run=fake_run)
        crop = np.random.default_rng(2).integers(0, 255, (75, 196, 3), dtype=np.uint8)
        mask = np.zeros((75, 196), dtype=np.uint8)
        mask[20:55, 60:130] = 255
        for mode in ("cubic", "area"):
            runtime.downscale = mode
            runtime.recognize_region(crop, "region6", binary_mask=mask)
            np.testing.assert_array_equal(
                fed[-1][0], paddle_crop_input(crop, downscale=mode)
            )

    def test_prescan_machine_type_and_dark_bss_short_circuit(self):
        import run_pipeline as pipeline

        class FakeProbeCap:
            def __init__(self):
                self.pos = 0
                self.reads = 0

            def isOpened(self):
                return True

            def get(self, _prop):
                return 10000

            def set(self, _prop, val):
                self.pos = int(val)

            def read(self):
                self.reads += 1
                frm = np.full(
                    (10, 10, 3), 255 if 4400 <= self.pos <= 4600 else 0, np.uint8
                )
                self.pos += 1
                return True, frm

            def release(self):
                pass

        class FakeDetector:
            anchors = [{"machine_id": 2}]
            consecutive_votes = 5
            _streak = 0

            def reset(self):
                self._streak = 0

            def update(self, frm):
                if frm[0, 0, 0] == 255:
                    self._streak += 1
                    return 2 if self._streak >= 5 else None
                self._streak = 0
                return None

        fake_cap = FakeProbeCap()
        det = FakeDetector()
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(pipeline.cv2, "VideoCapture", return_value=fake_cap),
        ):
            vid = Path(folder) / "unmapped.mp4"
            vid.write_bytes(b"mp4")
            self.assertEqual(pipeline._prescan_machine_type(vid, det), 2)
            self.assertLessEqual(fake_cap.reads, 8)
            self.assertEqual(det._streak, 0)

        runtime = Machine12ONNXOCR.__new__(Machine12ONNXOCR)
        runtime._bss_reader = None
        runtime._bss_lock = threading.Lock()
        runtime.device = "cpu"
        runtime.last_call_count = 0
        fake_bss = Mock()
        fake_bss.recognize.return_value = ("100", 0.96)
        runtime._ensure_bss_reader = Mock(return_value=fake_bss)

        dark_bss = np.zeros((26, 59), dtype=np.uint8)
        self.assertEqual(runtime._read_bss_fallback(dark_bss, None), ("", 1.0))
        runtime._ensure_bss_reader.assert_not_called()

        lit_bss = np.zeros((26, 59), dtype=np.uint8)
        lit_bss[4:20, 10:30] = 255
        self.assertEqual(runtime._read_bss_fallback(lit_bss, None), ("100", 0.96))
        runtime._ensure_bss_reader.assert_called_once()


class ScalarAndTrainingTests(unittest.TestCase):
    def test_stage_suppression_is_reported_without_changing_visible_value_labels(self):
        stages = {
            "regions": {"STAGE": [{"pattern": 1, "start_frame": 0, "end_frame": 4}]}
        }
        rules = {"region4": [1, 2, 15]}
        self.assertTrue(stage_rule_allows(stages, rules, "region4", 4))
        self.assertFalse(stage_rule_allows(stages, rules, "region4", 5))
        self.assertTrue(stage_rule_allows(stages, rules, "region6", 5))

    def test_comparison_rejects_duplicate_stems_and_path_shaped_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plan.json"
            rows = [
                {"video_id": "a", "machine_id": 1, "source_path": "/one/clip.mp4"},
                {"video_id": "b", "machine_id": 2, "source_path": "/two/clip.mp4"},
            ]
            path.write_text(json.dumps(rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_plan(path)
            rows = [
                {
                    "video_id": "../escape",
                    "machine_id": 1,
                    "source_path": "/one/clip.mp4",
                }
            ]
            path.write_text(json.dumps(rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "filename-safe"):
                load_plan(path)

    def test_unknown_scene_field_is_rejected_even_when_blank(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            scalar_valid("", "unconfigured")

    def test_saved_timeline_expands_cache_matches_and_blank_boundaries(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "roi.jsonl"
            rows = [
                {
                    "type": "multi_digit_group",
                    "source_frame": 0,
                    "matched_frames": [0, 4],
                    "ocr_text": "0",
                },
                {"type": "single_digit", "frame": 2, "ocr_text": "10"},
                {"type": "deactivate", "frame": 5, "ocr_text": "(Deactivated)"},
            ]
            path.write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
            )
            timeline = value_timeline(path)
            self.assertEqual(
                [value_at(timeline, f) for f in [0, 1, 2, 3, 4, 5, 6]],
                ["0", "0", "10", "10", "0", "", ""],
            )

    def test_pipeline_comparison_reports_gains_losses_and_blank_hallucinations(self):
        rows = [
            {"id": "gain", "label": "-10", "legacy": "10", "enhanced": "-10"},
            {"id": "loss", "label": "0", "legacy": "0", "enhanced": ""},
            {"id": "blank", "label": "", "legacy": "1", "enhanced": ""},
        ]
        result = metrics(rows)
        self.assertEqual(result["improved"], ["gain", "blank"])
        self.assertEqual(result["regressed"], ["loss"])
        self.assertEqual(result["legacy"]["blank_false_positives"], 1)

    def test_formats_do_not_construct_missing_sign_or_decimal(self):
        for text, region in [
            ("--10", "PEL"),
            ("220", "INCISION"),
            ("120", "CDE"),
            ("1.5", "IOP"),
        ]:
            self.assertFalse(scalar_valid(text, region))
        for text, region in [
            ("", "ASP"),
            ("0", "ASP"),
            ("-0.4", "INFLOW"),
            ("31", "INFLOW"),
            ("0.00", "CDE"),
        ]:
            self.assertTrue(scalar_valid(text, region))

    def test_scene_preprocessing_keeps_bgr_and_padding(self):
        image = np.zeros((20, 40, 3), np.uint8)
        image[:, :, 2] = 255
        tensor = scene_input(image)
        self.assertEqual(tensor.shape, (3, 48, 320))
        self.assertEqual(tensor[0, 0, 0], -1)
        self.assertEqual(tensor[2, 0, 0], 1)
        self.assertEqual(tensor[:, :, 96:].sum(), 0)

    def test_ctc_duplicate_collapse_preserves_repeated_digits_separated_by_blank(self):
        scores = np.eye(3, dtype=np.float32)[[1, 1, 0, 1, 2]]
        self.assertEqual(decode_scene(scores, "12")[0], "112")

    def test_combined_training_has_no_claimed_independent_test(self):
        rows = [
            {"id": str(i), "time_partition": part, "image_sha256": str(i)}
            for i, part in enumerate(["train", "train", "val", "purged_gap"])
        ]
        train, val, test = scene_partitions(rows, "combined")
        self.assertEqual((len(train), len(val), len(test)), (2, 1, 0))


if __name__ == "__main__":
    unittest.main()
