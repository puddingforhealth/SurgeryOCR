"""Weak-point harvesting, labelling and dataset rules for the Machine 1/2 recognizer."""

import json
from pathlib import Path
import random
import tempfile
import unittest

import cv2
import numpy as np

from tools import ocr_weakness as weakness


def panel_with(text_boxes):
    image = np.zeros((75, 196, 3), dtype=np.uint8)
    image[:] = (120, 40, 10)
    for x1, x2 in text_boxes:
        image[25:50, x1:x2] = 255
    return image


class SamplingTests(unittest.TestCase):
    def test_segments_are_runs_of_one_value_filtered_by_length(self):
        timeline = ([10, 12, 40, 100], ["60", "61", "", "38"])
        self.assertEqual(
            weakness.value_segments(timeline, 130, min_frames=6),
            [(12, 40, "61"), (40, 100, ""), (100, 130, "38")],
        )
        self.assertEqual(
            weakness.value_segments(timeline, 130, min_frames=1, max_frames=5),
            [(10, 12, "60")],
        )

    def test_quota_is_spread_over_videos_and_frames_stay_inside_segments(self):
        segments = {
            (2, "region3", "110"): [("a", i * 100, i * 100 + 50) for i in range(20)]
            + [("b", 0, 9), ("c", 5, 6)]
        }
        targets = weakness.pick_targets(
            segments, lambda key: 4, random.Random(1), frames_per_segment=3
        )
        self.assertEqual({t["vid"] for t in targets}, {"a", "b", "c"})
        self.assertEqual({t["stored"] for t in targets}, {"110"})
        for target in targets:
            if target["vid"] == "b":
                self.assertIn(target["frame"], range(0, 9))
            if target["vid"] == "c":
                self.assertEqual(target["frame"], 5)
        self.assertEqual(len(targets), len({(t["vid"], t["frame"]) for t in targets}))

    def test_doubt_orders_disagreement_above_plain_agreement(self):
        agreed = {
            "read": "90",
            "read_conf": 0.99,
            "alt": "90",
            "alt_conf": 0.99,
            "stored": "90",
        }
        flipped = {
            "read": "110",
            "read_conf": 0.95,
            "alt": "10",
            "alt_conf": 0.9,
            "stored": "110",
        }
        shaky = {"read": "", "read_conf": 0.4, "stored": "7"}
        self.assertEqual(weakness.doubt(agreed, {"90"}), ([], 0))
        self.assertEqual(weakness.doubt(agreed), (["unseen_value"], 1))
        self.assertEqual(weakness.doubt(flipped, {"110"}), (["readers_disagree"], 3))
        self.assertEqual(
            weakness.doubt(shaky),
            (["differs_from_stored", "blank_on_value"], 4),
        )

    def test_labelling_queue_takes_doubtful_crops_first_and_caps_repeats(self):
        rows = [
            {
                "image": f"easy{i}",
                "machine": 2,
                "region": "region3",
                "read": "90",
                "score": 0,
            }
            for i in range(30)
        ] + [
            {
                "image": f"hard{i}",
                "machine": 2,
                "region": "region3",
                "read": str(i),
                "score": 6,
            }
            for i in range(5)
        ]
        chosen = weakness.choose_for_labelling(rows, 8, random.Random(0))
        names = [r["image"] for r in chosen]
        self.assertEqual(sorted(names[:5]), [f"hard{i}" for i in range(5)])
        self.assertEqual(len(names), 8)
        everything = weakness.choose_for_labelling(rows, 100, random.Random(0))
        self.assertEqual(sum(r["read"] == "90" for r in everything), 6)


class LabellingTests(unittest.TestCase):
    def test_sheet_answer_needs_every_cell_exactly_once(self):
        self.assertEqual(
            weakness.parse_sheet_answer("#40=110\n41 = BLANK\n#42=?\n43=0 90", 40, 44),
            {40: "110", 41: "BLANK", 42: "?", 43: "0 90"},
        )
        self.assertIsNone(weakness.parse_sheet_answer("40=110\n41=5", 40, 43))
        self.assertIsNone(weakness.parse_sheet_answer("40=110\n40=10\n41=5", 40, 42))
        self.assertIsNone(weakness.parse_sheet_answer("40=11O\n41=5", 40, 42))

    def test_label_needs_a_reader_or_a_second_transcription_to_agree(self):
        row = {"read": "10", "alt": None, "stored": "110"}
        self.assertEqual(
            weakness.accept_label(["110"], row), ("110", "transcription+reader")
        )
        self.assertEqual(
            weakness.accept_label(["0 90"], {"read": "090", "stored": None}),
            ("0 90", "transcription+reader"),
        )
        self.assertEqual(
            weakness.accept_label(["117"], row), (None, "needs_second_transcription")
        )
        self.assertEqual(
            weakness.accept_label(["117", "117"], row), ("117", "transcription_x2")
        )
        self.assertEqual(
            weakness.accept_label(["117", "111"], row),
            (None, "transcriptions_disagree"),
        )
        self.assertEqual(weakness.accept_label(["110", "?"], row), (None, "unreadable"))
        self.assertEqual(
            weakness.accept_label([""], {"read": "", "stored": "5"}),
            ("", "transcription+reader"),
        )

    def test_sheet_shows_anonymous_ids_and_keeps_cells_apart(self):
        bright = np.full((75, 196, 3), 255, dtype=np.uint8)
        sheet = weakness.build_sheet([(7, bright), (8, bright)])
        columns = np.flatnonzero((sheet == 255).all(axis=2).any(axis=0))
        gaps = np.flatnonzero(np.diff(columns) > 1)
        self.assertEqual(len(gaps), 1)
        self.assertLessEqual(columns[gaps[0]] - columns[0] + 1, weakness.CELL_W)
        self.assertEqual(
            sheet.shape[1],
            weakness.SHEET_COLUMNS * (weakness.CELL_W + weakness.CELL_PAD)
            + weakness.CELL_PAD,
        )


class DatasetTests(unittest.TestCase):
    def test_existing_video_splits_never_change_when_videos_are_added(self):
        first = weakness.assign_splits(
            {f"v{i}" for i in range(60)}, {"v0": "test"}, random.Random(3)
        )
        self.assertEqual(first["v0"], "test")
        self.assertEqual(set(first.values()), {"train", "val", "test"})
        second = weakness.assign_splits(
            set(first) | {"new1", "new2"}, first, random.Random(99)
        )
        self.assertEqual({k: second[k] for k in first}, first)
        self.assertIn(second["new1"], {"train", "val", "test"})

    def test_units_follow_the_runtime_cropping(self):
        single = panel_with([(80, 115)])
        self.assertEqual(
            [
                (crop.shape, token)
                for crop, token in weakness.panel_units(single, "region3", "110")[0]
            ],
            [(single.shape, "110")],
        )
        self.assertEqual(
            weakness.panel_units(single, "region3", "0 90"),
            ([], "multi_value_label_on_single_layout"),
        )
        double = panel_with([(20, 60), (130, 175)])
        pieces, skipped = weakness.panel_units(double, "region3", "0 90")
        self.assertIsNone(skipped)
        self.assertEqual([token for _, token in pieces], ["0", "90"])
        self.assertTrue(all(crop.shape[1] < 196 for crop, _ in pieces))
        self.assertEqual(
            weakness.panel_units(double, "region3", "0 90 7"),
            ([], "box_count_differs_from_label"),
        )
        blank = panel_with([])
        self.assertEqual(
            weakness.panel_units(blank, "region3", ""), ([], "blank_gate_answers")
        )

    def test_dataset_command_builds_units_and_keeps_the_split(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work / "crops").mkdir()
            (work / "dataset").mkdir()
            rows = []
            for index, (vid, label, read) in enumerate(
                [
                    ("a", "110", "10"),
                    ("a", "90", "90"),
                    ("b", "5", "5"),
                    ("b", "8", "3"),
                ]
            ):
                image = panel_with([(60 + index, 110 + index)])
                name = f"{vid}-region3-f{index}.png"
                cv2.imencode(".png", image)[1].tofile(str(work / "crops" / name))
                rows.append(
                    {
                        "vid": vid,
                        "machine": 2,
                        "region": "region3",
                        "frame": index,
                        "image": name,
                        "why": "pool",
                        "read": read,
                        "read_conf": 0.9,
                        "stored": label if index == 0 else None,
                    }
                )
            weakness.write_jsonl(work / "rows.jsonl", rows)
            sheet = work / "sheets/r1/answers"
            sheet.mkdir(parents=True)
            (work / "sheets/r1/manifest.json").write_text(
                json.dumps(
                    {
                        "count": 4,
                        "per_sheet": 40,
                        "key": {str(i): r["image"] for i, r in enumerate(rows)},
                    }
                ),
                encoding="utf-8",
            )
            (sheet / "b00000.json").write_text(
                json.dumps({"values": {"0": "110", "1": "90", "2": "5", "3": "8"}}),
                encoding="utf-8",
            )
            (work / "dataset/split.json").write_text(
                json.dumps({"videos": {"a": "test"}}), encoding="utf-8"
            )
            weakness.main(["dataset", "--work", str(work)])
            units = weakness.read_jsonl(work / "dataset/units.jsonl")
            self.assertEqual(
                sorted(
                    (u["vid"], u["label"], u["split"]) for u in units if u["vid"] == "a"
                ),
                [("a", "110", "test"), ("a", "90", "test")],
            )
            self.assertEqual([u["label"] for u in units if u["vid"] == "b"], ["5"])
            self.assertEqual(
                json.loads((work / "dataset/pending.json").read_text(encoding="utf-8")),
                ["b-region3-f3.png"],
            )
            for unit in units:
                self.assertTrue((work / "dataset" / unit["image"]).is_file())
            split = json.loads(
                (work / "dataset/split.json").read_text(encoding="utf-8")
            )
            self.assertEqual(split["videos"]["a"], "test")
            self.assertIn("b", split["videos"])


class AcceptanceTests(unittest.TestCase):
    def test_panel_scores_ignore_spaces_and_list_errors_by_split(self):
        panels = [
            {
                "split": "test",
                "machine": 2,
                "region": "region3",
                "label": "0 90",
                "got": "090",
            },
            {
                "split": "test",
                "machine": 2,
                "region": "region3",
                "label": "110",
                "got": "10",
            },
            {
                "split": "val",
                "machine": 1,
                "region": "region1",
                "label": "",
                "got": "0",
            },
        ]
        result = weakness.score_panels(panels, lambda p: p["got"])
        self.assertEqual(result["scores"]["test/all"], [1, 2])
        self.assertEqual(result["scores"]["test/m2 region3"], [1, 2])
        self.assertEqual(result["scores"]["val/all"], [0, 1])
        self.assertEqual(result["errors"]["test"], {"region3 110->10": 1})
        self.assertEqual(result["errors"]["val"], {"region1 BLANK->0": 1})

    def test_timeline_differences_count_frames_until_the_next_event(self):
        first = ([0, 100, 300], ["60", "10", ""])
        second = ([0, 100, 250, 300], ["60", "110", "110", ""])
        self.assertEqual(
            dict(weakness.timeline_differences(first, second, 400)),
            {("10", "110"): 200},
        )

    def test_stress_variants_keep_the_crop_shape(self):
        image = panel_with([(80, 115)])
        variants = weakness.stress_variants(image)
        self.assertEqual(len(variants), 16)
        self.assertTrue(all(v.shape == image.shape for v in variants))
        augmented = weakness.augment(image, random.Random(4), np.random.default_rng(4))
        self.assertEqual(augmented.dtype, np.uint8)
        self.assertEqual(augmented.shape[2], 3)


if __name__ == "__main__":
    unittest.main()
