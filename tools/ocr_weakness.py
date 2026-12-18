#!/usr/bin/env python3
"""Find Machine 1/2 OCR weak points in analysed videos, label them and retrain the recognizer.

Stages share one work directory: harvest -> sheets -> label -> dataset -> train -> accept
(-> whole-video). See docs/ocr-weakness-retraining.md.
"""

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.compare_pipeline_runs import value_at, value_timeline  # noqa: E402
from utils.cv_processing import binarize  # noqa: E402
from utils.ocr_runtime import (  # noqa: E402
    Machine12ONNXOCR,
    has_multi_value_layout,
    is_visibly_blank_panel,
    load_bundle,
    paddle_crop_input,
    split_multi_value_boxes,
)

REGIONS = ["region1", "region2", "region3", "region4", "region5", "region6"]
SHEET_COLUMNS, SHEET_ROWS = 5, 8
CELL_W, CELL_H, CELL_PAD, CELL_HEAD = 372, 132, 10, 26
LABEL_PROMPT = (
    "Read only {sheet} with Read exactly once. It is a grid of independent crops of numeric "
    "instrument panels; each cell has a printed ID like #12 above it. Transcribe EVERY cell "
    "from #{start} through #{last} exactly as displayed. Use only digits, decimal point, + or - "
    "and spaces. Keep every leading digit and every leading zero that is shown. When a cell "
    "shows several separate numbers, list them in left-to-right order separated by one space. "
    "A cell with no number = BLANK. A cell whose number is cut off, mid-transition or not "
    "confidently readable = ?. Judge each cell on its own pixels; neighbouring cells are "
    "unrelated. Do not read other files. Return EXACTLY one line per cell in the form "
    "ID=value with no prose."
)


def squash(text):
    return (text or "").replace(" ", "")


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path, rows):
    Path(path).write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def load_image(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def save_png(path, image):
    cv2.imencode(".png", image)[1].tofile(str(path))


def value_segments(timeline, total_frames, min_frames=1, max_frames=None):
    """Runs of one displayed value as (start, end, text), filtered by length in frames."""
    frames, texts = timeline
    segments = []
    for index, (start, text) in enumerate(zip(frames, texts)):
        end = frames[index + 1] if index + 1 < len(frames) else total_frames
        if end is None or end - start < min_frames:
            continue
        if max_frames is not None and end - start > max_frames:
            continue
        segments.append((start, end, text))
    return segments


def pick_targets(segments_by_value, quota, rng, frames_per_segment=1):
    """Spread each value's quota over videos round-robin so one long video cannot fill it.

    segments_by_value maps a (machine, region, text) key to [(vid, start, end), ...].
    """
    targets = []
    for key in sorted(segments_by_value):
        by_video = collections.defaultdict(list)
        for item in segments_by_value[key]:
            by_video[item[0]].append(item)
        pools = [rng.sample(items, len(items)) for _, items in sorted(by_video.items())]
        rng.shuffle(pools)
        picked = []
        limit = quota(key)
        while pools and len(picked) < limit:
            for pool in list(pools):
                if len(picked) >= limit:
                    break
                picked.append(pool.pop())
                if not pool:
                    pools.remove(pool)
        for vid, start, end in picked:
            span = end - start
            fractions = [0.5] if frames_per_segment == 1 else [0.25, 0.5, 0.75]
            for fraction in fractions[:frames_per_segment]:
                frame = start + min(span - 1, int(span * fraction))
                targets.append(
                    {"vid": vid, "region": key[1], "frame": frame, "stored": key[2]}
                )
    unique = {(t["vid"], t["region"], t["frame"]): t for t in targets}
    return [unique[k] for k in sorted(unique)]


def doubt(row, seen_labels=frozenset()):
    """Why a crop deserves a human-grade label; the score orders the labelling queue."""
    reasons = []
    read, alt, stored = row["read"], row.get("alt"), row.get("stored")
    if stored is not None and squash(read) != squash(stored):
        reasons.append("differs_from_stored")
    if alt is not None and squash(alt) != squash(read):
        reasons.append("readers_disagree")
    confidences = [row["read_conf"]] + (
        [row["alt_conf"]] if row.get("alt_conf") is not None else []
    )
    if (read or alt) and min(confidences) < 0.9:
        reasons.append("low_confidence")
    if not read and stored:
        reasons.append("blank_on_value")
    if read and read not in seen_labels:
        reasons.append("unseen_value")
    weights = {
        "differs_from_stored": 3,
        "readers_disagree": 3,
        "low_confidence": 2,
        "blank_on_value": 1,
        "unseen_value": 1,
    }
    return reasons, sum(weights[r] for r in reasons)


def choose_for_labelling(rows, limit, rng, passes=((14, 5), (10, 3), (6, 1), (6, 0))):
    """Take the most doubtful crops first while capping how often one value repeats."""
    pool = sorted(rows, key=lambda r: r["image"])
    rng.shuffle(pool)
    pool.sort(key=lambda r: -r["score"])
    chosen, taken, per_value = [], set(), collections.Counter()
    for cap, min_score in passes:
        for row in pool:
            if len(chosen) >= limit:
                return chosen
            if row["image"] in taken or row["score"] < min_score:
                continue
            key = (row["machine"], row["region"], row["read"] or row.get("stored"))
            if per_value[key] >= cap:
                continue
            per_value[key] += 1
            taken.add(row["image"])
            chosen.append(row)
    return chosen


def build_sheet(cells):
    """One contact sheet; cells are (anonymous id, BGR crop) so no file name reaches the labeller."""
    sheet = np.full(
        (
            SHEET_ROWS * (CELL_H + CELL_HEAD + CELL_PAD) + CELL_PAD,
            SHEET_COLUMNS * (CELL_W + CELL_PAD) + CELL_PAD,
            3,
        ),
        40,
        np.uint8,
    )
    for slot, (cell_id, image) in enumerate(cells):
        scale = min(CELL_W / image.shape[1], CELL_H / image.shape[0])
        image = cv2.resize(
            image,
            (
                max(1, int(image.shape[1] * scale)),
                max(1, int(image.shape[0] * scale)),
            ),
            interpolation=cv2.INTER_CUBIC,
        )
        x = CELL_PAD + (slot % SHEET_COLUMNS) * (CELL_W + CELL_PAD)
        y = CELL_PAD + (slot // SHEET_COLUMNS) * (CELL_H + CELL_HEAD + CELL_PAD)
        cv2.putText(
            sheet,
            f"#{cell_id}",
            (x, y + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (120, 230, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.rectangle(
            sheet,
            (x - 1, y + CELL_HEAD - 1),
            (x + CELL_W, y + CELL_HEAD + CELL_H),
            (90, 90, 90),
            1,
        )
        top = y + CELL_HEAD
        sheet[top : top + image.shape[0], x : x + image.shape[1]] = image
    return sheet


def parse_sheet_answer(text, start, stop):
    """Cell id -> value, or None unless every cell in [start, stop) is answered exactly once."""
    lines = re.findall(r"^\s*#?(\d+)\s*=\s*(BLANK|\?|[0-9.+ -]+?)\s*$", text, re.M)
    values = {int(cell): value.strip() for cell, value in lines}
    if len(lines) != stop - start or set(values) != set(range(start, stop)):
        return None
    return values


def accept_label(votes, row):
    """(label, basis) when a transcription is corroborated, else (None, reason).

    One transcription needs an independent reader that agrees; without one it needs
    a second identical transcription.
    """
    if "?" in votes:
        return None, "unreadable"
    if len(set(votes)) > 1:
        return None, "transcriptions_disagree"
    label = votes[0]
    readers = [row["read"], row.get("alt"), row.get("stored")]
    if any(r is not None and squash(r) == squash(label) for r in readers):
        return label, "transcription+reader"
    if len(votes) >= 2:
        return label, "transcription_x2"
    return None, "needs_second_transcription"


def assign_splits(videos, existing, rng, test_fraction=0.15, val_fraction=0.08):
    """Keep every earlier assignment so held-out videos never leak into later training."""
    split = dict(existing)
    for vid in sorted(v for v in videos if v not in split):
        draw = rng.random()
        split[vid] = (
            "test"
            if draw < test_fraction
            else "val"
            if draw < test_fraction + val_fraction
            else "train"
        )
    return split


def panel_units(image, region, label):
    """Crops the runtime would feed the recognizer for this panel, as ([(crop, token)], skip reason)."""
    mask = binarize(image)
    if region != "region6" and is_visibly_blank_panel(mask, region):
        return [], "blank_gate_answers"
    if region != "region6" and has_multi_value_layout(mask):
        boxes, tokens = split_multi_value_boxes(mask), label.split()
        if len(boxes) != len(tokens):
            return [], "box_count_differs_from_label"
        return [
            (image[y1:y2, x1:x2], token)
            for (x1, y1, x2, y2), token in zip(boxes, tokens)
        ], None
    if " " in label:
        return [], "multi_value_label_on_single_layout"
    return [(image, label)], None


def augment(image, rng, noise):
    """Shift, scale, exposure, blur, noise and JPEG damage seen across recordings."""
    if rng.random() < 0.6:
        shift = np.float32([[1, 0, rng.randint(-3, 3)], [0, 1, rng.randint(-2, 2)]])
        image = cv2.warpAffine(
            image,
            shift,
            (image.shape[1], image.shape[0]),
            borderMode=cv2.BORDER_REPLICATE,
        )
    if rng.random() < 0.3:
        scale = rng.uniform(0.9, 1.1)
        image = cv2.resize(
            image,
            (
                max(8, int(image.shape[1] * scale)),
                max(8, int(image.shape[0] * scale)),
            ),
            interpolation=cv2.INTER_LINEAR,
        )
    if rng.random() < 0.5:
        image = np.clip(
            image.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-18, 18),
            0,
            255,
        ).astype(np.uint8)
    if rng.random() < 0.25:
        image = cv2.GaussianBlur(image, (3, 3), rng.uniform(0.3, 0.9))
    if rng.random() < 0.3:
        image = np.clip(
            image.astype(np.float32) + noise.normal(0, rng.uniform(2, 7), image.shape),
            0,
            255,
        ).astype(np.uint8)
    if rng.random() < 0.5:
        quality = [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 95)]
        image = cv2.imdecode(cv2.imencode(".jpg", image, quality)[1], cv2.IMREAD_COLOR)
    return image


def stress_variants(image):
    variants = [
        cv2.imdecode(
            cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, q])[1],
            cv2.IMREAD_COLOR,
        )
        for q in (30, 50, 70, 90)
    ]
    variants += [
        cv2.warpAffine(
            image,
            np.float32([[1, 0, dx], [0, 1, dy]]),
            (image.shape[1], image.shape[0]),
            borderMode=cv2.BORDER_REPLICATE,
        )
        for dx, dy in ((-3, 0), (3, 0), (0, -2), (0, 2), (2, 2), (-2, -2))
    ]
    variants += [
        np.clip(image.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        for gain, bias in ((0.8, 0), (1.2, 0), (1, -15), (1, 15), (0.85, 10))
    ]
    return variants + [cv2.GaussianBlur(image, (3, 3), 0.7)]


def score_panels(panels, read):
    """Exact-match counts per split and per machine/region for one reader."""
    totals, correct = collections.Counter(), collections.Counter()
    errors = collections.defaultdict(collections.Counter)
    for panel in panels:
        got = read(panel)
        keys = [
            (panel["split"], "all"),
            (panel["split"], f"m{panel['machine']} {panel['region']}"),
        ]
        for key in keys:
            totals[key] += 1
            correct[key] += squash(got) == squash(panel["label"])
        if squash(got) != squash(panel["label"]):
            errors[panel["split"]][
                f"{panel['region']} {panel['label'] or 'BLANK'}->{got or 'BLANK'}"
            ] += 1
    return {
        "scores": {
            f"{split}/{name}": [correct[split, name], totals[split, name]]
            for split, name in sorted(totals)
        },
        "errors": {split: dict(c.most_common(30)) for split, c in errors.items()},
    }


def timeline_differences(first, second, total_frames):
    """Region-frames on which two value timelines disagree, by (first value, second value)."""
    cuts = sorted(set(first[0]) | set(second[0])) + [total_frames]
    kinds = collections.Counter()
    for start, end in zip(cuts, cuts[1:]):
        a, b = value_at(first, start), value_at(second, start)
        if squash(a) != squash(b):
            kinds[a or "BLANK", b or "BLANK"] += end - start
    return kinds


def _readers(bundles, threads):
    readers = {}
    for name, path in bundles.items():
        root, manifest = load_bundle(path)
        pair = {m: Machine12ONNXOCR(root, manifest, m) for m in (1, 2)}
        readers[name] = pair
    cv2.setNumThreads(threads)
    return readers


def _read(reader, image, machine, region, char_sets):
    text, confidence = reader[machine].recognize_region(
        image, region, char_sets.get(region), binary_mask=binarize(image)
    )
    return text, round(float(confidence), 4)


def _named(values):
    return dict(value.split("=", 1) for value in values)


def _videos(path):
    return {v["vid"]: v for v in json.loads(Path(path).read_text(encoding="utf-8"))}


def cmd_harvest(args):
    import av

    work = args.work
    (work / "crops").mkdir(parents=True, exist_ok=True)
    videos = _videos(args.videos)
    rois = json.loads((ROOT / "config/rois.json").read_text(encoding="utf-8"))
    char_sets = json.loads(
        (ROOT / "config/ocr_char_sets.json").read_text(encoding="utf-8")
    )
    rows = read_jsonl(work / "rows.jsonl")
    known = {r["pixels_sha256"] for r in rows}
    near = {(r["vid"], r["region"], r["frame"] // 15) for r in rows}
    seen_labels = {
        u["label"]
        for u in read_jsonl(work / "dataset/units.jsonl")
        if u["split"] == "train"
    }
    rng = random.Random(args.seed)
    segments = collections.defaultdict(list)
    for vid, video in sorted(videos.items()):
        run = Path(video["result_dir"])
        total = json.loads((run / "run_stats.json").read_text(encoding="utf-8"))[
            "frames"
        ]
        for region in REGIONS:
            timeline = value_timeline(run / f"{region}_ocr_testing.jsonl")
            for start, end, text in value_segments(
                timeline, total, args.min_frames, args.max_frames
            ):
                if text or args.blanks:
                    segments[video["machine"], region, text].append((vid, start, end))
    targets = [
        t
        for t in pick_targets(
            segments, lambda key: args.per_value, rng, args.frames_per_segment
        )
        if (t["vid"], t["region"], t["frame"] // 15) not in near
    ]
    readers = _readers(
        {"read": args.bundle, **({"alt": args.alt_bundle} if args.alt_bundle else {})},
        args.threads,
    )
    by_video = collections.defaultdict(list)
    for target in targets:
        by_video[target["vid"]].append(target)
    added = 0
    for vid, wanted in sorted(by_video.items()):
        video = videos[vid]
        frames = collections.defaultdict(list)
        for target in wanted:
            frames[target["frame"]].append(target)
        container = av.open(video["video"])
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = args.threads
        fps, base = float(stream.average_rate), float(stream.time_base)
        origin = stream.start_time or 0
        position = None
        for wanted_frame in sorted(frames):
            if position is None or wanted_frame - position > 120:
                container.seek(
                    int(origin + max(0, wanted_frame - 2) / fps / base),
                    stream=stream,
                    backward=True,
                    any_frame=False,
                )
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                position = round((frame.pts - origin) * base * fps)
                if position < wanted_frame:
                    continue
                picture = frame.to_ndarray(format="bgr24")
                for target in frames[wanted_frame]:
                    x1, y1, x2, y2 = rois["regions"][target["region"]][
                        str(video["machine"])
                    ][0]
                    crop = picture[y1:y2, x1:x2]
                    sha = hashlib.sha256(crop.tobytes()).hexdigest()
                    if sha in known:
                        continue
                    known.add(sha)
                    name = f"{vid}-{target['region']}-f{position}.png"
                    save_png(work / "crops" / name, crop)
                    row = {
                        "vid": vid,
                        "machine": video["machine"],
                        "region": target["region"],
                        "frame": position,
                        "image": name,
                        "pixels_sha256": sha,
                        "stored": target["stored"],
                        "why": args.tag,
                    }
                    for key, reader in readers.items():
                        row[key], row[key + "_conf"] = _read(
                            reader, crop, video["machine"], target["region"], char_sets
                        )
                    row["reasons"], row["score"] = doubt(row, seen_labels)
                    rows.append(row)
                    added += 1
                break
        container.close()
        write_jsonl(work / "rows.jsonl", rows)
        print(vid, len(wanted), flush=True)
    print("targets", len(targets), "new crops", added, "rows", len(rows))


def cmd_sheets(args):
    work = args.work
    labelled = set()
    for manifest in (work / "sheets").glob("*/manifest.json"):
        labelled |= set(
            json.loads(manifest.read_text(encoding="utf-8"))["key"].values()
        )
    rows = read_jsonl(work / "rows.jsonl")
    if args.images:
        keep = set(json.loads(args.images.read_text(encoding="utf-8")))
        chosen = [r for r in rows if r["image"] in keep]
    else:
        fresh = [
            r
            for r in rows
            if r["image"] not in labelled and (not args.tag or r["why"] == args.tag)
        ]
        chosen = choose_for_labelling(fresh, args.limit, random.Random(args.round))
    random.Random("sheet-" + args.round).shuffle(chosen)
    out = work / "sheets" / args.round
    out.mkdir(parents=True)
    per_sheet = SHEET_COLUMNS * SHEET_ROWS
    key = {}
    for start in range(0, len(chosen), per_sheet):
        cells = []
        for offset, row in enumerate(chosen[start : start + per_sheet]):
            key[str(start + offset)] = row["image"]
            cells.append((start + offset, load_image(work / "crops" / row["image"])))
        save_png(out / f"b{start:05d}.png", build_sheet(cells))
    (out / "manifest.json").write_text(
        json.dumps(
            {"count": len(chosen), "per_sheet": per_sheet, "key": key}, indent=1
        ),
        encoding="utf-8",
    )
    print(args.round, "cells", len(chosen), "sheets", -(-len(chosen) // per_sheet))


def cmd_label(args):
    from concurrent.futures import ThreadPoolExecutor

    sheets = args.work / "sheets" / args.round
    answers = sheets / "answers"
    answers.mkdir(exist_ok=True)
    manifest = json.loads((sheets / "manifest.json").read_text(encoding="utf-8"))
    env = dict(os.environ, CLAUDE_CONFIG_DIR=str(args.claude_config_dir))
    # An inherited key or session token would bill and attribute the labelling to
    # a different account than the profile named on the command line.
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "CLAUDECODE",
        "CLAUDE_CODE_OAUTH_TOKEN",
    ):
        env.pop(name, None)

    def transcribe(sheet):
        start = int(sheet.stem[1:])
        stop = min(start + manifest["per_sheet"], manifest["count"])
        target = answers / (sheet.stem + ".json")
        if target.exists():
            return
        prompt = LABEL_PROMPT.format(sheet=sheet.name, start=start, last=stop - 1)
        for _ in range(2):
            result = subprocess.run(
                [
                    "claude",
                    "-p",
                    "--model",
                    args.model,
                    "--strict-mcp-config",
                    "--disable-slash-commands",
                    "--no-session-persistence",
                    "--tools",
                    "Read",
                    "--allowedTools",
                    f"Read(./{sheet.name})",
                    "--output-format",
                    "json",
                ],
                input=prompt,
                env=env,
                cwd=sheets,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=420,
            )
            if result.returncode:
                raise RuntimeError((result.stdout or result.stderr)[-400:])
            reply = json.loads(result.stdout)
            if reply.get("is_error") or reply.get("permission_denials"):
                raise RuntimeError(str(reply.get("result", ""))[:300])
            models = list(reply.get("modelUsage", {}))
            if not any(args.model.removeprefix("claude-") in m for m in models):
                raise RuntimeError(f"Unexpected model {models}")
            values = parse_sheet_answer(reply["result"], start, stop)
            if values is not None and reply.get("num_turns", 0) >= 2:
                partial = target.with_suffix(".tmp")
                partial.write_text(
                    json.dumps({"model": models, "values": values}), encoding="utf-8"
                )
                partial.replace(target)
                print(f"{sheet.stem}: {stop}/{manifest['count']}", flush=True)
                return
        raise ValueError(f"Invalid transcription for {sheet.name}")

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(transcribe, sorted(sheets.glob("b*.png"))))
    print("labelled sheets", len(list(answers.glob("b*.json"))))


def cmd_dataset(args):
    work = args.work
    rows = {r["image"]: r for r in read_jsonl(work / "rows.jsonl")}
    votes = collections.defaultdict(list)
    for manifest_path in sorted((work / "sheets").glob("*/manifest.json")):
        key = json.loads(manifest_path.read_text(encoding="utf-8"))["key"]
        for answer in sorted((manifest_path.parent / "answers").glob("b*.json")):
            values = json.loads(answer.read_text(encoding="utf-8"))["values"]
            for cell, value in values.items():
                votes[key[cell]].append("" if value == "BLANK" else value)
    stats, accepted, pending = collections.Counter(), {}, []
    for image, image_votes in sorted(votes.items()):
        label, basis = accept_label(image_votes, rows[image])
        stats[basis] += 1
        if label is not None:
            accepted[image] = (label, basis)
        elif basis == "needs_second_transcription":
            pending.append(image)
    split_path = work / "dataset/split.json"
    existing = (
        json.loads(split_path.read_text(encoding="utf-8"))["videos"]
        if split_path.exists()
        else {}
    )
    split = assign_splits(
        {rows[i]["vid"] for i in accepted}, existing, random.Random(args.seed)
    )
    units_dir = work / "dataset/units"
    units_dir.mkdir(parents=True, exist_ok=True)
    panels, units = [], []
    for image, (label, basis) in sorted(accepted.items()):
        row = rows[image]
        common = {
            "vid": row["vid"],
            "machine": row["machine"],
            "region": row["region"],
            "split": split[row["vid"]],
            "basis": basis,
        }
        panels.append({"image": image, "label": label, "why": row["why"], **common})
        picture = load_image(work / "crops" / image)
        pieces, skipped = panel_units(picture, row["region"], label)
        if skipped:
            stats[skipped] += 1
        for index, (crop, token) in enumerate(pieces):
            name = image[:-4] + (f"-s{index}" if len(pieces) > 1 else "") + ".png"
            save_png(units_dir / name, crop)
            units.append(
                {
                    "image": "units/" + name,
                    "label": token,
                    "panel": image,
                    "pixels_sha256": hashlib.sha256(crop.tobytes()).hexdigest(),
                    **common,
                }
            )
    seen, kept = set(), []
    # Training rows win a duplicate so identical pixels never sit on both sides of a split.
    for unit in sorted(units, key=lambda u: (u["split"] != "train", u["image"])):
        if unit["pixels_sha256"] in seen:
            stats["duplicate_unit"] += 1
            continue
        seen.add(unit["pixels_sha256"])
        kept.append(unit)
    write_jsonl(work / "dataset/units.jsonl", kept)
    write_jsonl(work / "dataset/panels.jsonl", panels)
    split_path.write_text(
        json.dumps({"videos": split, "stats": stats}, indent=1), encoding="utf-8"
    )
    (work / "dataset/pending.json").write_text(json.dumps(pending), encoding="utf-8")
    print(dict(stats))
    print("panels", dict(collections.Counter(p["split"] for p in panels)))
    print("units", dict(collections.Counter(u["split"] for u in kept)))
    print("second transcription needed", len(pending), "-> dataset/pending.json")


def cmd_train(args):
    import math

    import torch

    from utils.ocr_training import ctc_decode, encode_labels
    from utils.scene_ocr import (
        CHARACTERS,
        build_scene_model,
        export_scene_onnx,
        scene_logits,
    )

    out = args.output
    out.mkdir(parents=True)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    noise = np.random.default_rng(args.seed)
    rng = random.Random(args.seed)
    if args.device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, args.gpu_memory_gib / total), 0
        )

    base = []
    if args.base_records:
        folder = args.base_records.parent
        for record in read_jsonl(args.base_records):
            if record["region"] != "region7" and " " not in record["label"]:
                base.append(
                    (
                        load_image(folder / record["images"]["rgb"]),
                        record["label"],
                        record["split"],
                    )
                )
    for extra in args.base_extra or []:
        for record in json.loads(extra.read_text(encoding="utf-8"))["train"]:
            base.append((load_image(record["path"]), record["label"], "train"))
    units = read_jsonl(args.work / "dataset/units.jsonl")
    new = [
        (load_image(args.work / "dataset" / u["image"]), u["label"], u["split"])
        for u in units
    ]
    train = [(i, t) for i, t, s in base if s == "train"] * args.base_repeat
    train += [(i, t) for i, t, s in new if s == "train"]
    evals = {
        "base_val": [(i, t) for i, t, s in base if s == "val"],
        "base_test": [(i, t) for i, t, s in base if s == "test"],
        "new_val": [(i, t) for i, t, s in new if s == "val"],
        "new_test": [(i, t) for i, t, s in new if s == "test"],
    }

    def tensor(image):
        # The runtime function itself, so training and inference cannot drift apart.
        return torch.from_numpy(paddle_crop_input(image, downscale="area"))

    model = build_scene_model(args.architecture)
    model.load_state_dict(
        torch.load(args.init, map_location="cpu", weights_only=True), strict=True
    )
    # eval() keeps BatchNorm statistics frozen: a few thousand crops would skew them.
    model = model.eval().to(args.device)

    def evaluate(items):
        hits, misses = 0, collections.Counter()
        with torch.inference_mode():
            for start in range(0, len(items), 64):
                chunk = items[start : start + 64]
                batch = torch.stack([tensor(i) for i, _ in chunk]).to(args.device)
                rows = scene_logits(model, batch).argmax(-1).cpu().tolist()
                for row, (_, label) in zip(rows, chunk):
                    predicted = ctc_decode(row, CHARACTERS).strip()
                    hits += predicted == label
                    if predicted != label:
                        misses[f"{label}->{predicted}"] += 1
        return hits, misses

    def scores():
        return {name: evaluate(items)[0] for name, items in evals.items()}

    sizes = {name: len(items) for name, items in evals.items()}
    history = [{"epoch": 0, **scores()}]
    print("train", len(train), "eval", sizes, "epoch 0", history[0], flush=True)
    best = (history[0]["base_val"] + history[0]["new_val"], 0)
    torch.save(model.state_dict(), out / "best.pth")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(train) / args.batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.1
    )
    ctc = torch.nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train)))
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order), args.batch_size):
            batch = [train[i] for i in order[start : start + args.batch_size]]
            images = torch.stack(
                [
                    tensor(augment(i, rng, noise) if rng.random() < 0.8 else i)
                    for i, _ in batch
                ]
            ).to(args.device)
            targets, lengths = encode_labels([t for _, t in batch], CHARACTERS)
            optimizer.zero_grad(set_to_none=True)
            logits = scene_logits(model, images)
            loss = ctc(
                logits.float().log_softmax(-1).transpose(0, 1),
                targets,
                torch.full((len(batch),), logits.shape[1], dtype=torch.long),
                lengths,
            )
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite CTC loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
        current = scores()
        history.append({"epoch": epoch, "loss": sum(losses) / len(losses), **current})
        print("epoch", epoch, round(history[-1]["loss"], 4), current, flush=True)
        if current["base_val"] + current["new_val"] >= best[0]:
            best = (current["base_val"] + current["new_val"], epoch)
            torch.save(model.state_dict(), out / "best.pth")
    model.load_state_dict(
        torch.load(out / "best.pth", map_location=args.device, weights_only=True)
    )
    final = {}
    for name, items in evals.items():
        hits, misses = evaluate(items)
        final[name] = {
            "exact": hits,
            "total": len(items),
            "errors": dict(misses.most_common(40)),
        }
    export_scene_onnx(model, out / "machine12.onnx")
    (out / "summary.json").write_text(
        json.dumps(
            {
                "arguments": {k: str(v) for k, v in vars(args).items() if k != "run"},
                "train_crops": len(train),
                "distinct_train_crops": sum(s == "train" for _, _, s in base + new),
                "eval_sizes": sizes,
                "selection": "base_val + new_val exact, latest epoch on ties; test splits unused",
                "best_epoch": best[1],
                "history": history,
                "final": final,
                "seconds": round(time.perf_counter() - started, 1),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(
        "best epoch",
        best[1],
        {k: f"{v['exact']}/{v['total']}" for k, v in final.items()},
    )


def cmd_accept(args):
    char_sets = json.loads(
        (ROOT / "config/ocr_char_sets.json").read_text(encoding="utf-8")
    )
    panels = read_jsonl(args.work / "dataset/panels.jsonl")
    images = {p["image"]: load_image(args.work / "crops" / p["image"]) for p in panels}
    readers = _readers(_named(args.bundle), args.threads)
    stressed = [p for p in panels if p["split"] == "test" and p["label"]]
    random.Random(5).shuffle(stressed)
    stressed = stressed[: args.stress_panels]
    report = {}
    for name, reader in readers.items():
        result = score_panels(
            panels,
            lambda p: _read(
                reader, images[p["image"]], p["machine"], p["region"], char_sets
            )[0],
        )
        hits = total = 0
        for panel in stressed:
            for variant in stress_variants(images[panel["image"]]):
                got = _read(
                    reader, variant, panel["machine"], panel["region"], char_sets
                )[0]
                hits += squash(got) == squash(panel["label"])
                total += 1
        result["stress"] = [hits, total]
        report[name] = result
        print(name, json.dumps(result["scores"]), "stress", result["stress"])
        print("  test errors", result["errors"].get("test", {}))
    args.output.write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8"
    )


def cmd_whole_video(args):
    videos = _videos(args.videos)
    bundles = _named(args.bundle)
    panels = read_jsonl(args.work / "dataset/panels.jsonl")
    report = []
    for vid in args.vid:
        video = videos[vid]
        timelines = {}
        for name, bundle in bundles.items():
            out = args.work / "whole-video" / name / vid
            if not (out / "done").exists():
                subprocess.run(
                    [
                        sys.executable,
                        "-X",
                        "utf8",
                        str(ROOT / "run_pipeline.py"),
                        "--video",
                        video["video"],
                        "--output-dir",
                        str(out),
                        "--mode",
                        "ram",
                        "--ocr-profile",
                        "enhanced",
                        "--ocr-bundle",
                        bundle,
                        "--ocr-device",
                        args.ocr_device,
                        "--machine-id",
                        str(video["machine"]),
                    ],
                    check=True,
                    cwd=ROOT,
                )
                (out / "done").write_text("ok", encoding="utf-8")
            run = next(p for p in out.iterdir() if p.is_dir())
            total = json.loads((run / "run_stats.json").read_text(encoding="utf-8"))[
                "frames"
            ]
            timelines[name] = {
                r: value_timeline(run / f"{r}_ocr_testing.jsonl") for r in REGIONS
            }
        entry = {"vid": vid, "frames": total, "panels": 0, "correct": {}, "errors": {}}
        for name in bundles:
            errors = collections.Counter()
            hits = count = 0
            for panel in panels:
                if panel["vid"] != vid:
                    continue
                frame = int(panel["image"].rsplit("-f", 1)[1][:-4])
                got = value_at(timelines[name][panel["region"]], frame)
                count += 1
                hits += squash(got) == squash(panel["label"])
                if squash(got) != squash(panel["label"]):
                    errors[
                        f"{panel['region']} {panel['label'] or 'BLANK'}->{got or 'BLANK'}"
                    ] += 1
            entry["panels"], entry["correct"][name] = count, hits
            entry["errors"][name] = dict(errors)
        names = list(bundles)
        if len(names) == 2:
            kinds = collections.Counter()
            for region in REGIONS:
                found = timeline_differences(
                    timelines[names[0]][region], timelines[names[1]][region], total
                )
                for (a, b), frames in found.items():
                    kinds[f"{region} {a}->{b}"] += frames
            entry["differing_region_frames"] = sum(kinds.values())
            entry["differences"] = dict(kinds.most_common(12))
        report.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
    args.output.write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, run, text):
        sub = commands.add_parser(name, help=text)
        sub.add_argument(
            "--work", type=Path, required=True, help="Shared work directory"
        )
        sub.set_defaults(run=run)
        return sub

    sub = command(
        "harvest", cmd_harvest, "Sample crops from analysed videos and score doubt"
    )
    sub.add_argument(
        "--videos",
        type=Path,
        required=True,
        help="JSON list of {vid, video, result_dir, machine}",
    )
    sub.add_argument("--bundle", type=Path, default=ROOT / "models/trained_ocr")
    sub.add_argument(
        "--alt-bundle", type=Path, help="Second reader; disagreement raises doubt"
    )
    sub.add_argument("--min-frames", type=int, default=6)
    sub.add_argument("--max-frames", type=int)
    sub.add_argument("--per-value", type=int, default=24)
    sub.add_argument("--frames-per-segment", type=int, default=1, choices=[1, 2, 3])
    sub.add_argument("--blanks", action="store_true", help="Also sample cleared panels")
    sub.add_argument("--tag", default="pool")
    sub.add_argument("--seed", type=int, default=1217)
    sub.add_argument("--threads", type=int, default=4)

    sub = command(
        "sheets",
        cmd_sheets,
        "Lay out the most doubtful unlabelled crops as contact sheets",
    )
    sub.add_argument("--round", required=True)
    sub.add_argument("--limit", type=int, default=2000)
    sub.add_argument("--tag", help="Only crops harvested with this tag")
    sub.add_argument(
        "--images", type=Path, help="JSON list of crop names, e.g. dataset/pending.json"
    )

    sub = command("label", cmd_label, "Transcribe one round of sheets with Claude")
    sub.add_argument("--round", required=True)
    sub.add_argument(
        "--claude-config-dir",
        type=Path,
        required=True,
        help="Claude Code profile that pays for and owns the labelling",
    )
    sub.add_argument("--model", default="claude-opus-5-5")
    sub.add_argument("--workers", type=int, default=2)

    sub = command(
        "dataset", cmd_dataset, "Turn corroborated transcriptions into training units"
    )
    sub.add_argument("--seed", type=int, default=1217)

    sub = command("train", cmd_train, "Fine-tune the recognizer and export ONNX")
    sub.add_argument("--output", type=Path, required=True)
    sub.add_argument(
        "--init",
        type=Path,
        required=True,
        help="State dict of the recognizer to continue from",
    )
    sub.add_argument("--architecture", default="PP-OCRv6_rec_tiny")
    sub.add_argument(
        "--base-records",
        type=Path,
        help="records.jsonl of the earlier fit, replayed to prevent forgetting",
    )
    sub.add_argument(
        "--base-extra",
        type=Path,
        action="append",
        help="Manifest with a train list of {path, label}",
    )
    sub.add_argument("--base-repeat", type=int, default=2)
    sub.add_argument("--epochs", type=int, default=12)
    sub.add_argument("--batch-size", type=int, default=32)
    sub.add_argument("--lr", type=float, default=5e-5)
    sub.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    sub.add_argument("--gpu-memory-gib", type=float, default=2.0)
    sub.add_argument("--threads", type=int, default=4)
    sub.add_argument("--seed", type=int, default=1217)

    sub = command(
        "accept", cmd_accept, "Score bundles on the labelled panels through the runtime"
    )
    sub.add_argument("--bundle", action="append", required=True, metavar="NAME=DIR")
    sub.add_argument("--output", type=Path, required=True)
    sub.add_argument("--stress-panels", type=int, default=60)
    sub.add_argument("--threads", type=int, default=4)

    sub = command(
        "whole-video",
        cmd_whole_video,
        "Run the pipeline per bundle and score its timelines",
    )
    sub.add_argument("--videos", type=Path, required=True)
    sub.add_argument("--vid", action="append", required=True)
    sub.add_argument("--bundle", action="append", required=True, metavar="NAME=DIR")
    sub.add_argument("--output", type=Path, required=True)
    sub.add_argument("--ocr-device", default="cpu", choices=["cpu", "cuda"])

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
