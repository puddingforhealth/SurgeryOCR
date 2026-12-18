"""Versioned local OCR model bundles and production numeric recognizers."""

import hashlib
import json
import os
from pathlib import Path
import re
import threading

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = ROOT / "models" / "trained_ocr"
SCENE_FIELDS = {"CDE", "IOP", "ASP", "VAC", "PEL", "INFLOW", "INCISION", "REFLUX"}


def default_ocr_profile():
    config = json.loads((ROOT / "config/ocr_profiles.json").read_text(encoding="utf-8"))
    return os.environ.get(
        "SURGERYOCR_OCR_PROFILE", config.get("default_profile", "enhanced")
    )


def file_sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as source:
        while block := source.read(1024 * 1024):
            hasher.update(block)
    return hasher.hexdigest()


def configured_machine_id(mapping, video_name, override=None):
    chosen = override if override is not None else mapping.get(video_name)
    if chosen is None:
        return None
    if str(chosen) not in {"1", "2", "3"}:
        raise ValueError("Machine override/mapping must be 1, 2 or 3")
    return int(chosen)


def load_bundle(path=None):
    root = Path(
        path or os.environ.get("SURGERYOCR_OCR_BUNDLE", DEFAULT_BUNDLE)
    ).resolve()
    manifest = root / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    version = data.get("schema_version")
    if version not in (1, 2):
        raise ValueError("Unsupported OCR bundle schema")
    if version == 2 and data.get("machine12_route") not in {
        "conservative",
        "single_numeric",
        "onnx_numeric",
    }:
        raise ValueError("Unsupported machine12_route in OCR bundle")
    if version == 1 and data.get("machine12_route", "conservative") != "conservative":
        raise ValueError("Unsupported machine12_route in OCR bundle")
    if data.get("machine12_downscale", "cubic") not in {"cubic", "area"}:
        raise ValueError("Unsupported machine12_downscale in OCR bundle")
    for name, entry in data["artifacts"].items():
        if name not in {
            "machine12",
            "machine12_onnx",
            "machine12_torchscript",
            "machine3_onnx",
            "machine3_torchscript",
        }:
            raise ValueError(f"Unsupported OCR bundle artifact key: {name}")
        if re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", "")) is None:
            raise ValueError(f"Invalid OCR artifact SHA-256: {name}")
        target = (root / entry["file"]).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise ValueError(
                f"OCR bundle artifact is missing or escapes its root: {name}"
            )
        if file_sha256(target) != entry["sha256"]:
            raise ValueError(f"OCR bundle SHA-256 mismatch: {name}")
    return root, data


def resolve_ocr_profile(machine_id, profile="auto", bundle=None):
    if profile not in {"auto", "legacy", "enhanced"}:
        raise ValueError("OCR profile must be auto, legacy or enhanced")
    if profile == "legacy":
        return "legacy", None, None
    root = Path(bundle or os.environ.get("SURGERYOCR_OCR_BUNDLE", DEFAULT_BUNDLE))
    if profile == "auto" and not (root / "manifest.json").exists():
        return "legacy", None, None
    if str(machine_id) not in {"1", "2", "3"}:
        raise ValueError("Enhanced OCR supports machines 1, 2 and 3")
    try:
        root, manifest = load_bundle(root)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            "Enhanced OCR bundle missing. Run: python tools/install_ocr_bundle.py --source BUNDLE_DIR"
        ) from error
    required = (
        "machine3_onnx"
        if str(machine_id) == "3"
        else "machine12_onnx"
        if manifest.get("machine12_route") == "onnx_numeric"
        else "machine12"
    )
    if required not in manifest["artifacts"]:
        raise ValueError(f"OCR bundle lacks {required}")
    return "enhanced", root, manifest


def scalar_valid(text, region):
    if region not in SCENE_FIELDS:
        raise ValueError(f"Unknown machine-3 field: {region}")
    if text == "":
        return True
    if region == "CDE":
        pattern = r"\d+\.\d{2}"
    elif region == "INCISION":
        pattern = r"\d+\.\d"
    elif region == "INFLOW":
        pattern = r"[+-]?\d+(?:\.\d+)?"
    elif region == "PEL":
        pattern = r"[+-]?\d+"
    else:
        pattern = r"\d+"
    return re.fullmatch(pattern, text) is not None


def scene_input(bgr):
    """Match the training RGB-source/BGR 48x320 normalization exactly."""
    import math

    if bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size:
        raise ValueError("Scene OCR requires a nonempty BGR crop")
    width = math.ceil(48 * bgr.shape[1] / bgr.shape[0])
    if width > 320:
        raise ValueError("Scene OCR crop too wide; refusing to squash text")
    resized = (
        cv2.resize(bgr, (width, 48)).astype(np.float32).transpose(2, 0, 1) / 127.5 - 1
    )
    result = np.zeros((3, 48, 320), dtype=np.float32)
    result[:, :, :width] = resized
    return result


def decode_scene(probabilities, characters):
    indices = probabilities.argmax(-1)
    text, scores, previous = [], [], 0
    for step, index in enumerate(indices):
        index = int(index)
        if index and index != previous:
            text.append(characters[index - 1])
            scores.append(float(probabilities[step, index]))
        previous = index
    confidence = (
        float(np.exp(np.log(np.maximum(scores, 1e-12)).mean()))
        if scores
        else float(probabilities[:, 0].mean())
    )
    return "".join(text), confidence


class SceneNumericOCR:
    """Batched RGB inference, with explicit blank and invalid-value handling."""

    def __init__(self, root, manifest, device="cpu"):
        entry = manifest["artifacts"]["machine3_onnx"]
        runtime_entry = entry
        self.characters = manifest["scene_characters"]
        self.downscale = manifest.get("machine12_downscale", "cubic")
        self.engine = "onnxruntime-cpu"
        self.model = None
        self.inference_batches = 0
        if device == "cuda" and "machine3_torchscript" in manifest["artifacts"]:
            import torch

            self.model = torch.jit.load(
                str(root / manifest["artifacts"]["machine3_torchscript"]["file"]),
                map_location="cuda",
            ).eval()
            runtime_entry = manifest["artifacts"]["machine3_torchscript"]
            self.engine = "torchscript-cuda"
        else:
            try:
                import onnxruntime as ort
            except ImportError as error:
                raise RuntimeError(
                    "Enhanced CPU scene OCR needs Python 3.11+ and project dependencies (onnxruntime==1.25.1); install them or select --ocr-profile legacy"
                ) from error

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(root / entry["file"]), options, providers=["CPUExecutionProvider"]
            )
            dictionary = self.session.get_modelmeta().custom_metadata_map[
                "character"
            ].splitlines() + [" "]
            if "".join(dictionary) != self.characters:
                raise ValueError("Scene OCR dictionary differs from bundle manifest")
            self.input_name = self.session.get_inputs()[0].name
        self.provenance = {
            "backend": self.engine,
            "bundle_version": manifest["version"],
            "weights_sha256": runtime_entry["sha256"],
            "onnx_sha256": entry["sha256"],
        }

    def recognize_regions(self, crops):
        if not crops:
            return {}
        self.inference_batches += 1
        batch = np.stack([scene_input(image) for image in crops.values()])
        if self.model is not None:
            import torch

            with torch.inference_mode():
                probabilities = (
                    self.model(torch.from_numpy(batch).to("cuda")).float().cpu().numpy()
                )
        else:
            probabilities = self.session.run(None, {self.input_name: batch})[0]
        if (
            probabilities.ndim != 3
            or probabilities.shape[-1] != len(self.characters) + 1
        ):
            raise ValueError("Unexpected scene OCR output shape")
        if not np.isfinite(probabilities).all():
            raise RuntimeError("Non-finite scene OCR probabilities")
        results = {}
        for region, scores in zip(crops, probabilities):
            text, confidence = decode_scene(scores, self.characters)
            valid = scalar_valid(text, region)
            results[region] = {
                "text": text if valid else "",
                "raw_text": text,
                "confidence": confidence,
                "source": "scene_numeric",
                "needs_review": not valid,
                "reason": "invalid_scalar"
                if not valid
                else "blank"
                if not text
                else "numeric",
            }
        return results


class ConservativeEasyOCR:
    """Original CRAFT reader and fine-tuned direct-ROI recognizer, with provenance."""

    handles_retries = True

    def __init__(self, root, manifest, machine_id, device="cpu"):
        from models.OCR_interface.easyocr_model import EasyOCRModel
        from utils.ocr_training import load_recognizer

        self.machine_id = machine_id
        self.reader = EasyOCRModel(
            gpu=device == "cuda",
            lang_list=["en"],
            quantize=False,
            confidence_threshold=0.5,
            debug_output=False,
        )
        self.baseline = self.reader.reader.recognizer
        entry = manifest["artifacts"]["machine12"]
        self.candidate, characters = load_recognizer(root / entry["file"])
        if characters != self.reader.reader.character:
            raise ValueError("Fine-tuned EasyOCR vocabulary does not match the reader")
        self.candidate.to(device).eval()
        self.lock = threading.RLock()
        self.last_decision = {}
        self.provenance = {
            "backend": "easyocr-conservative",
            "bundle_version": manifest["version"],
            "weights_sha256": entry["sha256"],
            "device": device,
        }

    def _read(self, image, allowlist):
        from utils.cv_processing import trim_black_borders

        self.last_call_count += 1
        text, confidence = self.reader.recognize(image, allowlist=allowlist)
        if not text:
            trimmed = trim_black_borders(image, max_border=1)
            if trimmed.size and trimmed.shape != image.shape:
                self.last_call_count += 1
                text, confidence = self.reader.recognize(trimmed, allowlist=allowlist)
        return text, confidence

    def recognize_region(self, image, region, allowlist=None):
        from utils.ocr_prediction_policy import conservative_prediction

        with self.lock:
            self.last_call_count = 0
            try:
                self.reader.reader.recognizer = self.baseline
                self.reader.skip_detector = False
                old, old_conf = self._read(image, allowlist)
                if region not in {f"region{i}" for i in range(1, 7)}:
                    self.last_decision = {
                        "source": "original_untrained_region",
                        "needs_review": False,
                    }
                    return old, old_conf
                self.reader.reader.recognizer = self.candidate
                self.reader.skip_detector = True
                new, new_conf = self._read(image, allowlist)
                self.last_candidate_confidence = new_conf
                self.last_decision = conservative_prediction(
                    old, old_conf, new, new_conf, region, self.machine_id
                )
                self.last_decision.update({"baseline_text": old, "candidate_text": new})
                return self.last_decision["text"], self.last_decision["confidence"]
            finally:
                self.reader.reader.recognizer = self.baseline
                self.reader.skip_detector = False


def has_multi_value_layout(image):
    """Detect 2D multi-number setting panels in dark-background ROIs (region1..5).

    Single active readings sit on one horizontal baseline with tight inter-digit
    gaps, whereas preset/ramp panels ('15 60', '28 36', '30 35 32', '350 700+ 600')
    separate number groups horizontally or stagger them vertically across corners.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return False
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    if h < 16 or w < 32:
        return False
    mask = (gray > 127).astype(np.uint8)
    if int(mask.sum()) > int(0.55 * h * w):
        return False
    num, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    digit_comps = []
    for i in range(1, num):
        x, y, cw, ch, area = (int(stats[i, j]) for j in range(5))
        if area < 18 or ch < 11 or cw < 2:
            continue
        if cw <= 2 and (x == 0 or x + cw >= w) and ch > 0.6 * h:
            continue
        if ch <= 11 and cw >= ch:
            continue
        digit_comps.append((x, y, cw, ch, float(centroids[i, 1])))
    if len(digit_comps) < 2:
        return False
    digit_comps.sort(key=lambda c: c[0])
    gap_limit = max(26, int(0.16 * w))
    max_right = digit_comps[0][0] + digit_comps[0][2]
    for comp in digit_comps[1:]:
        if comp[0] - max_right >= gap_limit:
            return True
        max_right = max(max_right, comp[0] + comp[2])
    ys = [c[4] for c in digit_comps]
    heights = sorted(c[3] for c in digit_comps)
    med_h = heights[len(heights) // 2]
    return (max(ys) - min(ys)) >= max(12.0, 0.65 * med_h)


_M12_TOKEN_RE = r"(?:0|-?[1-9]\d*|[1-9]\d*\+)"
_M12_PANEL_RE = re.compile(rf"{_M12_TOKEN_RE}(?: {_M12_TOKEN_RE}){{0,2}}")
_CDE_VALUE_RE = re.compile(r"(?:0|[1-9]\d*)\.\d{2}")


def machine12_numeric_valid(text, region):
    """Validate observed Machine-1/2 numeric display strings without inventing text."""
    if text == "":
        return True
    if region == "region6":
        return _CDE_VALUE_RE.fullmatch(text) is not None
    if region in {"region1", "region2", "region3", "region4", "region5"}:
        return _M12_PANEL_RE.fullmatch(text) is not None
    return True


def is_visibly_blank_panel(image, region):
    """Return True when an ROI visibly contains no active digit strokes."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return True
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    if h < 8 or w < 8:
        return int(np.count_nonzero(gray > 127)) == 0
    if region == "region6":
        white_ratio = float((gray > 127).mean())
        dark_ratio = float((gray <= 127).mean())
        return not (white_ratio >= 0.35 and dark_ratio >= 0.03)
    mask = (gray > 127).astype(np.uint8)
    if int(mask.sum()) > int(0.55 * h * w):
        return True
    num, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    for i in range(1, num):
        x, _y, cw, ch, area = (int(stats[i, j]) for j in range(5))
        if cw <= 2 and (x == 0 or x + cw >= w) and ch > 0.6 * h:
            continue
        if area >= 18 and ch >= 12 and cw >= 2:
            return False
    return True


def cde_needs_detector_fallback(image, text):
    """Check whether a region6 whole-ROI read missed the X.XX format on a real panel."""
    if text and machine12_numeric_valid(text, "region6"):
        return False
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return False
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    white_ratio = float((gray > 127).mean())
    dark_ratio = float((gray <= 127).mean())
    return white_ratio >= 0.35 and dark_ratio >= 0.02


class SingleNumericEasyOCR(ConservativeEasyOCR):
    """Run one recognizer per region. BSS retains its original recognition path."""

    def __init__(self, root, manifest, machine_id, device="cpu"):
        super().__init__(root, manifest, machine_id, device)
        self.provenance["backend"] = "easyocr-single-numeric"

    def recognize_region(self, image, region, allowlist=None):
        numeric = region in {
            "region1",
            "region2",
            "region3",
            "region4",
            "region5",
            "region6",
        }
        multi_box = region in {
            "region1",
            "region2",
            "region3",
            "region4",
            "region5",
        } and has_multi_value_layout(image)
        with self.lock:
            self.last_call_count = 0
            self.last_decision = {}
            try:
                self.reader.reader.recognizer = (
                    self.candidate if numeric else self.baseline
                )
                self.reader.skip_detector = numeric and not multi_box
                text, confidence = self._read(image, allowlist)
                if region == "region6" and cde_needs_detector_fallback(image, text):
                    self.reader.skip_detector = False
                    alt_text, alt_conf = self._read(image, allowlist)
                    if alt_text and machine12_numeric_valid(alt_text, "region6"):
                        text, confidence = alt_text, alt_conf
                if numeric and text and not machine12_numeric_valid(text, region):
                    self.last_decision = {
                        "source": "single_invalid_format",
                        "raw_text": text,
                        "text": "",
                        "confidence": confidence,
                        "needs_review": True,
                        "reason": "invalid_format",
                    }
                    return "", confidence
                if numeric and not text and not is_visibly_blank_panel(image, region):
                    self.last_decision = {
                        "source": "single_blank_on_nonempty",
                        "raw_text": "",
                        "text": "",
                        "confidence": confidence,
                        "needs_review": True,
                        "reason": "blank_on_nonempty_panel",
                    }
                    return "", confidence
                return text, confidence
            finally:
                self.reader.reader.recognizer = self.baseline
                self.reader.skip_detector = False


def paddle_crop_input(image, height=48, width=320, downscale="cubic"):
    """Normalize a BGR or grayscale crop into a (3, 48, 320) float32 tensor."""
    import math

    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return np.zeros((3, height, width), dtype=np.float32)
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    h, w = bgr.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((3, height, width), dtype=np.float32)
    resized_w = max(1, min(width, math.ceil(height * w / h)))
    # Cubic subsampling drops one-pixel strokes when a tall crop shrinks, which
    # turned VAC 110 into 10; area averaging keeps them.
    shrink_by_area = downscale == "area" and h > height
    resized = cv2.resize(
        bgr,
        (resized_w, height),
        interpolation=cv2.INTER_AREA if shrink_by_area else cv2.INTER_CUBIC,
    ).astype(np.float32)
    resized = resized.transpose(2, 0, 1) / 127.5 - 1.0
    out = np.zeros((3, height, width), dtype=np.float32)
    out[:, :, :resized_w] = resized
    return out


def split_multi_value_boxes(binary_image):
    """Cluster 2D connected components into left-to-right sub-boxes without CRAFT."""
    gray = (
        cv2.cvtColor(binary_image, cv2.COLOR_BGR2GRAY)
        if binary_image.ndim == 3
        else binary_image
    )
    h, w = gray.shape[:2]
    mask = (gray > 127).astype(np.uint8)
    num, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    comps = []
    for i in range(1, num):
        x, y, cw, ch, area = (int(stats[i, j]) for j in range(5))
        if cw <= 2 and (x == 0 or x + cw >= w) and ch > 0.6 * h:
            continue
        is_digit_or_plus = area >= 14 and ch >= 9 and cw >= 2
        is_minus = cw >= 5 and 2 <= ch <= 8 and area >= 10
        if not (is_digit_or_plus or is_minus):
            continue
        comps.append([x, y, x + cw, y + ch, float(centroids[i, 1]), ch])
    if len(comps) < 2:
        return [(0, 0, w, h)]
    comps.sort(key=lambda c: c[0])
    gap_limit = max(14, int(0.08 * w))
    clusters = []
    for x1, y1, x2, y2, cy, ch in comps:
        merged = False
        for cl in clusters:
            cx1, cy1, cx2, cy2, c_cy, c_max_h = cl
            gap_x = max(0, x1 - cx2, cx1 - x2)
            max_h = max(c_max_h, ch)
            if gap_x <= gap_limit and abs(cy - c_cy) <= 0.58 * max_h:
                cl[0] = min(cx1, x1)
                cl[1] = min(cy1, y1)
                cl[2] = max(cx2, x2)
                cl[3] = max(cy2, y2)
                cl[4] = (c_cy * c_max_h + cy * ch) / (c_max_h + ch)
                cl[5] = max_h
                merged = True
                break
        if not merged:
            clusters.append([x1, y1, x2, y2, cy, ch])
    changed = True
    while changed:
        changed = False
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                a, b = clusters[i], clusters[j]
                gap_x = max(0, b[0] - a[2], a[0] - b[2])
                max_h = max(a[5], b[5])
                if gap_x <= gap_limit and abs(a[4] - b[4]) <= 0.58 * max_h:
                    a[0] = min(a[0], b[0])
                    a[1] = min(a[1], b[1])
                    a[2] = max(a[2], b[2])
                    a[3] = max(a[3], b[3])
                    a[4] = 0.5 * (a[4] + b[4])
                    a[5] = max_h
                    clusters.pop(j)
                    changed = True
                    break
            if changed:
                break
    valid_clusters = [c for c in clusters if (c[3] - c[1]) >= 11] or clusters
    valid_clusters.sort(key=lambda c: (c[0], c[1]))
    pad_x, pad_y = 6, 5
    return [
        (
            max(0, int(cx1) - pad_x),
            max(0, int(cy1) - pad_y),
            min(w, int(cx2) + pad_x),
            min(h, int(cy2) + pad_y),
        )
        for cx1, cy1, cx2, cy2, _cy, _mh in valid_clusters
    ]


class Machine12ONNXOCR:
    """Compact PP-OCRv6 RGB numeric recognizer for Machine 1/2 with left-to-right sub-box batching."""

    handles_retries = True
    uses_rgb_crop = True
    accepts_binary_mask = True

    def __init__(self, root, manifest, machine_id, device="cpu", preload_bss=False):
        entry = manifest["artifacts"]["machine12_onnx"]
        runtime_entry = entry
        self.machine_id = machine_id
        self.device = device
        self.characters = manifest["scene_characters"]
        self.downscale = manifest.get("machine12_downscale", "cubic")
        self.engine = "onnxruntime-cpu"
        self.model = None
        self.session = None
        self._bss_reader = None
        self._bss_lock = threading.Lock()
        self.inference_batches = 0
        self.last_call_count = 0
        self.last_decision = {}
        self.lock = threading.RLock()
        use_ts = (
            device == "cuda"
            and "machine12_torchscript" in manifest["artifacts"]
            and os.environ.get("SURGERYOCR_M12_TORCHSCRIPT") == "1"
        )
        if use_ts:
            import torch

            self.model = torch.jit.load(
                str(root / manifest["artifacts"]["machine12_torchscript"]["file"]),
                map_location="cuda",
            ).eval()
            runtime_entry = manifest["artifacts"]["machine12_torchscript"]
            self.engine = "torchscript-cuda"
        else:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = min(4, os.cpu_count() or 2)
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                str(root / entry["file"]),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            dictionary = self.session.get_modelmeta().custom_metadata_map[
                "character"
            ].splitlines() + [" "]
            if "".join(dictionary) != self.characters:
                raise ValueError(
                    "Machine 1/2 ONNX dictionary differs from bundle manifest"
                )
            self.input_name = self.session.get_inputs()[0].name
        if preload_bss:
            threading.Thread(
                target=self._ensure_bss_reader,
                name="surgeryocr-bss-warmup",
                daemon=True,
            ).start()
        self.provenance = {
            "backend": f"ppocrv6-{self.engine}",
            "bundle_version": manifest["version"],
            "weights_sha256": runtime_entry["sha256"],
            "onnx_sha256": entry["sha256"],
            "downscale": self.downscale,
            "device": device,
        }

    def _forward_batch(self, batch):
        self.inference_batches += 1
        if self.model is not None:
            import torch

            with torch.inference_mode():
                probs = (
                    self.model(torch.from_numpy(batch).to("cuda")).float().cpu().numpy()
                )
        else:
            probs = self.session.run(None, {self.input_name: batch})[0]
        if probs.ndim != 3 or probs.shape[-1] != len(self.characters) + 1:
            raise ValueError("Unexpected Machine 1/2 ONNX output shape")
        if not np.isfinite(probs).all():
            raise RuntimeError("Non-finite Machine 1/2 ONNX probabilities")
        return probs

    def _ensure_bss_reader(self):
        with self._bss_lock:
            if self._bss_reader is None:
                from models.OCR_interface.easyocr_model import EasyOCRModel

                self._bss_reader = EasyOCRModel(
                    gpu=self.device == "cuda",
                    lang_list=["en"],
                    quantize=False,
                    confidence_threshold=0.5,
                    debug_output=False,
                )
            return self._bss_reader

    def _read_bss_fallback(self, image, allowlist):
        from utils.cv_processing import binarize, trim_black_borders

        b_img = binarize(image) if image.ndim == 3 else image
        if int(np.count_nonzero(b_img > 127)) < 8:
            self.last_call_count = 0
            return "", 1.0
        reader = self._ensure_bss_reader()
        self.last_call_count = 1
        text, conf = reader.recognize(b_img, allowlist=allowlist)
        if not text:
            trimmed = trim_black_borders(b_img, max_border=1)
            if trimmed.size and trimmed.shape != b_img.shape:
                self.last_call_count += 1
                text, conf = reader.recognize(trimmed, allowlist=allowlist)
        return text, float(conf)

    def recognize_region(self, image, region, allowlist=None, binary_mask=None):
        from utils.cv_processing import binarize

        numeric = region in {
            "region1",
            "region2",
            "region3",
            "region4",
            "region5",
            "region6",
        }
        with self.lock:
            self.last_call_count = 0
            self.last_decision = {}
            if image is None or not isinstance(image, np.ndarray) or image.size == 0:
                return "", 0.0
            if not numeric:
                return self._read_bss_fallback(image, allowlist)
            bmask = (
                binary_mask
                if binary_mask is not None
                else (binarize(image) if image.ndim == 3 else image)
            )
            if region != "region6" and is_visibly_blank_panel(bmask, region):
                return "", 1.0
            if region != "region6" and has_multi_value_layout(bmask):
                boxes = split_multi_value_boxes(bmask)
                batch = np.stack(
                    [
                        paddle_crop_input(image[y1:y2, x1:x2], downscale=self.downscale)
                        for (x1, y1, x2, y2) in boxes
                    ],
                    axis=0,
                )
                self.last_call_count = 1
                probs = self._forward_batch(batch)
                tokens, confs = [], []
                for row_scores in probs:
                    txt, cf = decode_scene(row_scores, self.characters)
                    txt = txt.strip()
                    if txt:
                        tokens.append(txt)
                        confs.append(cf)
                text = " ".join(tokens)
                confidence = float(np.mean(confs)) if confs else 0.0
            else:
                batch = paddle_crop_input(image, downscale=self.downscale)[None, ...]
                self.last_call_count = 1
                probs = self._forward_batch(batch)[0]
                text, confidence = decode_scene(probs, self.characters)
                text = text.strip()

            if text and not machine12_numeric_valid(text, region):
                self.last_decision = {
                    "source": "onnx_invalid_format",
                    "raw_text": text,
                    "text": "",
                    "confidence": confidence,
                    "needs_review": True,
                    "reason": "invalid_format",
                }
                return "", confidence
            if not text and not is_visibly_blank_panel(bmask, region):
                self.last_decision = {
                    "source": "onnx_blank_on_nonempty",
                    "raw_text": "",
                    "text": "",
                    "confidence": confidence,
                    "needs_review": True,
                    "reason": "blank_on_nonempty_panel",
                }
                return "", confidence
            return text, confidence


def default_ocr_sensitivity():
    config = json.loads((ROOT / "config/ocr_profiles.json").read_text(encoding="utf-8"))
    return os.environ.get(
        "SURGERYOCR_OCR_SENSITIVITY", config.get("binary_sensitivity", "standard")
    )
