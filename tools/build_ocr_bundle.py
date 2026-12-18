#!/usr/bin/env python3
"""Package selected numeric recognizers with hashes and deployment provenance."""

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.ocr_runtime import file_sha256, load_bundle  # noqa: E402


def _trace_scene_torchscript(architecture, pretrained, dictionary, best_pth, out_pt):
    import torch
    from utils.scene_ocr import load_scene_model

    torch.set_num_threads(2)
    model = load_scene_model(architecture, pretrained, dictionary)
    model.load_state_dict(torch.load(best_pth, map_location="cpu", weights_only=True))
    model.eval()
    traced = torch.jit.trace(model, torch.zeros(1, 3, 48, 320), check_trace=True)
    with torch.inference_mode():
        for size in [1, 3, 8]:
            probe = torch.randn(size, 3, 48, 320)
            torch.testing.assert_close(
                traced(probe), model(probe), rtol=1e-4, atol=1e-5
            )
    traced.save(str(out_pt))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine12-weights", type=Path, required=True)
    parser.add_argument(
        "--machine12-route",
        choices=["conservative", "single_numeric", "onnx_numeric"],
        default="conservative",
    )
    parser.add_argument(
        "--machine12-downscale",
        choices=["cubic", "area"],
        default="cubic",
        help="Interpolation for shrinking onnx_numeric crops; must match how the recognizer was trained",
    )
    parser.add_argument("--machine12-evidence", type=Path, required=True)
    parser.add_argument("--machine12-fit-manifest", type=Path)
    parser.add_argument("--machine12-best-pth", type=Path)
    parser.add_argument("--machine12-architecture", default="PP-OCRv6_rec_tiny")
    parser.add_argument("--machine12-pretrained", type=Path)
    parser.add_argument("--machine12-dictionary", type=Path)
    parser.add_argument("--machine3-fit", type=Path)
    parser.add_argument("--machine3-bundle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument(
        "--torchscript",
        action="store_true",
        help="Include portable CUDA TorchScript inference models",
    )
    parser.add_argument("--scene-pretrained", type=Path)
    parser.add_argument("--scene-dictionary", type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError("Choose a new bundle directory")
    if bool(args.machine3_fit) == bool(args.machine3_bundle):
        parser.error("Provide exactly one of --machine3-fit or --machine3-bundle")
    if (
        args.torchscript
        and args.machine3_fit is not None
        and not (args.scene_pretrained and args.scene_dictionary)
    ):
        parser.error(
            "--torchscript with --machine3-fit needs --scene-pretrained and --scene-dictionary"
        )
    if (
        args.torchscript
        and args.machine12_best_pth is not None
        and not (args.machine12_pretrained and args.machine12_dictionary)
    ):
        parser.error(
            "--machine12-best-pth with --torchscript needs --machine12-pretrained and --machine12-dictionary"
        )

    args.output.mkdir(parents=True)
    artifacts = {}
    if args.machine12_route == "onnx_numeric":
        m12_key, m12_name = "machine12_onnx", "machine12.onnx"
    else:
        m12_key, m12_name = "machine12", "machine12.pth"
    shutil.copy2(args.machine12_weights, args.output / m12_name)
    artifacts[m12_key] = {
        "file": m12_name,
        "sha256": file_sha256(args.output / m12_name),
    }
    if (
        args.torchscript
        and args.machine12_route == "onnx_numeric"
        and args.machine12_best_pth is not None
    ):
        _trace_scene_torchscript(
            args.machine12_architecture,
            args.machine12_pretrained,
            args.machine12_dictionary,
            args.machine12_best_pth,
            args.output / "machine12.pt",
        )
        artifacts["machine12_torchscript"] = {
            "file": "machine12.pt",
            "sha256": file_sha256(args.output / "machine12.pt"),
        }

    if args.machine3_fit is not None:
        plan = json.loads((args.machine3_fit / "plan.json").read_text(encoding="utf-8"))
        result = json.loads(
            (args.machine3_fit / "result.json").read_text(encoding="utf-8")
        )
        shutil.copy2(
            args.machine3_fit / "numeric-scene.onnx", args.output / "machine3.onnx"
        )
        artifacts["machine3_onnx"] = {
            "file": "machine3.onnx",
            "sha256": file_sha256(args.output / "machine3.onnx"),
        }
        if args.torchscript:
            _trace_scene_torchscript(
                plan["arguments"]["architecture"],
                args.scene_pretrained,
                args.scene_dictionary,
                args.machine3_fit / "best.pth",
                args.output / "machine3.pt",
            )
            artifacts["machine3_torchscript"] = {
                "file": "machine3.pt",
                "sha256": file_sha256(args.output / "machine3.pt"),
            }
        m3_meta = {
            "machine3_fit_plan_sha256": file_sha256(args.machine3_fit / "plan.json"),
            "machine3_dataset_sha256": plan["dataset_sha256"],
            "machine3_training_samples": len(plan["train"]),
            "machine3_validation_samples": len(plan["val"]),
            "machine3_independent_test_samples": len(plan["test"]),
            "machine3_selected_epoch": result["best_epoch"],
        }
    else:
        m3_root, m3_manifest = load_bundle(args.machine3_bundle)
        for key, target_name in [
            ("machine3_onnx", "machine3.onnx"),
            ("machine3_torchscript", "machine3.pt"),
        ]:
            if key in m3_manifest["artifacts"]:
                src_file = m3_root / m3_manifest["artifacts"][key]["file"]
                shutil.copy2(src_file, args.output / target_name)
                artifacts[key] = {
                    "file": target_name,
                    "sha256": file_sha256(args.output / target_name),
                }
        m3_meta = {
            k: m3_manifest[k]
            for k in (
                "machine3_fit_plan_sha256",
                "machine3_dataset_sha256",
                "machine3_training_samples",
                "machine3_validation_samples",
                "machine3_independent_test_samples",
                "machine3_selected_epoch",
            )
            if k in m3_manifest
        }

    manifest = {
        "schema_version": 1,
        "version": args.version,
        "scene_characters": "+-0123456789. ",
        "artifacts": artifacts,
        "machine12_evidence_sha256": file_sha256(args.machine12_evidence),
        **m3_meta,
        "annotation_status": "assistant-reviewed; not independently human verified",
        "acceptance_scope": "Research integration; development source videos are not untouched acceptance data",
        "license_notice": "Retain PaddleOCR/RapidOCR and EasyOCR upstream attribution. Private images and fonts are not included.",
    }
    if args.machine12_fit_manifest is not None:
        manifest["machine12_fit_manifest_sha256"] = file_sha256(
            args.machine12_fit_manifest
        )
    if args.machine12_route in {"single_numeric", "onnx_numeric"}:
        manifest.update(schema_version=2, machine12_route=args.machine12_route)
    if args.machine12_downscale != "cubic":
        if args.machine12_route != "onnx_numeric":
            parser.error(
                "--machine12-downscale applies to --machine12-route onnx_numeric"
            )
        manifest["machine12_downscale"] = args.machine12_downscale
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    load_bundle(args.output)
    print("Verified bundle:", args.output)


if __name__ == "__main__":
    main()
