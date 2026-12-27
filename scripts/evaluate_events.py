"""Event-level comparison of trained IED models and the rule-based detector.

Rules are shared by all methods (see ``ied_detector.training.events``). Select thresholds on
validation first, then evaluate the test partition with those thresholds fixed:

    uv run python scripts/evaluate_events.py --run outputs/runs/temporal_cnn-A --run outputs/runs/spatial_cnn-B \\
        --detector --partition val --output outputs/event_eval/val.json
    uv run python scripts/evaluate_events.py --run ... --detector --partition test \\
        --selection outputs/event_eval/val.json --output outputs/event_eval/test.json

The detector was developed and benchmarked on Falach, so these subjects are not an independent test
set for it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ied_detector.data_loader import load_recording
from ied_detector.detector import DetectorConfig, rescore_candidates, scan_range
from ied_detector.training import MODEL_REGISTRY, DataConfig, IEDDataModule
from ied_detector.training.events import (EvalRecording, coverage_report, evaluate, model_eval_recordings,
                                          select_threshold, sweep)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import REPO_ROOT, load_config  # noqa: E402

MODEL_THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)
DETECTOR_THRESHOLDS = np.round(np.arange(0.20, 0.951, 0.05), 2)
DETECTOR_NOTE = "Rule-based detector was developed on Falach; these subjects are not independent test data for it."


def load_run(run_dir: Path) -> tuple[str, str, dict[str, Any], Path]:
    """``(run_name, model_name, config, best_checkpoint)`` from a ``scripts/train.py`` run directory."""
    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    best = meta["checkpoint"]["best"] or meta["checkpoint"]["last"]
    if not best:
        raise SystemExit(f"{run_dir}: no checkpoint recorded")
    return meta["run_name"], meta["model"]["name"], meta["config"], run_dir / "checkpoints" / best


def detector_eval_recordings(dm: IEDDataModule, partition: str) -> list[EvalRecording]:
    base = DetectorConfig(floor_score=0.20)
    out = []
    for rec in dm.datasets[partition].recordings:
        raw = scan_range(load_recording(dm._infos[rec.key]), cfg=base)

        def events_at(thr: float, raw=raw) -> np.ndarray:
            scored = rescore_candidates(raw, dataclasses.replace(base, confidence_threshold=thr), apply_filters=True)
            return scored["peak_sec"].to_numpy(np.float64) if not scored.empty else np.empty(0)

        out.append(EvalRecording(rec.key, rec.subject_id, rec.data.shape[1] / dm.cfg.sfreq,
                                 list(rec.annotations.reviewed), np.asarray(rec.annotations.onsets), events_at))
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", default=[], type=Path, help="Training run directory")
    parser.add_argument("--detector", action="store_true", help="Include the rule-based detector")
    parser.add_argument("--partition", choices=("val", "test"), default="val")
    parser.add_argument("--selection", type=Path, help="Validation result JSON with fixed thresholds (required for test)")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "train.yaml"),
                        help="Data config when no --run is given")
    parser.add_argument("-o", "--override", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--tolerance", type=float, default=0.5, help="Matching tolerance (s)")
    parser.add_argument("--merge-gap", type=float, default=0.0, help="Merge positive windows this close (s)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not args.run and not args.detector:
        parser.error("give at least one --run or --detector")

    runs = [load_run(r) for r in args.run]
    eval_keys = ("root", "split_path", "split_seed", "val_fraction", "test_fraction",
                 "subjects", "review_coverage", "review_overrides")
    if runs:
        eval_sigs = {json.dumps({k: cfg["data"].get(k) for k in eval_keys}, sort_keys=True) for _, _, cfg, _ in runs}
        if len(eval_sigs) > 1:
            raise SystemExit("Runs use different splits or review settings; compare on identical partitions")
    base_data_cfg = runs[0][2]["data"] if runs else load_config(args.config, args.override)["data"]

    selection: dict[str, Any] | None = None
    if args.partition == "test":
        if args.selection is None:
            raise SystemExit("Test evaluation requires --selection from a validation run (thresholds are fixed on val)")
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        if selection.get("partition") != "val":
            raise SystemExit(f"{args.selection} is not a validation result")
        if selection["rules"] != {"tolerance_sec": args.tolerance, "merge_gap_sec": args.merge_gap}:
            raise SystemExit("Matching/merging rules differ from the validation selection")

    dm_cache: dict[str, IEDDataModule] = {}

    def get_dm(d_cfg: dict[str, Any], ckpt_path: Path | None) -> IEDDataModule:
        key = json.dumps(d_cfg, sort_keys=True)
        if key not in dm_cache:
            module = IEDDataModule(DataConfig(**d_cfg))
            if ckpt_path is not None:
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                state = ckpt.get(IEDDataModule.__qualname__)
                if state:
                    module.load_state_dict(state)
            module.setup("validate" if args.partition == "val" else "test")
            dm_cache[key] = module
        return dm_cache[key]

    dm = get_dm(base_data_cfg, runs[0][3] if runs else None)
    if selection and selection["split_version"] != dm.summary()["split_version"]:
        raise SystemExit("Split version differs from the validation selection")
    if selection and len(dm_cache) == 1 and selection["data_version"] != dm.data_version():
        raise SystemExit("Data version differs from the validation selection")

    methods: dict[str, tuple[list[EvalRecording], np.ndarray]] = {}
    for name, model_name, run_cfg, ckpt_path in runs:
        run_dm = get_dm(run_cfg["data"], ckpt_path)
        run_scale = run_dm.scale or (0.0, 1.0)
        model = MODEL_REGISTRY[model_name].load_from_checkpoint(ckpt_path, map_location="cpu")
        recs = model_eval_recordings(model, run_dm.datasets[args.partition].recordings, run_dm.cfg, run_scale, args.merge_gap)
        methods[name] = (recs, MODEL_THRESHOLDS)
    if args.detector:
        methods["rule_based_detector"] = (detector_eval_recordings(dm, args.partition), DETECTOR_THRESHOLDS)

    any_recs = next(iter(methods.values()))[0]
    result: dict[str, Any] = {
        "partition": args.partition,
        "data_version": dm.data_version(),
        "split_version": dm.summary()["split_version"],
        "rules": {"tolerance_sec": args.tolerance, "merge_gap_sec": args.merge_gap},
        "annotation_coverage": coverage_report(any_recs),
        "notes": [DETECTOR_NOTE] if args.detector else [],
        "methods": {},
    }
    for name, (recs, thresholds) in methods.items():
        if selection is None:
            table = sweep(recs, thresholds, args.tolerance)
            thr = select_threshold(table)
            entry = {"threshold": thr, "metrics": evaluate(recs, thr, args.tolerance),
                     "sweep": table.to_dict(orient="records")}
        else:
            if name not in selection["methods"]:
                raise SystemExit(f"{name!r} has no validation-selected threshold in {args.selection}")
            thr = selection["methods"][name]["threshold"]
            entry = {"threshold": thr, "metrics": evaluate(recs, thr, args.tolerance)}
        result["methods"][name] = entry
        m = entry["metrics"]
        print(f"{name:32s} thr={thr:.2f} sens={m['sensitivity']:.3f} prec={m['precision']:.3f} "
              f"f1={m['f1']:.3f} fp/h={m['fp_per_hour']:.1f}")
    print("Coverage:", result["annotation_coverage"])
    for note in result["notes"]:
        print("Note:", note)

    output = args.output or REPO_ROOT / "outputs" / "event_eval" / f"{args.partition}-{datetime.now():%Y%m%d-%H%M%S}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
