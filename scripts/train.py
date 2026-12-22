"""Train an IED model with Lightning and W&B tracking.

Run with:
    uv run python scripts/train.py --config configs/train.yaml -o trainer.max_epochs=5 -o wandb.mode=disabled
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import lightning as L
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger

from ied_detector.training import MODEL_REGISTRY, DataConfig, IEDDataModule

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG_DIR = REPO_ROOT / "configs" / "models"
LIBRARIES = ("torch", "lightning", "torchmetrics", "numpy", "scipy", "mne", "wandb")


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for item in overrides or []:
        key, _, value = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(value)
    return cfg


def git_revision() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def library_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for lib in LIBRARIES:
        try:
            versions[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            versions[lib] = None
    return versions


def model_config(name: str) -> dict[str, Any]:
    path = MODEL_CONFIG_DIR / f"{name}.yaml"
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}


def shareable(cfg: dict[str, Any]) -> dict[str, Any]:
    """Config without local paths or patient identifiers, for W&B."""
    out = copy.deepcopy(cfg)
    data = out.get("data", {})
    for key in ("root", "split_path"):
        if data.get(key):
            data[key] = Path(data[key]).name
    if data.get("subjects") is not None:
        data["subjects"] = len(data["subjects"])
    out.pop("output_dir", None)
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "train.yaml"))
    parser.add_argument("-o", "--override", action="append", default=[], metavar="KEY=VALUE",
                        help="Override a config value using dotted keys (value parsed as YAML)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.override)

    seed = int(cfg["seed"])
    L.seed_everything(seed, workers=True)

    model_name = cfg["model"]["name"]
    if model_name not in MODEL_REGISTRY:
        raise SystemExit(f"Unknown model {model_name!r}; registered: {sorted(MODEL_REGISTRY)}")
    run_name = cfg.get("run_name") or f"{model_name}-{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = Path(cfg["output_dir"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    dm = IEDDataModule(DataConfig(**cfg["data"]))
    dm.setup("fit")

    opt = dict(cfg["optimizer"])
    if opt.get("pos_weight") == "auto":
        opt["pos_weight"] = dm.train_pos_weight()
    arch = {**model_config(model_name), **{k: v for k, v in cfg["model"].items() if k != "name"}}
    model = MODEL_REGISTRY[model_name](window_samples=dm.window_samples, sfreq=dm.cfg.sfreq, **opt, **arch)

    metadata = {
        "run_name": run_name,
        "seed": seed,
        "model": {"name": model_name, **arch},
        "parameters": sum(p.numel() for p in model.parameters()),
        "resolved_pos_weight": opt.get("pos_weight"),
        "data": dm.summary(),
        "git": git_revision(),
        "libraries": library_versions(),
        "command": [Path(sys.argv[0]).name, *(argv if argv is not None else sys.argv[1:])],
    }

    loggers: list[Any] = [CSVLogger(run_dir, name="csv", version="")]
    wandb_cfg = cfg.get("wandb", {})
    if wandb_cfg.get("mode", "disabled") != "disabled":
        wandb_logger = WandbLogger(
            project=wandb_cfg.get("project"), entity=wandb_cfg.get("entity"), name=run_name,
            save_dir=str(run_dir), mode=wandb_cfg["mode"], log_model=wandb_cfg.get("log_model", False),
            tags=wandb_cfg.get("tags") or None)
        wandb_logger.experiment.config.update({"config": shareable(cfg), **{k: v for k, v in metadata.items()
                                                                           if k != "command"}})
        loggers.append(wandb_logger)

    ckpt_cfg = cfg["checkpoint"]
    checkpoint = ModelCheckpoint(
        dirpath=run_dir / "checkpoints", monitor=ckpt_cfg["monitor"], mode=ckpt_cfg["mode"],
        save_top_k=ckpt_cfg["save_top_k"], save_last=ckpt_cfg["save_last"],
        filename="epoch{epoch:03d}", auto_insert_metric_name=False)
    trainer = L.Trainer(**cfg["trainer"], logger=loggers, callbacks=[checkpoint], default_root_dir=run_dir)
    trainer.fit(model, datamodule=dm)

    best = checkpoint.best_model_path or checkpoint.last_model_path
    metadata["checkpoint"] = {
        "best": Path(best).name if best else None,
        "last": Path(checkpoint.last_model_path).name if checkpoint.last_model_path else None,
        "monitor": ckpt_cfg["monitor"],
        "best_score": float(checkpoint.best_model_score) if checkpoint.best_model_score is not None else None,
        "epochs": trainer.current_epoch,
    }
    if cfg.get("run_test"):
        metadata["test"] = trainer.test(model, datamodule=dm, ckpt_path=best or None)
    for logger in loggers:
        if isinstance(logger, WandbLogger):
            logger.experiment.summary.update({f"checkpoint/{k}": v for k, v in metadata["checkpoint"].items()})
            logger.experiment.finish()
    (run_dir / "run_metadata.json").write_text(
        json.dumps({**metadata, "config": cfg}, indent=2, default=str) + "\n", encoding="utf-8")
    return {"run_dir": run_dir, "best_checkpoint": best, "metadata": metadata, "trainer": trainer}


if __name__ == "__main__":
    main()
