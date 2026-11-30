"""Shared single-device training entry point, with no official-test access."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .config import TrainConfig, learning_rate_for_epoch
from .data import SyntheticCIFAR10, build_datasets
from .models import ResNet20
from .objectives import OBJECTIVES, cutout
from .runtime import Runtime, environment_info


DEFAULT_TPU_MOUNT = "/mnt/group"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def save_checkpoint(path, value):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(cpu_tree(value), temporary)
    os.replace(temporary, path)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def make_loader(dataset, config, epoch, training):
    generator = torch.Generator().manual_seed(config.seed + epoch * 100003 + int(training))
    return DataLoader(
        dataset, batch_size=config.batch_size, shuffle=training,
        drop_last=training, num_workers=config.num_workers,
        generator=generator, worker_init_fn=seed_worker,
        persistent_workers=False,
    )


def evaluate(model, loader, runtime, batch_size, max_batches=None):
    """Pad the final batch for TPU graph stability; exclude pads from metrics."""
    model.eval()
    totals = torch.zeros(3, device=runtime.device)
    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            count = len(labels)
            if count < batch_size:
                images = torch.cat([images, torch.zeros((batch_size - count, *images.shape[1:]), dtype=images.dtype)])
                labels = torch.cat([labels, torch.zeros(batch_size - count, dtype=labels.dtype)])
            mask = (torch.arange(batch_size) < count).to(runtime.device)
            images, labels = images.to(runtime.device), labels.to(runtime.device)
            logits = model(images)
            losses = F.cross_entropy(logits, labels, reduction="none")
            totals += torch.stack([(losses * mask).sum(), ((logits.argmax(1) == labels) * mask).sum(), mask.sum()])
            runtime.sync()
    runtime.sync()
    loss_sum, correct, count = totals.cpu().tolist()
    if count == 0:
        raise RuntimeError("Validation processed no samples")
    return {"loss": loss_sum / count, "accuracy": correct / count, "samples": int(count)}


def train_epoch(model, loader, optimizer, config, runtime):
    model.train()
    totals = torch.zeros(5, device=runtime.device)
    started = time.perf_counter()
    first_step_seconds = None
    for batch_index, (images, labels) in enumerate(loader):
        if config.max_train_batches is not None and batch_index >= config.max_train_batches:
            break
        step_start = time.perf_counter()
        images = cutout(images, config.cutout_length)
        images, labels = images.to(runtime.device), labels.to(runtime.device)
        optimizer.zero_grad(set_to_none=True)
        result = OBJECTIVES[config.method](model, images, labels, config)
        result.loss.backward()
        runtime.step(optimizer)
        if first_step_seconds is None:
            first_step_seconds = time.perf_counter() - step_start
        n = len(labels)
        totals += torch.stack([
            result.loss.detach() * n,
            (result.logits.detach().argmax(1) == labels).sum(),
            result.loss.new_tensor(n),
            result.classification_loss.detach() * n,
            result.auxiliary_loss.detach() * n,
        ])
    runtime.sync()
    loss, correct, count, classification, auxiliary = totals.cpu().tolist()
    seconds = time.perf_counter() - started
    if count == 0 or not np.isfinite(loss):
        raise RuntimeError("Training processed no samples or produced a nonfinite loss")
    return {
        "loss": loss / count, "classification_loss": classification / count,
        "auxiliary_loss": auxiliary / count, "accuracy": correct / count,
        "samples": int(count), "seconds": seconds,
        "images_per_second": count / seconds,
        "first_step_seconds": first_step_seconds,
    }


def require_tpu_mount(tpu_mount, **paths):
    """Require real mounted storage so a TPU run can survive VM teardown."""
    mount = Path(tpu_mount).resolve()
    if not mount.is_dir() or not os.path.ismount(mount):
        raise RuntimeError(f"Mount persistent TPU storage at {mount} before a TPU run")
    for key, path in paths.items():
        if not Path(path).resolve().is_relative_to(mount):
            raise ValueError(f"TPU {key} must be inside {mount}")


def require_shared_paths(config, tpu_mount=DEFAULT_TPU_MOUNT):
    if config.backend != "cpu":
        require_tpu_mount(tpu_mount, output_root=config.output_root,
                          data_root=config.data_root, split_path=config.split_path)


def source_manifest(destination=None):
    root = Path(__file__).resolve().parents[2]
    files = sorted((root / "src" / "ece661").glob("*.py"))
    files += sorted((root / "configs").glob("*.json"))
    files += [root / "pyproject.toml"] + sorted(root.glob("requirements*.txt"))
    hashes = {}
    for file in files:
        if file.is_file():
            relative = file.relative_to(root)
            hashes[str(relative).replace("\\", "/")] = hashlib.sha256(file.read_bytes()).hexdigest()
            if destination is not None:
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, target)
    return hashes


def git_revision():
    try:
        root = Path(__file__).resolve().parents[2]
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(config, resume=False, *, tpu_mount=DEFAULT_TPU_MOUNT):
    config.validate()
    if config.method not in OBJECTIVES:
        raise ValueError(f"Unregistered method: {config.method}. Register its objective before run().")
    require_shared_paths(config, tpu_mount)
    run_dir = Path(config.output_root) / config.name
    if resume:
        if not (run_dir / "last.pt").is_file():
            raise FileNotFoundError("--resume requires last.pt in this run directory")
    else:
        # mkdir(exist_ok=False) protects every existing run, including partial runs.
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(exist_ok=False)
    lock = run_dir / ".running.lock"
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError("Run is locked. Check the old process before removing .running.lock.") from exc
    os.close(lock_fd)
    metadata = {"status": "initializing", "started_utc": utc_now()}
    invocation_started = False
    session_started = time.perf_counter()
    try:
        torch.set_num_threads(config.cpu_threads)
        runtime = Runtime(config.backend, config.seed)
        if config.synthetic:
            training = SyntheticCIFAR10(config.synthetic_train_size, config.split_seed)
            validation = SyntheticCIFAR10(config.synthetic_val_size, config.split_seed + 1)
            split_hash = None
        else:
            training, validation = build_datasets(config.data_root, config.split_path, config.split_seed, config.download)
            split_hash = hashlib.sha256(Path(config.split_path).read_bytes()).hexdigest()
        if len(training) < config.batch_size:
            raise ValueError("Training set must contain a full batch")
        model = ResNet20(rotation_head=config.rotation_weight > 0).to(runtime.device)
        optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate, momentum=config.momentum, weight_decay=config.weight_decay)
        history, start_epoch, best_accuracy = [], 1, -1.0
        manifest = source_manifest()
        if resume:
            # Only resume our own local checkpoints; torch pickle is trusted input.
            saved = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
            if saved.get("schema_version") != 1:
                raise ValueError("Unsupported checkpoint schema")
            old_config, new_config = dict(saved["config"]), config.to_dict()
            for key in ("epochs", "download"):
                old_config.pop(key, None)
                new_config.pop(key, None)
            if json.dumps(old_config, sort_keys=True) != json.dumps(new_config, sort_keys=True):
                raise ValueError("Resume configuration differs from checkpoint (only epochs/download may change)")
            if TrainConfig(**saved["config"]).is_pilot and not config.is_pilot:
                raise ValueError("A pilot cannot be promoted to a formal run; start a new 160-epoch run")
            if saved["source_manifest"] != manifest or saved["split_sha256"] != split_hash:
                raise ValueError("Code or split changed since checkpoint; start a new named run")
            if saved["environment"]["packages"] != environment_info()["packages"]:
                raise ValueError("Package versions changed since checkpoint")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            runtime.restore_rng(saved["rng"])
            history = saved["history"]
            start_epoch = saved["epoch"] + 1
            best_accuracy = saved["best_val_accuracy"]
            if config.epochs < saved["epoch"]:
                raise ValueError("epochs cannot precede the saved epoch")
        else:
            source_manifest(run_dir / "code")
        if not config.synthetic:
            shutil.copyfile(config.split_path, run_dir / "split.npz")
        metadata = {
            "status": "running", "started_utc": utc_now(), "resume": resume,
            "backend": config.backend, "device": str(runtime.device), "precision": "float32",
            "xla_mat_mul_precision": runtime.xla_mat_mul_precision,
            "synthetic": config.synthetic, "pilot": config.is_pilot,
            "selection_eligible": not config.is_pilot,
            "train_size": len(training), "validation_size": len(validation),
            "train_drop_last": True, "dropped_train_per_full_epoch": len(training) % config.batch_size,
            "validation_padding_masked": True, "official_test_used": False,
            "split_sha256": split_hash, "source_manifest": manifest,
            "git_revision": git_revision(), "environment": environment_info(),
            "installed_packages": dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions() if d.metadata["Name"])),
            "platform_cost_usd": None,
        }
        write_json(run_dir / "config.json", config.to_dict())
        write_json(run_dir / "metadata.json", metadata)
        invocation_started = True
        # Rebuild the journal from the authoritative last checkpoint, including
        # recovery after a crash between checkpoint and metrics writes.
        (run_dir / "metrics.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in history), encoding="utf-8")
        with (run_dir / "attempts.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"started_utc": metadata["started_utc"], "resume": resume, "from_epoch": start_epoch, "target_epoch": config.epochs}) + "\n")
        for epoch in range(start_epoch, config.epochs + 1):
            lr = learning_rate_for_epoch(config, epoch)
            for group in optimizer.param_groups:
                group["lr"] = lr
            train_loader = make_loader(training, config, epoch, True)
            val_loader = make_loader(validation, config, epoch, False)
            train_metrics = train_epoch(model, train_loader, optimizer, config, runtime)
            val_start = time.perf_counter()
            val_metrics = evaluate(model, val_loader, runtime, config.batch_size, config.max_val_batches)
            val_metrics["seconds"] = time.perf_counter() - val_start
            if not np.isfinite(val_metrics["loss"]):
                raise RuntimeError("Nonfinite validation loss")
            record = {"epoch": epoch, "learning_rate": lr, "train": train_metrics, "validation": val_metrics}
            history.append(record)
            improved = val_metrics["accuracy"] > best_accuracy
            best_accuracy = max(best_accuracy, val_metrics["accuracy"])
            checkpoint = {
                "schema_version": 1, "epoch": epoch, "config": config.to_dict(),
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "rng": runtime.rng_state(), "history": history, "best_val_accuracy": best_accuracy,
                "split_sha256": split_hash, "source_manifest": manifest,
                "environment": environment_info(), "selection_eligible": not config.is_pilot,
            }
            # Write best before last: if interrupted, the prior last checkpoint
            # remains authoritative and the deterministic epoch is safely rerun.
            if improved:
                save_checkpoint(run_dir / "best.pt", checkpoint)
            save_checkpoint(run_dir / "last.pt", checkpoint)
            (run_dir / "metrics.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in history), encoding="utf-8")
            print(json.dumps(record, allow_nan=False), flush=True)
        metadata.update(status="completed", finished_utc=utc_now(), completed_epochs=config.epochs,
                        best_val_accuracy=best_accuracy, session_seconds=time.perf_counter() - session_started)
        write_json(run_dir / "metadata.json", metadata)
        return run_dir
    except BaseException as exc:
        # Do not erase the prior metadata if a resume precondition was rejected.
        failure = {"status": "failed", "time_utc": utc_now(), "error_type": type(exc).__name__, "session_seconds": time.perf_counter() - session_started}
        write_json(run_dir / "failure.json", failure)
        if invocation_started:
            metadata.update(status="failed", failed_utc=failure["time_utc"], error_type=failure["error_type"])
            write_json(run_dir / "metadata.json", metadata)
        raise
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--backend", choices=["cpu", "torchtpu", "xla"])
    parser.add_argument("--tpu-mount", default=DEFAULT_TPU_MOUNT,
                        help="Mounted persistent storage for TPU paths (default: %(default)s)")
    for flag in ("name", "data-root", "split-path", "output-root"):
        parser.add_argument("--" + flag)
    for flag in ("epochs", "max-train-batches", "max-val-batches", "num-workers"):
        parser.add_argument("--" + flag, type=int)
    parser.add_argument("--download", action="store_true", default=None)
    parser.add_argument("--resume", action="store_true")
    args = vars(parser.parse_args())
    resume = args.pop("resume")
    tpu_mount = args.pop("tpu_mount")
    config = TrainConfig.from_file(args.pop("config")).override(**args)
    print(f"Run saved to: {run(config, resume=resume, tpu_mount=tpu_mount)}")


if __name__ == "__main__":
    main()
