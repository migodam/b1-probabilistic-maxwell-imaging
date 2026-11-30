"""Train both current-domain arms using only independent procedural data."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from implicit_maxwell import predict_all
from train_data import SyntheticDataset, collate_samples, tm_kernel
from vl_current import CurrentNet, Problem, square


TRAIN_ARMS = ("iclm_vl", "vl_som_net")
WEIGHTS = {"image": 1.0, "aux_data": .22, "state": .18, "maxwell_all": .38,
           "held_source": .64, "held_receiver": .48, "missing_pair": .16}
ALPHA_L = .9
SEED = 6410630


@lru_cache(maxsize=6000)
def absorption_kernel(side, dx, wave_number):
    width = dx * side
    return tm_kernel(side, width, wave_number + 1j * ALPHA_L / width).astype(np.complex64)


def write_json(path, obj):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def torch_value(a, device):
    value = np.asarray(a)
    if np.iscomplexobj(value):
        return torch.as_tensor(value, device=device, dtype=torch.complex64)
    return torch.as_tensor(value, device=device, dtype=torch.bool if value.dtype == np.bool_
                           else torch.float32)


def training_problem(batch, device):
    shape = batch["chi"].shape[-2:]
    dx = np.asarray(batch["radius"]) * np.sqrt(np.pi)
    kL = dx * shape[0] * batch["k0"]
    loss_kernel = np.stack([absorption_kernel(shape[0], float(h), float(k))
                            for h, k in zip(dx, batch["k0"])])
    lower = np.zeros(len(dx), dtype=np.float32)
    upper = np.full(len(dx), 20., dtype=np.float32)
    start = np.zeros((len(dx), int(np.prod(shape))), dtype=np.float32)
    in_names = "B_input", "S_input", "Y_input", "mask_input", "kernel"
    inputs = [torch_value(batch[key], device) for key in in_names]
    # Re-express illumination and measured scatter in new, consistent units.
    # Instrumental mismatch is already drawn separately by the data generator.
    unit_gains = np.array([np.exp(np.random.default_rng(m["augmentation_seed"]).uniform(
        np.log(.08), np.log(2.4))) for m in batch["meta"]], dtype=np.float32)
    gains = torch_value(unit_gains[:, None, None], device)
    inputs[0] = inputs[0] * gains
    inputs[2] = inputs[2] * gains
    p = Problem(*inputs, torch_value(loss_kernel, device), shape,
                *(torch_value(arr, device) for arr in (dx * batch["k0"], kL, lower, upper, start)),
                alpha_L=ALPHA_L)
    target_names = "B", "S", "chi", "Y_target", "target_mask", "held_source_mask", "held_receiver_mask", "missing_pair_mask"
    targets = {key: torch_value(batch[key], device) for key in target_names}
    targets["B"] = targets["B"] * gains
    targets["Y_target"] = targets["Y_target"] * gains
    return p, targets


def relative_error(pred, truth, mask):
    # Per-object ratios. Truly empty diagnostic subsets have weight zero.
    err = square(torch.where(mask, pred - truth, 0)).sum(dim=(1, 2))
    denom = square(torch.where(mask, truth, 0)).sum(dim=(1, 2))
    return err / denom.clamp_min(1e-10)


def loss_terms(p, predicted, target):
    m = predicted["material"]
    truth = target["chi"].flatten(1)
    err = square(m - truth)
    truth_power = square(truth).sum(dim=1).clamp_min(1e-8)
    l2 = err.sum(dim=1) / truth_power
    background = torch.where(truth <= .02, err, 0).sum(dim=1) / truth_power
    # State uses the native defect, normalized by a fixed truth/illumination
    # energy so a prediction cannot lower this penalty by inflating itself.
    state_scale = square(truth[:, :, None] * p.B).sum(dim=(1, 2)).clamp_min(1e-8)
    original, residual = predict_all(m, target["B"], target["S"], p.lossless)
    target_y = target["Y_target"]
    losses = {
        "image": l2 + .35 * background,
        "aux_data": relative_error(predicted["data"] + p.Y, p.Y, p.mask),
        "state": square(predicted["state"]).sum(dim=(1, 2)) / state_scale,
        "maxwell_all": relative_error(original, target_y, target["target_mask"]),
        "held_source": relative_error(original, target_y, target["held_source_mask"]),
        "held_receiver": relative_error(original, target_y, target["held_receiver_mask"]),
        "missing_pair": relative_error(original, target_y, target["missing_pair_mask"]),
    }
    loss = sum(losses[key] * weight for key, weight in WEIGHTS.items())
    metric = dict(**losses, total=loss, l2=l2.sqrt(), background=background.sqrt())
    return loss.mean(), metric, residual.max()


def batches(dataset, n_batch, seed):
    groups = {}
    for index in range(len(dataset)):
        groups.setdefault(dataset.side(index), []).append(index)
    rng = np.random.default_rng(seed)
    slots = []
    for group in groups.values():
        rng.shuffle(group)
        slots.extend([group[i:i+n_batch] for i in range(0, len(group), n_batch)])
    rng.shuffle(slots)
    return slots


def iterate(model_set, opts, data, args, epoch, training):
    data.set_epoch(epoch)
    sizes = batches(data, args.batch, SEED + (epoch if training else 0))
    metrics = {name: {} for name in model_set}
    max_residual = {name: 0 for name in model_set}
    costs = {name: Counter() for name in model_set}
    count = 0
    for model in model_set.values():
        model.train(training)
    for step, indexes in enumerate(sizes, 1):
        batch = collate_samples([data[i] for i in indexes])
        p, target = training_problem(batch, args.device)
        setup_counts = p.counts.copy()
        for name, model in model_set.items():
            before = p.counts.copy()
            with torch.set_grad_enabled(training):
                out = model(p)
                loss, stats, residual = loss_terms(p, out, target)
                if training:
                    optimizer = opts[name]
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
                    optimizer.step()
                    stats["gradient_norm"] = nnorm[None] * len(indexes)
            summary = torch.stack([value.detach().sum() for value in stats.values()]).cpu().tolist()
            if not np.isfinite(summary).all():
                raise ValueError(f"Nonfinite loss in {name} at {data.role}/{epoch}/{step}")
            for key, value in zip(stats, summary):
                metrics[name][key] = metrics[name].get(key, 0.) + value
            max_residual[name] = max(max_residual[name], float(residual.detach().cpu()))
            costs[name].update((p.counts - before) + setup_counts)
            del out, loss, stats
        count += len(indexes)
        if training and (step == 1 or step % 32 == 0 or step == len(sizes)):
            print(f"epoch {epoch:02d} train {step}/{len(sizes)} specimens {count} "
                  + "  ".join(f"{name}={metrics[name]['total'] / count:.4f}" for name in model_set), flush=True)
    return {
        name: dict(**{key: value / count for key, value in roll.items()},
                   max_original_forward_relative_residual=max_residual[name],
                   cost=dict(costs[name]), independent_materials=count)
        for name, roll in metrics.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-count", type=int, default=1536)
    parser.add_argument("--validation-count", type=int, default=192)
    parser.add_argument("--views", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--only", choices=TRAIN_ARMS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
    train = SyntheticDataset(args.data, "train", args.train_count, views=args.views, offset=args.offset)
    val = SyntheticDataset(args.data, "validation", args.validation_count, views=args.views, offset=args.offset)
    names = [args.only] if args.only else list(TRAIN_ARMS)
    models = {name: CurrentNet(name, args.width).to(args.device) for name in names}
    opts = {name: torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
            for name, model in models.items()}
    report = {
        "seed": SEED, "started_utc": datetime.now(timezone.utc).isoformat(),
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "torch": torch.__version__,
        "device_name": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else "CPU",
        "parameters": {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()},
        "loss_weights": WEIGHTS, "alpha_L": ALPHA_L,
        "selection": "minimum full original-Maxwell and material validation objective on fixed independent specimens",
        "epochs": [],
        "best": {},
    }
    begin = 1
    if args.resume:
        # The latest checkpoint is per arm. Crossing a partial epoch reruns it.
        saved = [torch.load(args.out / (name + "_last.pt"), map_location="cpu", weights_only=True)
                 for name in names]
        old_report = json.loads((args.out / "TRAINING.json").read_text())
        if min(v["epoch"] for v in saved) != max(v["epoch"] for v in saved):
            raise ValueError("Different per-arm resume epochs")
        begin = saved[0]["epoch"] + 1
        if old_report["parameters"] != report["parameters"]:
            raise ValueError("Training width or arms changed")
        for name, value in zip(names, saved):
            models[name].load_state_dict(value["weights"])
            opts[name].load_state_dict(value["optimizer"])
        report.update(epochs=old_report["epochs"], best=old_report["best"], started_utc=old_report["started_utc"])
    for epoch in range(begin, args.epochs + 1):
        t0, c0 = perf_counter(), process_time()
        lr = .002 if epoch <= 6 else (.001 if epoch <= 12 else .0004)
        for opt in opts.values():
            for group in opt.param_groups:
                group["lr"] = lr
        training = iterate(models, opts, train, args, epoch, True)
        validation = iterate(models, opts, val, args, epoch, False)
        result = dict(epoch=epoch, learning_rate=lr, wall_s=perf_counter() - t0,
                      cpu_s=process_time() - c0, train=training, validation=validation)
        report["epochs"].append(result)
        for name, model in models.items():
            target = args.out / (name + "_last.pt")
            tmp = target.with_suffix(".tmp.pt")
            torch.save(dict(epoch=epoch, weights=model.state_dict(), optimizer=opts[name].state_dict()), tmp)
            tmp.replace(target)
            quality = validation[name]["total"]
            if name not in report["best"] or quality < report["best"][name]["total"]:
                report["best"][name] = dict(epoch=epoch, total=quality, file=name+".pt")
                target = args.out / (name + ".pt")
                tmp = target.with_suffix(".tmp.pt")
                torch.save(dict(epoch=epoch, width=args.width, arm=name, weights=model.state_dict(),
                                validation=validation[name]), tmp)
                tmp.replace(target)
        write_json(args.out / "TRAINING.json", report)
        print(f"epoch {epoch:02d} wall {result['wall_s']:.2f}s  "
              + "  ".join(f"{name} held={validation[name]['held_source']:.4f}/"
                           f"{validation[name]['held_receiver']:.4f} l2={validation[name]['l2']:.4f}"
                           for name in names), flush=True)


if __name__ == "__main__":
    main()
