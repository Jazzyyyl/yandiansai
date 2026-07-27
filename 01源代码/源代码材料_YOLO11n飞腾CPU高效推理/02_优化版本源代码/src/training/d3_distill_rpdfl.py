from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.d3_dfl_distill_utils import (  # noqa: E402
    forward_raw,
    image_batch,
    load_yolo_model,
    prediction_to_bcn,
    raw_level_expected_distance,
    resolve_split,
    save_json,
    select_images,
    torch_device_name,
)
from src.training.d3_regmax_train import (  # noqa: E402
    ensure_data_yaml,
    ensure_regmax_patch,
    ensure_rpdfl_patch,
    ensure_weights,
    make_variant_yaml,
    model_state_dict,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Teacher-distill a D3 Range-Preserving DFL student")
    parser.add_argument("--teacher", default="models/raw/yolo11n.pt")
    parser.add_argument("--regmax", type=int, required=True)
    parser.add_argument("--rp-range", type=float, default=15.0)
    parser.add_argument("--dfl-centers", default="", help="Optional comma/space-separated decoded DFL centers")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--data", default="datasets/coco2017/coco_train2017_2k.yaml")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--distill-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=20260610)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--topk", type=int, default=256)
    parser.add_argument("--alpha-dfl", type=float, default=1.0)
    parser.add_argument("--alpha-box", type=float, default=1.0)
    parser.add_argument("--alpha-cls", type=float, default=0.25)
    parser.add_argument("--finetune-box", type=float, default=7.5)
    parser.add_argument("--finetune-cls", type=float, default=0.5)
    parser.add_argument("--finetune-dfl", type=float, default=1.5)
    parser.add_argument("--train-scope", choices=["box_head", "detect_head", "all"], default="all")
    parser.add_argument("--project", default="outputs/d3_drp_dfl")
    parser.add_argument("--name", default="")
    parser.add_argument("--arch-dir", default="models/arch/d3")
    parser.add_argument("--json", default="")
    parser.add_argument("--csv", default="results/raw_csv/d3_drp_dfl_train_matrix.csv")
    parser.add_argument("--md", default="")
    parser.add_argument("--init-only", action="store_true")
    return parser.parse_args()


def set_dfl_env(regmax: int, rp_range: float, dfl_centers: str = "") -> None:
    os.environ["YOLO_DFL_REG_MAX"] = str(regmax)
    if dfl_centers.strip():
        centers = [x for x in dfl_centers.replace(",", " ").split() if x.strip()]
        if len(centers) != int(regmax):
            raise ValueError(f"--dfl-centers length {len(centers)} != regmax {regmax}")
        os.environ["YOLO_DFL_CENTERS"] = " ".join(centers)
    else:
        os.environ.pop("YOLO_DFL_CENTERS", None)
    if rp_range > 0:
        os.environ["YOLO_DFL_RP_RANGE"] = str(rp_range)
    else:
        os.environ.pop("YOLO_DFL_RP_RANGE", None)


def dfl_centers(count: int, rp_range: float, dfl_centers_raw: str = ""):
    import torch

    centers_raw = dfl_centers_raw.strip() or os.environ.get("YOLO_DFL_CENTERS", "").strip()
    if rp_range > 0 and centers_raw:
        values = [float(x) for x in centers_raw.replace(",", " ").split() if x.strip()]
        if len(values) != int(count):
            raise ValueError(f"YOLO_DFL_CENTERS length {len(values)} != count {count}")
        return torch.tensor(values, dtype=torch.float32)
    if rp_range > 0:
        return torch.linspace(0.0, float(rp_range), count)
    return torch.arange(count, dtype=torch.float32)


def resample_dfl_axis(
    source: Any,
    teacher_regmax: int,
    student_regmax: int,
    student_rp_range: float,
    student_dfl_centers: str = "",
):
    import torch

    src = source.detach()
    rest = src.shape[1:]
    src = src.reshape(4, teacher_regmax, *rest)
    centers = dfl_centers(student_regmax, student_rp_range, student_dfl_centers).to(src.device)
    out = []
    for center in centers:
        lo = int(torch.floor(center).item())
        hi = int(torch.ceil(center).item())
        lo = max(0, min(lo, teacher_regmax - 1))
        hi = max(0, min(hi, teacher_regmax - 1))
        if lo == hi:
            value = src[:, lo]
        else:
            w = float(center.item() - lo)
            value = src[:, lo] * (1.0 - w) + src[:, hi] * w
        out.append(value)
    return torch.stack(out, dim=1).reshape(4 * student_regmax, *rest)


def partial_slice(source: Any, target: Any):
    out = target.detach().clone()
    slices = tuple(slice(0, min(int(s), int(d))) for s, d in zip(source.shape, target.shape))
    out[slices] = source.detach()[slices].to(out.device, out.dtype)
    loaded = 1
    for item in slices:
        loaded *= int(item.stop)
    return out, loaded


def load_resampled_teacher_weights(model: Any, teacher: Path, regmax: int, rp_range: float, dfl_centers_raw: str = "") -> Dict[str, Any]:
    import torch
    from ultralytics import YOLO

    set_dfl_env(16, 0.0)
    source = YOLO(str(teacher))
    src_state = model_state_dict(source)
    dst_state = model_state_dict(model)
    loaded: Dict[str, Any] = {}
    skipped: List[Dict[str, Any]] = []
    matched = 0
    dfl_resampled = 0
    sliced = 0
    loaded_params = 0

    for key, dst in dst_state.items():
        src = src_state.get(key)
        if not isinstance(src, torch.Tensor) or not isinstance(dst, torch.Tensor):
            continue
        if tuple(src.shape) == tuple(dst.shape):
            loaded[key] = src.detach().clone()
            matched += 1
            loaded_params += int(dst.numel())
        elif src.ndim >= 1 and dst.ndim >= 1 and src.shape[0] == 64 and dst.shape[0] == 4 * regmax and src.shape[1:] == dst.shape[1:]:
            loaded[key] = resample_dfl_axis(src, 16, regmax, rp_range, dfl_centers_raw).to(dst.device, dst.dtype)
            dfl_resampled += 1
            loaded_params += int(dst.numel())
        elif src.ndim == dst.ndim and all(min(int(s), int(d)) > 0 for s, d in zip(src.shape, dst.shape)):
            loaded[key], count = partial_slice(src, dst)
            sliced += 1
            loaded_params += count
        else:
            skipped.append({"name": key, "source_shape": list(src.shape), "target_shape": list(dst.shape)})

    merged = {k: v.detach().clone() for k, v in dst_state.items()}
    merged.update(loaded)
    model.model.load_state_dict(merged, strict=True)
    total_params = sum(int(v.numel()) for v in dst_state.values() if isinstance(v, torch.Tensor))
    return {
        "teacher": str(teacher),
        "matched_tensors": matched,
        "dfl_resampled_tensors": dfl_resampled,
        "partial_sliced_tensors": sliced,
        "skipped_tensors": len(skipped),
        "loaded_params": loaded_params,
        "total_params": total_params,
        "loaded_param_ratio": loaded_params / total_params if total_params else 0.0,
        "skipped": skipped,
    }


def chunks(items: Sequence[Path], size: int):
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def gather_topk_vectors(teacher_pred: Any, student_pred: Any, topk: int):
    import torch

    teacher = prediction_to_bcn(teacher_pred)
    student = prediction_to_bcn(student_pred)
    if teacher is None or student is None:
        return None
    n = min(teacher.shape[2], student.shape[2])
    c = min(teacher.shape[1], student.shape[1])
    teacher = teacher[:, :c, :n]
    student = student[:, :c, :n]
    if c <= 4:
        return None
    scores = teacher[:, 4:, :].max(dim=1).values
    k = min(int(topk), n)
    top_idx = torch.topk(scores, k=k, dim=1).indices
    idx_box = top_idx.unsqueeze(1).expand(-1, 4, -1)
    idx_cls = top_idx.unsqueeze(1).expand(-1, c - 4, -1)
    return {
        "teacher_boxes": teacher[:, :4, :].gather(2, idx_box),
        "student_boxes": student[:, :4, :].gather(2, idx_box),
        "teacher_cls": teacher[:, 4:, :].gather(2, idx_cls),
        "student_cls": student[:, 4:, :].gather(2, idx_cls),
    }


def dfl_expected_loss(teacher_levels: Sequence[Any], student_levels: Sequence[Any], student_regmax: int, student_rp_range: float):
    import torch
    import torch.nn.functional as F

    losses = []
    for teacher_level, student_level in zip(teacher_levels, student_levels):
        if teacher_level.shape[0] != student_level.shape[0] or teacher_level.shape[2:] != student_level.shape[2:]:
            continue
        teacher_dist = raw_level_expected_distance(teacher_level, 16, 0.0)
        student_dist = raw_level_expected_distance(student_level, student_regmax, student_rp_range)
        losses.append(F.smooth_l1_loss(student_dist, teacher_dist))
    if not losses:
        return torch.tensor(0.0, device=student_levels[0].device if student_levels else "cpu")
    return sum(losses) / len(losses)


def distill_one_batch(teacher: Any, student: Any, images: Any, args: argparse.Namespace) -> Tuple[Any, Dict[str, float]]:
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        teacher_pred, teacher_levels = forward_raw(teacher, images)
    student_pred, student_levels = forward_raw(student, images)

    loss_dfl = dfl_expected_loss(teacher_levels, student_levels, args.regmax, args.rp_range)
    aligned = gather_topk_vectors(teacher_pred, student_pred, args.topk)
    if aligned:
        loss_box = F.smooth_l1_loss(aligned["student_boxes"], aligned["teacher_boxes"])
        loss_cls = F.mse_loss(aligned["student_cls"], aligned["teacher_cls"])
    else:
        zero = loss_dfl.new_tensor(0.0)
        loss_box = zero
        loss_cls = zero
    loss = args.alpha_dfl * loss_dfl + args.alpha_box * loss_box + args.alpha_cls * loss_cls
    return loss, {
        "loss": float(loss.detach().item()),
        "loss_dfl": float(loss_dfl.detach().item()),
        "loss_box": float(loss_box.detach().item()),
        "loss_cls": float(loss_cls.detach().item()),
    }


def save_model(yolo: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if getattr(yolo, "ckpt", None) is None:
        yolo.ckpt = {}
    yolo.save(str(path))


def set_trainable_scope(yolo: Any, scope: str) -> Dict[str, Any]:
    total = 0
    trainable = 0
    enabled: List[str] = []
    disabled: List[str] = []
    for name, param in yolo.model.named_parameters():
        total += int(param.numel())
        if scope == "all":
            keep = True
        elif scope == "detect_head":
            keep = ".cv2." in name or ".cv3." in name or ".dfl" in name
        else:
            keep = ".cv2." in name
        param.requires_grad = keep
        if keep:
            trainable += int(param.numel())
            if len(enabled) < 20:
                enabled.append(name)
        elif len(disabled) < 20:
            disabled.append(name)
    return {
        "scope": scope,
        "total_params": total,
        "trainable_params": trainable,
        "trainable_ratio": trainable / total if total else 0.0,
        "sample_enabled": enabled,
        "sample_disabled": disabled,
    }


def append_csv(path: Path, row: Dict[str, Any]) -> None:
    fields = [
        "timestamp",
        "name",
        "regmax",
        "rp_range",
        "dfl_centers",
        "imgsz",
        "distill_epochs",
        "finetune_epochs",
        "batch",
        "device",
        "train_scope",
        "status",
        "best_distill_loss",
        "last_distill_loss",
        "loaded_param_ratio",
        "best_pt",
        "last_pt",
        "finetuned_pt",
        "error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    transfer = report.get("transfer", {})
    row = report.get("row", {})
    lines = [
        "# D3 DRP-DFL Training",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Result",
        "",
        f"- Name: `{row.get('name', '')}`",
        f"- Status: `{row.get('status', '')}`",
        f"- RegMax: `{row.get('regmax', '')}`",
        f"- RP range: `{row.get('rp_range', '')}`",
        f"- DFL centers: `{row.get('dfl_centers', '')}`",
        f"- ImgSz: `{row.get('imgsz', '')}`",
        f"- Distill epochs: `{row.get('distill_epochs', '')}`",
        f"- Finetune epochs: `{row.get('finetune_epochs', '')}`",
        f"- Train scope: `{row.get('train_scope', '')}`",
        f"- Best distill loss: `{row.get('best_distill_loss', '')}`",
        "",
        "## Teacher Warm Start",
        "",
        f"- Matched tensors: `{transfer.get('matched_tensors', 0)}`",
        f"- DFL-resampled tensors: `{transfer.get('dfl_resampled_tensors', 0)}`",
        f"- Partial-sliced tensors: `{transfer.get('partial_sliced_tensors', 0)}`",
        f"- Skipped tensors: `{transfer.get('skipped_tensors', 0)}`",
        f"- Loaded parameter ratio: `{transfer.get('loaded_param_ratio', 0.0):.4f}`",
        f"- Trainable ratio: `{report.get('trainable', {}).get('trainable_ratio', 0.0):.4f}`",
        "",
        "## Artifacts",
        "",
        f"- Init checkpoint: `{report.get('init_pt', '')}`",
        f"- Best distill checkpoint: `{row.get('best_pt', '')}`",
        f"- Last distill checkpoint: `{row.get('last_pt', '')}`",
        f"- Finetuned checkpoint: `{row.get('finetuned_pt', '')}`",
    ]
    if row.get("error"):
        lines.extend(["", "## Error", "", f"```text\n{row['error']}\n```"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_supervised_finetune(init_pt: Path, args: argparse.Namespace, name: str, project: Path) -> str:
    if args.finetune_epochs <= 0:
        return ""
    from ultralytics import YOLO

    trainer = YOLO(str(init_pt))
    trainer.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.finetune_epochs,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(project),
        name=f"{name}_finetune",
        exist_ok=True,
        pretrained=False,
        val=False,
        plots=False,
        save=True,
        seed=args.seed,
        deterministic=True,
        amp=True,
        patience=0,
        box=args.finetune_box,
        cls=args.finetune_cls,
        dfl=args.finetune_dfl,
        verbose=False,
    )
    return str(project / f"{name}_finetune" / "weights" / "best.pt")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    set_dfl_env(args.regmax, args.rp_range, args.dfl_centers)
    ensure_regmax_patch()
    if args.rp_range > 0:
        ensure_rpdfl_patch()
    ensure_data_yaml(Path(args.data)) if Path(args.data).suffix.lower() == ".yaml" else None
    teacher_weights = ensure_weights(Path(args.teacher))
    name = args.name or f"d3_drp_regmax{args.regmax}_rp{args.rp_range:g}_img{args.imgsz}"
    project = Path(args.project)
    weights_dir = project / name / "weights"
    out_json = Path(args.json or f"results/json/{name}.json")
    out_md = Path(args.md or f"docs/report/{name}.md")
    row: Dict[str, Any] = {
        "timestamp": time.strftime("%F %T"),
        "name": name,
        "regmax": args.regmax,
        "rp_range": args.rp_range,
        "dfl_centers": args.dfl_centers,
        "imgsz": args.imgsz,
        "distill_epochs": args.distill_epochs,
        "finetune_epochs": args.finetune_epochs,
        "batch": args.batch,
        "device": args.device,
        "train_scope": args.train_scope,
        "status": "pending",
        "error": "",
    }
    report: Dict[str, Any] = {"timestamp": row["timestamp"], "args": vars(args), "row": row, "epochs": []}
    try:
        from ultralytics import YOLO
        import torch

        yaml_path = make_variant_yaml(args.regmax, Path(args.arch_dir))
        student = YOLO(str(yaml_path))
        transfer = load_resampled_teacher_weights(student, teacher_weights, args.regmax, args.rp_range, args.dfl_centers)
        report["transfer"] = transfer
        init_pt = weights_dir / "init_resampled.pt"
        save_model(student, init_pt)
        report["init_pt"] = str(init_pt)
        row["loaded_param_ratio"] = transfer["loaded_param_ratio"]
        if args.init_only:
            row.update({"status": "passed", "best_pt": str(init_pt), "last_pt": str(init_pt), "best_distill_loss": "", "last_distill_loss": ""})
        else:
            images = select_images(resolve_split(Path(args.data), args.split), args.max_images)
            if not images:
                raise FileNotFoundError(f"no images found for {args.data}:{args.split}")
            teacher = load_yolo_model(teacher_weights, args.device)
            set_dfl_env(args.regmax, args.rp_range, args.dfl_centers)
            student.model.to(torch_device_name(args.device))
            student.model.eval()
            trainable = set_trainable_scope(student, args.train_scope)
            report["trainable"] = trainable
            params = [p for p in student.model.parameters() if p.requires_grad]
            if not params:
                raise RuntimeError(f"no trainable parameters for scope={args.train_scope}")
            optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
            best_loss = float("inf")
            last_loss = 0.0
            best_pt = weights_dir / "best_distill.pt"
            last_pt = weights_dir / "last_distill.pt"
            for epoch in range(1, args.distill_epochs + 1):
                epoch_paths = list(images)
                random.Random(args.seed + epoch).shuffle(epoch_paths)
                sums = {"loss": 0.0, "loss_dfl": 0.0, "loss_box": 0.0, "loss_cls": 0.0}
                steps = 0
                started = time.perf_counter()
                for batch_paths in chunks(epoch_paths, args.batch):
                    batch, _ = image_batch(batch_paths, args.imgsz, args.device)
                    optimizer.zero_grad(set_to_none=True)
                    loss, parts = distill_one_batch(teacher, student, batch, args)
                    loss.backward()
                    optimizer.step()
                    steps += 1
                    for key, value in parts.items():
                        sums[key] += value
                averages = {key: value / max(steps, 1) for key, value in sums.items()}
                averages.update({"epoch": epoch, "steps": steps, "elapsed_sec": time.perf_counter() - started})
                report["epochs"].append(averages)
                last_loss = averages["loss"]
                save_model(student, last_pt)
                if last_loss < best_loss:
                    best_loss = last_loss
                    save_model(student, best_pt)
            row.update(
                {
                    "status": "passed",
                    "best_distill_loss": best_loss,
                    "last_distill_loss": last_loss,
                    "best_pt": str(best_pt),
                    "last_pt": str(last_pt),
                    "finetuned_pt": run_supervised_finetune(best_pt, args, name, project),
                }
            )
    except Exception as exc:
        row.update({"status": "failed", "error": repr(exc)})

    save_json(out_json, report)
    append_csv(Path(args.csv), row)
    write_md(out_md, report)
    print(json.dumps({"status": row["status"], "json": str(out_json), "md": str(out_md)}, ensure_ascii=False, indent=2))
    if row["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

