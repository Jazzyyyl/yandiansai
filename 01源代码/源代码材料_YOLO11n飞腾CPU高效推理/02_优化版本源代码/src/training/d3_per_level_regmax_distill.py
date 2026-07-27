from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.d3_per_level_regmax_probe import (  # noqa: E402
    install_per_level_detect_patch,
    load_per_level_weights,
    parse_perlevel_rp_ranges,
    parse_regmaxes,
    profile_name,
    set_per_level_env,
    torch_device_name,
)
from src.common.d3_dfl_distill_utils import (  # noqa: E402
    aligned_iou_xywh,
    forward_raw,
    image_batch,
    load_yolo_model,
    prediction_to_bcn,
    raw_level_expected_distance,
    resolve_split,
    save_json,
    select_images,
)
from src.training.d3_distill_rpdfl import gather_topk_vectors, save_model  # noqa: E402
from src.training.d3_regmax_train import ensure_weights, make_variant_yaml  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distill per-level RegMax prototype with decoded/top-k recovery losses")
    parser.add_argument("--profile", default="pl_c")
    parser.add_argument("--teacher", default="models/raw/yolo11n.pt")
    parser.add_argument(
        "--student-init",
        default="",
        help="Optional existing student checkpoint to continue distillation/calibration from.",
    )
    parser.add_argument("--rp-range", type=float, default=15.0)
    parser.add_argument(
        "--perlevel-rp-ranges",
        default="",
        help="Optional decoded DFL range per detection level, e.g. 0,15,15.",
    )
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--data", default="datasets/coco2017/coco_train2017_10k.yaml")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-images", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=20260610)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--topk", type=int, default=256)
    parser.add_argument("--alpha-dfl", type=float, default=1.0)
    parser.add_argument("--alpha-decoded", type=float, default=0.25)
    parser.add_argument("--alpha-topk", type=float, default=1.0)
    parser.add_argument("--alpha-iou", type=float, default=0.5)
    parser.add_argument("--alpha-cls", type=float, default=0.05)
    parser.add_argument("--train-scope", choices=["box_head", "class_head", "detect_head", "all"], default="box_head")
    parser.add_argument("--project", default="outputs/d3_per_level_regmax")
    parser.add_argument("--name", default="")
    parser.add_argument("--arch-dir", default="models/arch/d3")
    parser.add_argument("--json", default="")
    parser.add_argument("--csv", default="results/raw_csv/d3_per_level_regmax_distill.csv")
    parser.add_argument("--md", default="")
    parser.add_argument("--init-only", action="store_true")
    return parser.parse_args()


def chunks(items: Sequence[Path], size: int):
    for start in range(0, len(items), int(size)):
        yield list(items[start : start + int(size)])


def decoded_box_l1(teacher_pred: Any, student_pred: Any):
    import torch
    import torch.nn.functional as F

    teacher = prediction_to_bcn(teacher_pred)
    student = prediction_to_bcn(student_pred)
    if teacher is None or student is None:
        return torch.tensor(0.0)
    n = min(teacher.shape[2], student.shape[2])
    return F.smooth_l1_loss(student[:, :4, :n], teacher[:, :4, :n])


def per_level_dfl_loss(
    teacher_levels: Sequence[Any],
    student_levels: Sequence[Any],
    regmaxes: Sequence[int],
    rp_ranges: Sequence[float],
):
    import torch
    import torch.nn.functional as F

    losses = []
    for idx, (teacher_level, student_level) in enumerate(zip(teacher_levels, student_levels)):
        if teacher_level.shape[0] != student_level.shape[0] or teacher_level.shape[2:] != student_level.shape[2:]:
            continue
        teacher_dist = raw_level_expected_distance(teacher_level, 16, 0.0)
        student_dist = raw_level_expected_distance(student_level, int(regmaxes[idx]), float(rp_ranges[idx]))
        losses.append(F.smooth_l1_loss(student_dist, teacher_dist))
    if not losses:
        device = student_levels[0].device if student_levels else "cpu"
        return torch.tensor(0.0, device=device)
    return sum(losses) / len(losses)


def topk_losses(teacher_pred: Any, student_pred: Any, topk: int):
    import torch
    import torch.nn.functional as F

    aligned = gather_topk_vectors(teacher_pred, student_pred, topk)
    if not aligned:
        return None
    loss_box = F.smooth_l1_loss(aligned["student_boxes"], aligned["teacher_boxes"])
    b, _, k = aligned["teacher_boxes"].shape
    teacher_boxes = aligned["teacher_boxes"].permute(0, 2, 1).reshape(b * k, 4)
    student_boxes = aligned["student_boxes"].permute(0, 2, 1).reshape(b * k, 4)
    loss_iou = 1.0 - aligned_iou_xywh(student_boxes, teacher_boxes).mean()
    loss_cls = F.mse_loss(aligned["student_cls"], aligned["teacher_cls"])
    return loss_box, loss_iou, loss_cls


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
        elif scope == "class_head":
            keep = ".cv3." in name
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


def distill_one_batch(
    teacher: Any,
    student: Any,
    images: Any,
    regmaxes: Sequence[int],
    rp_ranges: Sequence[float],
    args: argparse.Namespace,
) -> Tuple[Any, Dict[str, float]]:
    import torch

    with torch.no_grad():
        teacher_pred, teacher_levels = forward_raw(teacher, images)
    student_pred, student_levels = forward_raw(student, images)

    loss_dfl = per_level_dfl_loss(teacher_levels, student_levels, regmaxes, rp_ranges)
    loss_decoded = decoded_box_l1(teacher_pred, student_pred).to(loss_dfl.device)
    aligned = topk_losses(teacher_pred, student_pred, args.topk)
    if aligned is None:
        zero = loss_dfl.new_tensor(0.0)
        loss_topk = zero
        loss_iou = zero
        loss_cls = zero
    else:
        loss_topk, loss_iou, loss_cls = aligned
    loss = (
        args.alpha_dfl * loss_dfl
        + args.alpha_decoded * loss_decoded
        + args.alpha_topk * loss_topk
        + args.alpha_iou * loss_iou
        + args.alpha_cls * loss_cls
    )
    return loss, {
        "loss": float(loss.detach().item()),
        "loss_dfl": float(loss_dfl.detach().item()),
        "loss_decoded": float(loss_decoded.detach().item()),
        "loss_topk": float(loss_topk.detach().item()),
        "loss_iou": float(loss_iou.detach().item()),
        "loss_cls": float(loss_cls.detach().item()),
    }


def append_csv(path: Path, row: Dict[str, Any]) -> None:
    fields = [
        "timestamp",
        "name",
        "profile",
        "regmaxes",
        "imgsz",
        "rp_range",
        "perlevel_rp_ranges",
        "epochs",
        "max_images",
        "batch",
        "device",
        "status",
        "best_loss",
        "last_loss",
        "loaded_param_ratio",
        "init_source",
        "student_init",
        "train_scope",
        "best_pt",
        "last_pt",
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
    row = report["row"]
    transfer = report.get("transfer", {})
    lines = [
        "# D3 Per-Level RegMax Distillation Recovery",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Name: `{row['name']}`",
        f"- Profile: `{row['profile']}`",
        f"- RegMaxes P3/P4/P5: `{row['regmaxes']}`",
        f"- RP ranges P3/P4/P5: `{row.get('perlevel_rp_ranges', row.get('rp_range', ''))}`",
        f"- Images: `{row['max_images']}`",
        f"- Epochs: `{row['epochs']}`",
        f"- ImgSz: `{row['imgsz']}`",
        f"- Status: `{row['status']}`",
        f"- Train scope: `{row.get('train_scope', '')}`",
        f"- Init source: `{row.get('init_source', '')}`",
        f"- Student init: `{row.get('student_init', '')}`",
        "",
        "## Result",
        "",
        f"- Best loss: `{row.get('best_loss', '')}`",
        f"- Last loss: `{row.get('last_loss', '')}`",
        f"- Loaded parameter ratio: `{transfer.get('loaded_param_ratio', 0.0):.4f}`",
        f"- Trainable ratio: `{report.get('trainable', {}).get('trainable_ratio', 0.0):.4f}`",
        "",
        "## Artifacts",
        "",
        f"- Best checkpoint: `{row.get('best_pt', '')}`",
        f"- Last checkpoint: `{row.get('last_pt', '')}`",
    ]
    if report.get("epochs"):
        lines.extend(["", "## Epochs", "", "| Epoch | Loss | DFL | Decoded | TopK | IoU | Cls | Steps |", "|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for item in report["epochs"]:
            lines.append(
                f"| {item['epoch']} | {item['loss']:.6f} | {item['loss_dfl']:.6f} | {item['loss_decoded']:.6f} | "
                f"{item['loss_topk']:.6f} | {item['loss_iou']:.6f} | {item['loss_cls']:.6f} | {item['steps']} |"
            )
    if row.get("error"):
        lines.extend(["", "## Error", "", f"```text\n{row['error']}\n```"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    regs = parse_regmaxes(args.profile)
    rp_ranges = parse_perlevel_rp_ranges(args.perlevel_rp_ranges, regs, args.rp_range)
    short = profile_name(args.profile, regs)
    name = args.name or f"d3_plreg_{short}_rp{args.rp_range:g}_img{args.imgsz}_e{args.epochs}_n{args.max_images}"
    project = Path(args.project)
    weights_dir = project / name / "weights"
    out_json = Path(args.json or f"results/json/{name}.json")
    out_md = Path(args.md or f"docs/report/{name}.md")
    row: Dict[str, Any] = {
        "timestamp": time.strftime("%F %T"),
        "name": name,
        "profile": short,
        "regmaxes": "/".join(str(x) for x in regs),
        "imgsz": args.imgsz,
        "rp_range": args.rp_range,
        "perlevel_rp_ranges": ",".join(f"{x:g}" for x in rp_ranges),
        "epochs": args.epochs,
        "max_images": args.max_images,
        "batch": args.batch,
        "device": args.device,
        "status": "pending",
        "train_scope": args.train_scope,
        "student_init": args.student_init,
        "error": "",
    }
    report: Dict[str, Any] = {"timestamp": row["timestamp"], "args": vars(args), "row": row, "epochs": []}
    try:
        import torch
        from ultralytics import YOLO

        set_per_level_env(regs, args.rp_range, rp_ranges)
        install_per_level_detect_patch(regs)
        teacher_weights = ensure_weights(Path(args.teacher))
        if args.student_init.strip():
            student_init = ensure_weights(Path(args.student_init))
            student = YOLO(str(student_init))
            transfer = {
                "init_source": "student_init",
                "student_init": str(student_init),
                "loaded_param_ratio": 1.0,
            }
        else:
            yaml_path = make_variant_yaml(max(regs), Path(args.arch_dir))
            student = YOLO(str(yaml_path))
            transfer = load_per_level_weights(student, teacher_weights, regs, args.rp_range, rp_ranges)
            transfer["init_source"] = "teacher_resample"
        report["transfer"] = transfer
        row["loaded_param_ratio"] = transfer.get("loaded_param_ratio", 0.0)
        row["init_source"] = transfer.get("init_source", "")
        init_pt = weights_dir / "init.pt"
        save_model(student, init_pt)

        if args.init_only:
            row.update({"status": "passed", "best_loss": "", "last_loss": "", "best_pt": str(init_pt), "last_pt": str(init_pt)})
        else:
            images = select_images(resolve_split(Path(args.data), args.split), args.max_images)
            if not images:
                raise FileNotFoundError(f"no images found for {args.data}:{args.split}")
            teacher = load_yolo_model(teacher_weights, args.device)
            device = torch_device_name(args.device)
            student.model.to(device)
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

            for epoch in range(1, args.epochs + 1):
                epoch_paths = list(images)
                random.Random(args.seed + epoch).shuffle(epoch_paths)
                sums = {"loss": 0.0, "loss_dfl": 0.0, "loss_decoded": 0.0, "loss_topk": 0.0, "loss_iou": 0.0, "loss_cls": 0.0}
                steps = 0
                started = time.perf_counter()
                for batch_paths in chunks(epoch_paths, args.batch):
                    batch, _ = image_batch(batch_paths, args.imgsz, args.device)
                    optimizer.zero_grad(set_to_none=True)
                    loss, parts = distill_one_batch(teacher, student, batch, regs, rp_ranges, args)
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
            row.update({"status": "passed", "best_loss": best_loss, "last_loss": last_loss, "best_pt": str(best_pt), "last_pt": str(last_pt)})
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

