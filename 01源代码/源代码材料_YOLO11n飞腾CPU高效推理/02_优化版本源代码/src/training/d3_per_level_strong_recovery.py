from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from types import SimpleNamespace
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.d3_per_level_regmax_probe import (  # noqa: E402
    centers_for_regmax,
    install_per_level_detect_patch,
    install_per_level_loss_patch,
    parse_perlevel_rp_ranges,
    parse_regmaxes,
    profile_name,
    set_per_level_env,
    torch_device_name,
)
from src.common.d3_dfl_distill_utils import (  # noqa: E402
    forward_raw,
    letterbox_image,
    load_yolo_model,
    resolve_split,
    save_json,
    select_images,
)
from src.training.d3_distill_rpdfl import chunks, save_model  # noqa: E402
from src.training.d3_distill_rpdfl_v2 import (  # noqa: E402
    feature_capture,
    feature_loss,
    foreground_mask,
    masked_mean,
    teacher_prob_to_student_bins,
)
from src.training.d3_distill_rpdfl_v3 import matched_losses  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R7 strong recovery for per-level RegMax students")
    parser.add_argument("--profile", default="pl_i")
    parser.add_argument("--student-init", required=True)
    parser.add_argument("--teacher", default="models/raw/yolo11s.pt")
    parser.add_argument(
        "--class-teacher",
        default="",
        help="Optional teacher used only for raw classification KD and foreground masks; empty reuses --teacher.",
    )
    parser.add_argument("--rp-range", type=float, default=15.0)
    parser.add_argument("--perlevel-rp-ranges", default="0,15,15")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--data", default="datasets/coco2017/coco_train2017_10k.yaml")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-images", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=20260610)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument(
        "--train-scope",
        choices=["box_head", "class_head", "detect_head", "neck_detect", "all"],
        default="detect_head",
    )
    parser.add_argument("--topk", type=int, default=384)
    parser.add_argument("--fg-thr", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--cls-kd-mode", choices=["bce", "kl"], default="bce")
    parser.add_argument("--feature-layers", default="", help="Comma-separated model.model layer indexes; empty disables feature KD")
    parser.add_argument("--alpha-gt", type=float, default=0.20)
    parser.add_argument("--alpha-dfl-kl", type=float, default=0.50)
    parser.add_argument("--alpha-dfl-exp", type=float, default=0.10)
    parser.add_argument("--alpha-raw-cls", type=float, default=0.40)
    parser.add_argument("--alpha-match-box-l1", type=float, default=0.08)
    parser.add_argument("--alpha-match-box-ciou", type=float, default=0.20)
    parser.add_argument("--alpha-match-cls", type=float, default=0.12)
    parser.add_argument("--alpha-quality-cls", type=float, default=0.05)
    parser.add_argument("--alpha-hard-box-l1", type=float, default=0.02)
    parser.add_argument("--alpha-unmatched-suppress", type=float, default=0.00)
    parser.add_argument("--alpha-feature", type=float, default=0.00)
    parser.add_argument("--teacher-score-thr", type=float, default=0.20)
    parser.add_argument("--teacher-topk", type=int, default=120)
    parser.add_argument("--student-topk", type=int, default=500)
    parser.add_argument("--teacher-nms-iou", type=float, default=0.60)
    parser.add_argument("--match-iou-thr", type=float, default=0.30)
    parser.add_argument("--hard-match-iou-thr", type=float, default=0.60)
    parser.add_argument("--quality-gamma", type=float, default=0.50)
    parser.add_argument("--project", default="outputs/d3_per_level_regmax")
    parser.add_argument("--name", default="")
    parser.add_argument("--json", default="")
    parser.add_argument("--csv", default="results/raw_csv/d3_perlevel_r7_strong_recovery.csv")
    parser.add_argument("--md", default="")
    parser.add_argument("--init-only", action="store_true")
    parser.add_argument(
        "--save-epoch-checkpoints",
        action="store_true",
        help="Save weights/epoch_XXX.pt after every epoch so validation can select checkpoints by mAP instead of train loss.",
    )
    return parser.parse_args()


def parse_ints(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.replace("/", ",").split(",") if x.strip()]


def ensure_yolo_weights(path: Path) -> Path:
    if path.exists():
        return path
    from ultralytics import YOLO

    name = path.name
    model = YOLO(name)
    source = Path(name)
    if not source.exists():
        ckpt_path = getattr(model, "ckpt_path", "")
        if ckpt_path:
            source = Path(ckpt_path)
    if not source.exists():
        raise FileNotFoundError(f"failed to auto-download {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != path.resolve():
        shutil.copy2(source, path)
    return path


def label_path_for_image(image_path: Path) -> Path:
    parts = list(image_path.parts)
    lowered = [p.lower() for p in parts]
    if "images" in lowered:
        idx = lowered.index("images")
        parts[idx] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image_path.with_suffix(".txt")


def transformed_labels(image_path: Path, meta: Dict[str, Any], imgsz: int) -> List[Tuple[int, float, float, float, float]]:
    label_path = label_path_for_image(image_path)
    if not label_path.exists():
        return []
    out: List[Tuple[int, float, float, float, float]] = []
    orig_w = float(meta["orig_w"])
    orig_h = float(meta["orig_h"])
    gain = float(meta["gain"])
    pad_x = float(meta["pad_x"])
    pad_y = float(meta["pad_y"])
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, bw, bh = [float(x) for x in parts[1:5]]
        x1 = (cx - bw / 2.0) * orig_w
        y1 = (cy - bh / 2.0) * orig_h
        x2 = (cx + bw / 2.0) * orig_w
        y2 = (cy + bh / 2.0) * orig_h
        x1 = max(0.0, min(float(imgsz), x1 * gain + pad_x))
        y1 = max(0.0, min(float(imgsz), y1 * gain + pad_y))
        x2 = max(0.0, min(float(imgsz), x2 * gain + pad_x))
        y2 = max(0.0, min(float(imgsz), y2 * gain + pad_y))
        tw = x2 - x1
        th = y2 - y1
        if tw <= 1.0 or th <= 1.0:
            continue
        out.append((cls_id, (x1 + x2) / (2.0 * imgsz), (y1 + y2) / (2.0 * imgsz), tw / imgsz, th / imgsz))
    return out


def image_batch_with_labels(paths: Sequence[Path], imgsz: int, device: str):
    import numpy as np
    import torch

    arrays = []
    metas = []
    batch_idx: List[float] = []
    cls_values: List[float] = []
    boxes: List[List[float]] = []
    for local_idx, path in enumerate(paths):
        array, meta = letterbox_image(Path(path), imgsz)
        arrays.append(array.transpose(2, 0, 1))
        metas.append(meta)
        for cls_id, cx, cy, bw, bh in transformed_labels(Path(path), meta, imgsz):
            batch_idx.append(float(local_idx))
            cls_values.append(float(cls_id))
            boxes.append([cx, cy, bw, bh])
    target_device = torch_device_name(device)
    images = torch.from_numpy(np.stack(arrays, axis=0)).float().div_(255.0).to(target_device)
    gt_batch = {
        "batch_idx": torch.tensor(batch_idx, dtype=torch.float32, device=target_device),
        "cls": torch.tensor(cls_values, dtype=torch.float32, device=target_device).view(-1, 1),
        "bboxes": torch.tensor(boxes, dtype=torch.float32, device=target_device).view(-1, 4),
    }
    return images, gt_batch, metas


def set_trainable_scope(yolo: Any, scope: str) -> Dict[str, Any]:
    modules = getattr(getattr(yolo, "model", None), "model", [])
    detect_idx = max(len(modules) - 1, 0)
    detect_prefix = f"model.{detect_idx}."
    neck_prefixes = {f"model.{idx}." for idx in range(max(0, detect_idx - 7), detect_idx)}

    def in_detect(name: str) -> bool:
        return name.startswith(detect_prefix)

    def in_neck(name: str) -> bool:
        return any(name.startswith(prefix) for prefix in neck_prefixes)

    total = 0
    trainable = 0
    enabled: List[str] = []
    disabled: List[str] = []
    for name, param in yolo.model.named_parameters():
        total += int(param.numel())
        if scope == "all":
            keep = True
        elif scope == "neck_detect":
            keep = in_detect(name) or in_neck(name)
        elif scope == "detect_head":
            keep = in_detect(name)
        elif scope == "class_head":
            keep = in_detect(name) and ".cv3." in name
        else:
            keep = in_detect(name) and ".cv2." in name
        param.requires_grad = keep
        if keep:
            trainable += int(param.numel())
            if len(enabled) < 30:
                enabled.append(name)
        elif len(disabled) < 30:
            disabled.append(name)
    return {
        "scope": scope,
        "total_params": total,
        "trainable_params": trainable,
        "trainable_ratio": trainable / total if total else 0.0,
        "sample_enabled": enabled,
        "sample_disabled": disabled,
    }


def per_level_raw_losses(
    teacher_levels: Sequence[Any],
    student_levels: Sequence[Any],
    regmaxes: Sequence[int],
    rp_ranges: Sequence[float],
    args: argparse.Namespace,
    class_teacher_levels: Sequence[Any] | None = None,
):
    import torch
    import torch.nn.functional as F

    if not student_levels:
        raise RuntimeError("no student raw levels found")
    zero = student_levels[0].new_tensor(0.0)
    teacher_centers = torch.arange(16, dtype=torch.float32, device=student_levels[0].device)
    dfl_kl_losses = []
    dfl_exp_losses = []
    cls_losses = []
    fg_counts = []
    cls_levels = class_teacher_levels or teacher_levels
    for idx, (teacher_level, student_level) in enumerate(zip(teacher_levels, student_levels)):
        if teacher_level.shape[0] != student_level.shape[0] or teacher_level.shape[2:] != student_level.shape[2:]:
            continue
        regmax = int(regmaxes[idx])
        b, _, h, w = student_level.shape
        n = h * w
        teacher_box = teacher_level[:, :64].reshape(b, 4, 16, n)
        student_box = student_level[:, : 4 * regmax].reshape(b, 4, regmax, n)
        teacher_prob = teacher_box.softmax(dim=2)
        student_log = student_box.log_softmax(dim=2)
        student_prob = student_box.softmax(dim=2)
        student_centers = centers_for_regmax(regmax, float(rp_ranges[idx])).to(student_level.device, student_level.dtype)
        target_prob = teacher_prob_to_student_bins(teacher_prob, teacher_centers.to(student_level.dtype), student_centers).to(student_level.dtype)
        per_anchor_kl = F.kl_div(student_log, target_prob, reduction="none").sum(dim=2).mean(dim=1)
        teacher_dist = (teacher_prob * teacher_centers.view(1, 1, 16, 1).to(teacher_prob.dtype)).sum(dim=2)
        student_dist = (student_prob * student_centers.view(1, 1, regmax, 1)).sum(dim=2)
        per_anchor_exp = F.smooth_l1_loss(student_dist, teacher_dist, reduction="none").mean(dim=1)

        cls_teacher_level = cls_levels[idx] if idx < len(cls_levels) else teacher_level
        if cls_teacher_level.shape[0] != student_level.shape[0] or cls_teacher_level.shape[2:] != student_level.shape[2:]:
            cls_teacher_level = teacher_level
        teacher_cls = cls_teacher_level[:, 64:144].reshape(b, 80, n)
        student_cls = student_level[:, 4 * regmax : 4 * regmax + 80].reshape(b, 80, n)
        mask = foreground_mask(teacher_cls, args.topk, args.fg_thr)
        fg_counts.append(float(mask.sum().detach().item()))
        dfl_kl_losses.append(masked_mean(per_anchor_kl, mask))
        dfl_exp_losses.append(masked_mean(per_anchor_exp, mask))
        temp = float(args.temperature)
        if args.cls_kd_mode == "kl":
            teacher_target = (teacher_cls / temp).softmax(dim=1)
            student_logprob = (student_cls / temp).log_softmax(dim=1)
            per_anchor_cls = F.kl_div(student_logprob, teacher_target, reduction="none").sum(dim=1) * (temp * temp)
        else:
            teacher_target = (teacher_cls / temp).sigmoid()
            per_anchor_cls = F.binary_cross_entropy_with_logits(student_cls / temp, teacher_target, reduction="none").mean(dim=1) * (
                temp * temp
            )
        cls_losses.append(masked_mean(per_anchor_cls, mask))
    return (
        sum(dfl_kl_losses) / max(len(dfl_kl_losses), 1) if dfl_kl_losses else zero,
        sum(dfl_exp_losses) / max(len(dfl_exp_losses), 1) if dfl_exp_losses else zero,
        sum(cls_losses) / max(len(cls_losses), 1) if cls_losses else zero,
        sum(fg_counts) / max(len(fg_counts), 1) if fg_counts else 0.0,
    )


def strong_recovery_one_batch(
    teacher: Any,
    class_teacher: Any | None,
    student: Any,
    criterion: Any,
    images: Any,
    gt_batch: Dict[str, Any],
    regmaxes: Sequence[int],
    rp_ranges: Sequence[float],
    args: argparse.Namespace,
    layers: Sequence[int],
) -> Tuple[Any, Dict[str, float]]:
    import torch

    with torch.no_grad():
        with feature_capture(teacher, layers) as teacher_feats:
            teacher_pred, teacher_levels = forward_raw(teacher, images)
            teacher_feats = {k: v.detach() if torch.is_tensor(v) else v for k, v in teacher_feats.items()}
        class_teacher_levels = None
        if class_teacher is not None:
            _, class_teacher_levels = forward_raw(class_teacher, images)
    with feature_capture(student, layers) as student_feats:
        student_pred, student_levels = forward_raw(student, images)
        student_feats = dict(student_feats)

    gt_loss_raw, gt_parts = criterion(student_levels, gt_batch)
    loss_gt = gt_loss_raw / max(int(images.shape[0]), 1)
    loss_dfl_kl, loss_dfl_exp, loss_raw_cls, fg_count = per_level_raw_losses(
        teacher_levels,
        student_levels,
        regmaxes,
        rp_ranges,
        args,
        class_teacher_levels=class_teacher_levels,
    )
    zero = loss_dfl_kl.new_tensor(0.0)
    loss_box_l1, loss_box_ciou, loss_match_cls, loss_quality_cls, loss_hard_l1, loss_unmatched, match_stats = matched_losses(
        teacher_pred, student_pred, args, zero
    )
    loss_feat = feature_loss(teacher_feats, student_feats).to(loss_dfl_kl.device) if layers else zero
    total = (
        args.alpha_gt * loss_gt
        + args.alpha_dfl_kl * loss_dfl_kl
        + args.alpha_dfl_exp * loss_dfl_exp
        + args.alpha_raw_cls * loss_raw_cls
        + args.alpha_match_box_l1 * loss_box_l1
        + args.alpha_match_box_ciou * loss_box_ciou
        + args.alpha_match_cls * loss_match_cls
        + args.alpha_quality_cls * loss_quality_cls
        + args.alpha_hard_box_l1 * loss_hard_l1
        + args.alpha_unmatched_suppress * loss_unmatched
        + args.alpha_feature * loss_feat
    )
    parts = {
        "loss": float(total.detach().item()),
        "loss_gt": float(loss_gt.detach().item()),
        "loss_gt_box": float(gt_parts[0].detach().item()) if len(gt_parts) > 0 else 0.0,
        "loss_gt_cls": float(gt_parts[1].detach().item()) if len(gt_parts) > 1 else 0.0,
        "loss_gt_dfl": float(gt_parts[2].detach().item()) if len(gt_parts) > 2 else 0.0,
        "loss_dfl_kl": float(loss_dfl_kl.detach().item()),
        "loss_dfl_exp": float(loss_dfl_exp.detach().item()),
        "loss_raw_cls": float(loss_raw_cls.detach().item()),
        "loss_match_box_l1": float(loss_box_l1.detach().item()),
        "loss_match_box_ciou": float(loss_box_ciou.detach().item()),
        "loss_match_cls": float(loss_match_cls.detach().item()),
        "loss_quality_cls": float(loss_quality_cls.detach().item()),
        "loss_hard_box_l1": float(loss_hard_l1.detach().item()),
        "loss_unmatched_suppress": float(loss_unmatched.detach().item()),
        "loss_feature": float(loss_feat.detach().item()),
        "fg_anchor_count": float(fg_count),
    }
    parts.update(match_stats)
    return total, parts


def normalize_loss_hyp(criterion: Any) -> None:
    hyp = getattr(criterion, "hyp", None)
    if isinstance(hyp, dict):
        values = {"box": 7.5, "cls": 0.5, "dfl": 1.5}
        values.update(hyp)
        criterion.hyp = SimpleNamespace(**values)


def append_csv(path: Path, row: Dict[str, Any]) -> None:
    fields = [
        "timestamp",
        "name",
        "profile",
        "regmaxes",
        "perlevel_rp_ranges",
        "teacher",
        "class_teacher",
        "student_init",
        "data",
        "max_images",
        "epochs",
        "batch",
        "lr",
        "train_scope",
        "status",
        "best_loss",
        "last_loss",
        "best_pt",
        "last_pt",
        "epoch_checkpoints",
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
    lines = [
        "# D3 Per-Level R7 Strong Recovery",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Name: `{row['name']}`",
        f"- Student init: `{row['student_init']}`",
        f"- Teacher: `{row['teacher']}`",
        f"- Class teacher: `{row.get('class_teacher', '')}`",
        f"- Data: `{row['data']}`",
        f"- Images: `{row['max_images']}`",
        f"- Profile: `{row['profile']}`",
        f"- RegMaxes P3/P4/P5: `{row['regmaxes']}`",
        f"- RP ranges P3/P4/P5: `{row['perlevel_rp_ranges']}`",
        f"- Train scope: `{row['train_scope']}`",
        f"- Status: `{row['status']}`",
        "",
        "## Loss Weights",
        "",
        f"- GT supervised: `{report['args']['alpha_gt']}`",
        f"- DFL KL / expected: `{report['args']['alpha_dfl_kl']}` / `{report['args']['alpha_dfl_exp']}`",
        f"- Raw cls KD: `{report['args']['alpha_raw_cls']}` ({report['args']['cls_kd_mode']})",
        f"- Matched box L1 / CIoU: `{report['args']['alpha_match_box_l1']}` / `{report['args']['alpha_match_box_ciou']}`",
        f"- Matched cls / quality cls: `{report['args']['alpha_match_cls']}` / `{report['args']['alpha_quality_cls']}`",
        "",
        "## Result",
        "",
        f"- Best loss: `{row.get('best_loss', '')}`",
        f"- Last loss: `{row.get('last_loss', '')}`",
        f"- Best checkpoint: `{row.get('best_pt', '')}`",
        f"- Last checkpoint: `{row.get('last_pt', '')}`",
        f"- Epoch checkpoints: `{row.get('epoch_checkpoints', '')}`",
        f"- Trainable ratio: `{report.get('trainable', {}).get('trainable_ratio', 0.0):.4f}`",
    ]
    if report.get("epochs"):
        lines.extend(
            [
                "",
                "## Epochs",
                "",
                "| Epoch | Loss | GT | DFL KL | Raw Cls | Match Box | Match CIoU | Matched | Steps | Checkpoint |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for item in report["epochs"]:
            lines.append(
                f"| {item['epoch']} | {item['loss']:.6f} | {item['loss_gt']:.6f} | {item['loss_dfl_kl']:.6f} | "
                f"{item['loss_raw_cls']:.6f} | {item['loss_match_box_l1']:.6f} | {item['loss_match_box_ciou']:.6f} | "
                f"{item.get('matched_count', 0.0):.1f} | {item['steps']} | `{item.get('checkpoint', '')}` |"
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
    name = args.name or f"d3_perlevel_r7_{short}_strong_m{args.max_images}_e{args.epochs}"
    project = Path(args.project)
    weights_dir = project / name / "weights"
    out_json = Path(args.json or f"results/json/{name}.json")
    out_md = Path(args.md or f"docs/report/{name}.md")
    row: Dict[str, Any] = {
        "timestamp": time.strftime("%F %T"),
        "name": name,
        "profile": short,
        "regmaxes": "/".join(str(x) for x in regs),
        "perlevel_rp_ranges": ",".join(f"{x:g}" for x in rp_ranges),
        "teacher": args.teacher,
        "class_teacher": args.class_teacher or args.teacher,
        "student_init": args.student_init,
        "data": args.data,
        "max_images": args.max_images,
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "train_scope": args.train_scope,
        "status": "pending",
        "error": "",
    }
    report: Dict[str, Any] = {"timestamp": row["timestamp"], "args": vars(args), "row": row, "epochs": []}
    try:
        import torch
        from ultralytics import YOLO
        from ultralytics.utils.loss import v8DetectionLoss

        set_per_level_env(regs, args.rp_range, rp_ranges)
        install_per_level_detect_patch(regs)
        install_per_level_loss_patch(regs, args.rp_range, rp_ranges)
        teacher_weights = ensure_yolo_weights(Path(args.teacher))
        class_teacher_weights = ensure_yolo_weights(Path(args.class_teacher)) if args.class_teacher else teacher_weights
        student_init = Path(args.student_init)
        if not student_init.exists():
            raise FileNotFoundError(student_init)
        student = YOLO(str(student_init))
        student.model.to(torch_device_name(args.device))
        student.model.eval()
        criterion = v8DetectionLoss(student.model)
        normalize_loss_hyp(criterion)
        init_pt = weights_dir / "init.pt"
        save_model(student, init_pt)
        row["init_pt"] = str(init_pt)

        if args.init_only:
            row.update({"status": "passed", "best_loss": "", "last_loss": "", "best_pt": str(init_pt), "last_pt": str(init_pt)})
        else:
            paths = select_images(resolve_split(Path(args.data), args.split), args.max_images)
            if not paths:
                raise FileNotFoundError(f"no images found for {args.data}:{args.split}")
            teacher = load_yolo_model(teacher_weights, args.device)
            class_teacher = None
            if Path(class_teacher_weights).resolve() != Path(teacher_weights).resolve():
                class_teacher = load_yolo_model(class_teacher_weights, args.device)
            trainable = set_trainable_scope(student, args.train_scope)
            report["trainable"] = trainable
            params = [p for p in student.model.parameters() if p.requires_grad]
            if not params:
                raise RuntimeError(f"no trainable parameters for scope={args.train_scope}")
            optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
            layers = parse_ints(args.feature_layers)
            best_loss = float("inf")
            last_loss = 0.0
            best_pt = weights_dir / "best_distill.pt"
            last_pt = weights_dir / "last_distill.pt"
            epoch_checkpoints: List[str] = []
            metric_keys = [
                "loss",
                "loss_gt",
                "loss_gt_box",
                "loss_gt_cls",
                "loss_gt_dfl",
                "loss_dfl_kl",
                "loss_dfl_exp",
                "loss_raw_cls",
                "loss_match_box_l1",
                "loss_match_box_ciou",
                "loss_match_cls",
                "loss_quality_cls",
                "loss_hard_box_l1",
                "loss_unmatched_suppress",
                "loss_feature",
                "fg_anchor_count",
                "matched_count",
                "teacher_after_nms",
                "student_pool",
                "matched_iou_mean",
                "hard_match_count",
            ]
            for epoch in range(1, args.epochs + 1):
                epoch_paths = list(paths)
                random.Random(args.seed + epoch).shuffle(epoch_paths)
                sums = {key: 0.0 for key in metric_keys}
                steps = 0
                started = time.perf_counter()
                for batch_paths in chunks(epoch_paths, args.batch):
                    images, gt_batch, _ = image_batch_with_labels(batch_paths, args.imgsz, args.device)
                    optimizer.zero_grad(set_to_none=True)
                    loss, parts = strong_recovery_one_batch(
                        teacher,
                        class_teacher,
                        student,
                        criterion,
                        images,
                        gt_batch,
                        regs,
                        rp_ranges,
                        args,
                        layers,
                    )
                    loss.backward()
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                    optimizer.step()
                    steps += 1
                    for key, value in parts.items():
                        if key in sums:
                            sums[key] += float(value)
                averages = {key: value / max(steps, 1) for key, value in sums.items()}
                averages.update({"epoch": epoch, "steps": steps, "elapsed_sec": time.perf_counter() - started})
                last_loss = averages["loss"]
                save_model(student, last_pt)
                if args.save_epoch_checkpoints:
                    epoch_pt = weights_dir / f"epoch_{epoch:03d}.pt"
                    save_model(student, epoch_pt)
                    averages["checkpoint"] = str(epoch_pt)
                    epoch_checkpoints.append(str(epoch_pt))
                if last_loss < best_loss:
                    best_loss = last_loss
                    save_model(student, best_pt)
                report["epochs"].append(averages)
            row.update(
                {
                    "status": "passed",
                    "best_loss": best_loss,
                    "last_loss": last_loss,
                    "best_pt": str(best_pt),
                    "last_pt": str(last_pt),
                    "epoch_checkpoints": ";".join(epoch_checkpoints),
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

