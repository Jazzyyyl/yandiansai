from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.d3_dfl_distill_utils import (  # noqa: E402
    aligned_iou_xywh,
    forward_raw,
    image_batch,
    load_yolo_model,
    prediction_to_bcn,
    resolve_split,
    save_json,
    select_images,
    torch_device_name,
)
from src.training.d3_distill_rpdfl import (  # noqa: E402
    chunks,
    dfl_centers,
    load_resampled_teacher_weights,
    run_supervised_finetune,
    save_model,
    set_dfl_env,
    set_trainable_scope,
)
from src.training.d3_regmax_train import (  # noqa: E402
    ensure_data_yaml,
    ensure_regmax_patch,
    ensure_rpdfl_patch,
    ensure_weights,
    make_variant_yaml,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="D3 Decode-Aware KD v2 for RegMax/RP-DFL students")
    parser.add_argument("--teacher", default="models/raw/yolo11n.pt")
    parser.add_argument("--regmax", type=int, required=True)
    parser.add_argument("--rp-range", type=float, default=15.0)
    parser.add_argument("--dfl-centers", default="")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--data", default="datasets/coco2017/coco_train2017_10k.yaml")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-images", type=int, default=10000)
    parser.add_argument("--distill-epochs", type=int, default=20)
    parser.add_argument("--finetune-epochs", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=20260610)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-scope", choices=["box_head", "detect_head", "all"], default="all")
    parser.add_argument("--topk", type=int, default=256)
    parser.add_argument("--fg-thr", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--alpha-dfl-kl", type=float, default=1.0)
    parser.add_argument("--alpha-dfl-exp", type=float, default=0.25)
    parser.add_argument("--alpha-box-l1", type=float, default=0.5)
    parser.add_argument("--alpha-box-iou", type=float, default=1.0)
    parser.add_argument("--alpha-box-giou", type=float, default=0.0)
    parser.add_argument("--alpha-box-ciou", type=float, default=0.0)
    parser.add_argument("--alpha-hard-box-l1", type=float, default=0.0)
    parser.add_argument("--alpha-cls-kl", type=float, default=0.5)
    parser.add_argument("--alpha-feature", type=float, default=0.05)
    parser.add_argument("--hard-iou-thr", type=float, default=0.85)
    parser.add_argument("--hard-iou-min", type=int, default=16)
    parser.add_argument("--feature-layers", default="16,19,22", help="Comma-separated model.model layer indexes; empty disables feature distill")
    parser.add_argument("--finetune-box", type=float, default=7.5)
    parser.add_argument("--finetune-cls", type=float, default=0.5)
    parser.add_argument("--finetune-dfl", type=float, default=1.5)
    parser.add_argument("--project", default="outputs/d3_regmax10_kd_v2")
    parser.add_argument("--name", default="")
    parser.add_argument("--arch-dir", default="models/arch/d3")
    parser.add_argument("--json", default="")
    parser.add_argument("--csv", default="results/raw_csv/d3_regmax10_kd_v2.csv")
    parser.add_argument("--md", default="")
    parser.add_argument("--init-only", action="store_true")
    return parser.parse_args()


def parse_ints(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.replace("/", ",").split(",") if x.strip()]


def as_bcn(pred: Any):
    return prediction_to_bcn(pred)


def topk_decoded_vectors(teacher_pred: Any, student_pred: Any, topk: int):
    import torch

    teacher = as_bcn(teacher_pred)
    student = as_bcn(student_pred)
    if teacher is None or student is None:
        return None
    n = min(teacher.shape[2], student.shape[2])
    c = min(teacher.shape[1], student.shape[1])
    teacher = teacher[:, :c, :n]
    student = student[:, :c, :n]
    if c <= 4:
        return None
    teacher_scores = teacher[:, 4:, :].max(dim=1).values
    k = min(int(topk), int(n))
    top_idx = torch.topk(teacher_scores, k=k, dim=1).indices
    idx_box = top_idx.unsqueeze(1).expand(-1, 4, -1)
    return {
        "teacher_boxes": teacher[:, :4, :].gather(2, idx_box).transpose(1, 2).reshape(-1, 4),
        "student_boxes": student[:, :4, :].gather(2, idx_box).transpose(1, 2).reshape(-1, 4),
    }


def xywh_to_xyxy(boxes: Any):
    import torch

    x, y, w, h = boxes.unbind(dim=-1)
    half_w = w.clamp_min(1e-6) / 2.0
    half_h = h.clamp_min(1e-6) / 2.0
    return torch.stack((x - half_w, y - half_h, x + half_w, y + half_h), dim=-1)


def generalized_iou_xywh(box1: Any, box2: Any):
    b1 = xywh_to_xyxy(box1)
    b2 = xywh_to_xyxy(box2)
    x1 = torch_max(b1[:, 0], b2[:, 0])
    y1 = torch_max(b1[:, 1], b2[:, 1])
    x2 = torch_min(b1[:, 2], b2[:, 2])
    y2 = torch_min(b1[:, 3], b2[:, 3])
    inter = (x2 - x1).clamp_min(0) * (y2 - y1).clamp_min(0)
    area1 = (b1[:, 2] - b1[:, 0]).clamp_min(0) * (b1[:, 3] - b1[:, 1]).clamp_min(0)
    area2 = (b2[:, 2] - b2[:, 0]).clamp_min(0) * (b2[:, 3] - b2[:, 1]).clamp_min(0)
    union = (area1 + area2 - inter).clamp_min(1e-7)
    iou = inter / union
    cx1 = torch_min(b1[:, 0], b2[:, 0])
    cy1 = torch_min(b1[:, 1], b2[:, 1])
    cx2 = torch_max(b1[:, 2], b2[:, 2])
    cy2 = torch_max(b1[:, 3], b2[:, 3])
    c_area = ((cx2 - cx1).clamp_min(0) * (cy2 - cy1).clamp_min(0)).clamp_min(1e-7)
    return iou - (c_area - union) / c_area


def complete_iou_xywh(box1: Any, box2: Any):
    import math
    import torch

    b1 = xywh_to_xyxy(box1)
    b2 = xywh_to_xyxy(box2)
    x1 = torch.maximum(b1[:, 0], b2[:, 0])
    y1 = torch.maximum(b1[:, 1], b2[:, 1])
    x2 = torch.minimum(b1[:, 2], b2[:, 2])
    y2 = torch.minimum(b1[:, 3], b2[:, 3])
    inter = (x2 - x1).clamp_min(0) * (y2 - y1).clamp_min(0)
    w1 = (b1[:, 2] - b1[:, 0]).clamp_min(1e-6)
    h1 = (b1[:, 3] - b1[:, 1]).clamp_min(1e-6)
    w2 = (b2[:, 2] - b2[:, 0]).clamp_min(1e-6)
    h2 = (b2[:, 3] - b2[:, 1]).clamp_min(1e-6)
    union = (w1 * h1 + w2 * h2 - inter).clamp_min(1e-7)
    iou = inter / union

    center_dist = (box1[:, 0] - box2[:, 0]).pow(2) + (box1[:, 1] - box2[:, 1]).pow(2)
    enclosing_w = (torch.maximum(b1[:, 2], b2[:, 2]) - torch.minimum(b1[:, 0], b2[:, 0])).clamp_min(1e-6)
    enclosing_h = (torch.maximum(b1[:, 3], b2[:, 3]) - torch.minimum(b1[:, 1], b2[:, 1])).clamp_min(1e-6)
    enclosing_diag = enclosing_w.pow(2) + enclosing_h.pow(2) + 1e-7
    v = (4 / (math.pi**2)) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)).pow(2)
    with torch.no_grad():
        alpha = v / (1 - iou + v + 1e-7)
    return iou - center_dist / enclosing_diag - alpha * v


def torch_min(a: Any, b: Any):
    import torch

    return torch.minimum(a, b)


def torch_max(a: Any, b: Any):
    import torch

    return torch.maximum(a, b)


def masked_vector_mean(values: Any, mask: Any):
    if values.numel() == 0:
        return values.new_tensor(0.0)
    if mask is None or int(mask.sum().detach().item()) == 0:
        return values.mean()
    return values[mask].mean()


def teacher_prob_to_student_bins(teacher_prob: Any, teacher_centers: Any, student_centers: Any):
    import torch

    target = torch.zeros(
        teacher_prob.shape[0],
        teacher_prob.shape[1],
        int(student_centers.numel()),
        teacher_prob.shape[3],
        device=teacher_prob.device,
        dtype=teacher_prob.dtype,
    )
    for t_idx in range(int(teacher_centers.numel())):
        center = float(teacher_centers[t_idx].detach().item())
        mass = teacher_prob[:, :, t_idx, :]
        if center <= float(student_centers[0].detach().item()):
            target[:, :, 0, :] += mass
            continue
        if center >= float(student_centers[-1].detach().item()):
            target[:, :, -1, :] += mass
            continue
        right = int(torch.searchsorted(student_centers, torch.tensor(center, device=student_centers.device), right=False).item())
        left = max(0, right - 1)
        denom = max(float(student_centers[right].detach().item() - student_centers[left].detach().item()), 1e-6)
        weight_right = (center - float(student_centers[left].detach().item())) / denom
        target[:, :, left, :] += mass * (1.0 - weight_right)
        target[:, :, right, :] += mass * weight_right
    return target.clamp_min(1e-9)


def foreground_mask(cls_logits: Any, topk: int, threshold: float):
    import torch

    scores = cls_logits.sigmoid().amax(dim=1)
    mask = scores >= float(threshold)
    k = min(int(topk), int(scores.shape[1]))
    if k > 0:
        idx = torch.topk(scores, k=k, dim=1).indices
        top_mask = torch.zeros_like(mask)
        top_mask.scatter_(1, idx, True)
        mask = mask | top_mask
    return mask


def masked_mean(values: Any, mask: Any):
    if values.numel() == 0:
        return values.new_tensor(0.0)
    if mask is None:
        return values.mean()
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(1)
    mask = mask.to(values.dtype)
    denom = mask.sum().clamp_min(1.0)
    return (values * mask).sum() / denom


def raw_level_losses(teacher_levels: Sequence[Any], student_levels: Sequence[Any], args: argparse.Namespace):
    import torch
    import torch.nn.functional as F

    teacher_centers = torch.arange(16, dtype=torch.float32, device=student_levels[0].device)
    student_centers = dfl_centers(args.regmax, args.rp_range, args.dfl_centers).to(student_levels[0].device)
    dfl_kl_losses = []
    dfl_exp_losses = []
    cls_kl_losses = []
    for teacher_level, student_level in zip(teacher_levels, student_levels):
        if teacher_level.shape[0] != student_level.shape[0] or teacher_level.shape[2:] != student_level.shape[2:]:
            continue
        b, _, h, w = student_level.shape
        n = h * w
        teacher_box = teacher_level[:, :64].reshape(b, 4, 16, n)
        student_box = student_level[:, : 4 * args.regmax].reshape(b, 4, args.regmax, n)
        teacher_prob = teacher_box.softmax(dim=2)
        target_prob = teacher_prob_to_student_bins(teacher_prob, teacher_centers, student_centers)
        student_log = student_box.log_softmax(dim=2)
        per_anchor_kl = F.kl_div(student_log, target_prob, reduction="none").sum(dim=2).mean(dim=1)

        teacher_dist = (teacher_prob * teacher_centers.view(1, 1, 16, 1)).sum(dim=2)
        student_prob = student_box.softmax(dim=2)
        student_dist = (student_prob * student_centers.view(1, 1, args.regmax, 1)).sum(dim=2)
        per_anchor_exp = F.smooth_l1_loss(student_dist, teacher_dist, reduction="none").mean(dim=1)

        teacher_cls = teacher_level[:, 64:144].reshape(b, 80, n)
        student_cls = student_level[:, 4 * args.regmax : 4 * args.regmax + 80].reshape(b, 80, n)
        mask = foreground_mask(teacher_cls, args.topk, args.fg_thr)
        dfl_kl_losses.append(masked_mean(per_anchor_kl, mask))
        dfl_exp_losses.append(masked_mean(per_anchor_exp, mask))

        temp = float(args.temperature)
        teacher_target = (teacher_cls / temp).softmax(dim=1)
        student_logprob = (student_cls / temp).log_softmax(dim=1)
        per_anchor_cls = F.kl_div(student_logprob, teacher_target, reduction="none").sum(dim=1) * (temp * temp)
        cls_kl_losses.append(masked_mean(per_anchor_cls, mask))
    zero = student_levels[0].new_tensor(0.0) if student_levels else None
    if zero is None:
        raise RuntimeError("no student raw levels found")
    return (
        sum(dfl_kl_losses) / max(len(dfl_kl_losses), 1) if dfl_kl_losses else zero,
        sum(dfl_exp_losses) / max(len(dfl_exp_losses), 1) if dfl_exp_losses else zero,
        sum(cls_kl_losses) / max(len(cls_kl_losses), 1) if cls_kl_losses else zero,
    )


@contextmanager
def feature_capture(yolo: Any, layers: Sequence[int]):
    captures: Dict[int, Any] = {}
    handles = []
    modules = getattr(getattr(yolo, "model", None), "model", [])

    def make_hook(idx: int):
        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            captures[idx] = output

        return hook

    for idx in layers:
        if 0 <= idx < len(modules):
            handles.append(modules[idx].register_forward_hook(make_hook(idx)))
    try:
        yield captures
    finally:
        for handle in handles:
            handle.remove()


def feature_loss(teacher_feats: Dict[int, Any], student_feats: Dict[int, Any]):
    import torch
    import torch.nn.functional as F

    losses = []
    device = None
    for idx, student in student_feats.items():
        teacher = teacher_feats.get(idx)
        if torch.is_tensor(student):
            device = student.device
        if not torch.is_tensor(teacher) or not torch.is_tensor(student):
            continue
        if tuple(teacher.shape) != tuple(student.shape):
            continue
        losses.append(F.mse_loss(student, teacher.detach()))
    if losses:
        return sum(losses) / len(losses)
    return torch.tensor(0.0, device=device or "cpu")


def distill_one_batch(teacher: Any, student: Any, images: Any, args: argparse.Namespace, layers: Sequence[int]) -> Tuple[Any, Dict[str, float]]:
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        with feature_capture(teacher, layers) as teacher_feats:
            teacher_pred, teacher_levels = forward_raw(teacher, images)
            teacher_feats = {k: v.detach() if torch.is_tensor(v) else v for k, v in teacher_feats.items()}
    with feature_capture(student, layers) as student_feats:
        student_pred, student_levels = forward_raw(student, images)
        student_feats = dict(student_feats)

    loss_dfl_kl, loss_dfl_exp, loss_cls_kl = raw_level_losses(teacher_levels, student_levels, args)
    aligned = topk_decoded_vectors(teacher_pred, student_pred, args.topk)
    if aligned:
        aligned_ious = aligned_iou_xywh(aligned["student_boxes"], aligned["teacher_boxes"])
        loss_box_l1 = F.smooth_l1_loss(aligned["student_boxes"], aligned["teacher_boxes"])
        loss_box_iou = 1.0 - aligned_ious.mean()
        hard_mask = aligned_ious.detach() >= float(args.hard_iou_thr)
        if int(hard_mask.sum().detach().item()) < int(args.hard_iou_min):
            hard_mask = None
        loss_box_giou = 1.0 - masked_vector_mean(generalized_iou_xywh(aligned["student_boxes"], aligned["teacher_boxes"]), hard_mask)
        loss_box_ciou = 1.0 - masked_vector_mean(complete_iou_xywh(aligned["student_boxes"], aligned["teacher_boxes"]), hard_mask)
        per_box_l1 = F.smooth_l1_loss(aligned["student_boxes"], aligned["teacher_boxes"], reduction="none").mean(dim=1)
        loss_hard_box_l1 = masked_vector_mean(per_box_l1, hard_mask)
        hard_count = int(aligned_ious.numel() if hard_mask is None else hard_mask.sum().detach().item())
    else:
        loss_box_l1 = loss_dfl_kl.new_tensor(0.0)
        loss_box_iou = loss_dfl_kl.new_tensor(0.0)
        loss_box_giou = loss_dfl_kl.new_tensor(0.0)
        loss_box_ciou = loss_dfl_kl.new_tensor(0.0)
        loss_hard_box_l1 = loss_dfl_kl.new_tensor(0.0)
        hard_count = 0
    loss_feature = feature_loss(teacher_feats, student_feats).to(loss_dfl_kl.device)
    total = (
        args.alpha_dfl_kl * loss_dfl_kl
        + args.alpha_dfl_exp * loss_dfl_exp
        + args.alpha_box_l1 * loss_box_l1
        + args.alpha_box_iou * loss_box_iou
        + args.alpha_box_giou * loss_box_giou
        + args.alpha_box_ciou * loss_box_ciou
        + args.alpha_hard_box_l1 * loss_hard_box_l1
        + args.alpha_cls_kl * loss_cls_kl
        + args.alpha_feature * loss_feature
    )
    return total, {
        "loss": float(total.detach().item()),
        "loss_dfl_kl": float(loss_dfl_kl.detach().item()),
        "loss_dfl_exp": float(loss_dfl_exp.detach().item()),
        "loss_box_l1": float(loss_box_l1.detach().item()),
        "loss_box_iou": float(loss_box_iou.detach().item()),
        "loss_box_giou": float(loss_box_giou.detach().item()),
        "loss_box_ciou": float(loss_box_ciou.detach().item()),
        "loss_hard_box_l1": float(loss_hard_box_l1.detach().item()),
        "hard_iou_count": float(hard_count),
        "loss_cls_kl": float(loss_cls_kl.detach().item()),
        "loss_feature": float(loss_feature.detach().item()),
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
    row = report["row"]
    lines = [
        "# D3 Decode-Aware KD v2",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Result",
        "",
        f"- Name: `{row['name']}`",
        f"- Status: `{row['status']}`",
        f"- RegMax / RP range: `{row['regmax']}` / `{row['rp_range']}`",
        f"- DFL centers: `{row['dfl_centers']}`",
        f"- Distill epochs: `{row['distill_epochs']}`",
        f"- Finetune epochs: `{row['finetune_epochs']}`",
        f"- Train scope: `{row['train_scope']}`",
        f"- Best loss: `{row.get('best_distill_loss', '')}`",
        "",
        "## Loss Terms",
        "",
        f"- DFL KL: `{report['args']['alpha_dfl_kl']}`",
        f"- DFL expected distance: `{report['args']['alpha_dfl_exp']}`",
        f"- Decoded box L1: `{report['args']['alpha_box_l1']}`",
        f"- Decoded box IoU: `{report['args']['alpha_box_iou']}`",
        f"- Decoded box GIoU: `{report['args']['alpha_box_giou']}`",
        f"- Decoded box CIoU: `{report['args']['alpha_box_ciou']}`",
        f"- High-IoU hard box L1: `{report['args']['alpha_hard_box_l1']}` "
        f"(thr `{report['args']['hard_iou_thr']}`, min `{report['args']['hard_iou_min']}`)",
        f"- Class logits KL: `{report['args']['alpha_cls_kl']}`",
        f"- Feature distill: `{report['args']['alpha_feature']}` on layers `{report['args']['feature_layers']}`",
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
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    set_dfl_env(args.regmax, args.rp_range, args.dfl_centers)
    ensure_regmax_patch()
    if args.rp_range > 0 or args.dfl_centers.strip():
        ensure_rpdfl_patch()
    ensure_data_yaml(Path(args.data)) if Path(args.data).suffix.lower() == ".yaml" and Path(args.data).name == "coco8.yaml" else None
    teacher_weights = ensure_weights(Path(args.teacher))
    layers = parse_ints(args.feature_layers)
    name = args.name or f"d3_kdv2_regmax{args.regmax}_rp{args.rp_range:g}_img{args.imgsz}"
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
            report["trainable"] = set_trainable_scope(student, args.train_scope)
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
                sums: Dict[str, float] = {}
                steps = 0
                started = time.perf_counter()
                for batch_paths in chunks(epoch_paths, args.batch):
                    batch, _ = image_batch(batch_paths, args.imgsz, args.device)
                    optimizer.zero_grad(set_to_none=True)
                    loss, parts = distill_one_batch(teacher, student, batch, args, layers)
                    loss.backward()
                    optimizer.step()
                    steps += 1
                    for key, value in parts.items():
                        sums[key] = sums.get(key, 0.0) + float(value)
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

