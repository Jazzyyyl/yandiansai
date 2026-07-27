from __future__ import annotations

import argparse
import csv
import json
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
from src.training.d3_distill_rpdfl_v2 import (  # noqa: E402
    complete_iou_xywh,
    feature_capture,
    feature_loss,
    foreground_mask,
    masked_mean,
    raw_level_losses,
)
from src.training.d3_regmax_train import (  # noqa: E402
    ensure_data_yaml,
    ensure_regmax_patch,
    ensure_rpdfl_patch,
    ensure_weights,
    make_variant_yaml,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="D3 Decode-Aware KD v3 with matched teacher boxes")
    parser.add_argument("--teacher", default="models/raw/yolo11n.pt")
    parser.add_argument("--student-init", default="", help="Optional existing student checkpoint for staged KD")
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
    parser.add_argument("--feature-layers", default="16,19,22", help="Comma-separated model.model layer indexes; empty disables feature distill")
    parser.add_argument("--teacher-score-thr", type=float, default=0.25)
    parser.add_argument("--teacher-topk", type=int, default=100)
    parser.add_argument("--student-topk", type=int, default=400)
    parser.add_argument("--teacher-nms-iou", type=float, default=0.60)
    parser.add_argument("--match-iou-thr", type=float, default=0.35)
    parser.add_argument("--hard-match-iou-thr", type=float, default=0.60)
    parser.add_argument("--quality-gamma", type=float, default=0.0)
    parser.add_argument("--alpha-dfl-kl", type=float, default=1.0)
    parser.add_argument("--alpha-dfl-exp", type=float, default=0.25)
    parser.add_argument("--alpha-dfl-var", type=float, default=0.0)
    parser.add_argument("--alpha-dfl-entropy", type=float, default=0.0)
    parser.add_argument("--alpha-dfl-tail", type=float, default=0.0)
    parser.add_argument("--dfl-tail-thresholds", default="7,10")
    parser.add_argument("--dfl-shape-warmup-epochs", type=int, default=0, help="Delay entropy/tail losses for the first N epochs")
    parser.add_argument("--alpha-raw-cls-kl", type=float, default=0.5)
    parser.add_argument("--alpha-match-box-l1", type=float, default=0.5)
    parser.add_argument("--alpha-match-box-ciou", type=float, default=1.0)
    parser.add_argument("--alpha-match-cls", type=float, default=0.25)
    parser.add_argument("--alpha-quality-cls", type=float, default=0.0)
    parser.add_argument("--alpha-hard-box-l1", type=float, default=0.0)
    parser.add_argument("--alpha-unmatched-suppress", type=float, default=0.0)
    parser.add_argument("--alpha-feature", type=float, default=0.05)
    parser.add_argument("--finetune-box", type=float, default=7.5)
    parser.add_argument("--finetune-cls", type=float, default=0.5)
    parser.add_argument("--finetune-dfl", type=float, default=1.5)
    parser.add_argument("--project", default="outputs/d3_regmax10_kd_v3")
    parser.add_argument("--name", default="")
    parser.add_argument("--arch-dir", default="models/arch/d3")
    parser.add_argument("--json", default="")
    parser.add_argument("--csv", default="results/raw_csv/d3_regmax10_kd_v3.csv")
    parser.add_argument("--md", default="")
    parser.add_argument("--init-only", action="store_true")
    return parser.parse_args()


def parse_ints(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.replace("/", ",").split(",") if x.strip()]


def parse_floats(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.replace("/", ",").split(",") if x.strip()]


def score_prob(scores: Any):
    if scores.numel() == 0:
        return scores
    max_value = float(scores.detach().max().item())
    min_value = float(scores.detach().min().item())
    if max_value > 1.0 or min_value < 0.0:
        return scores.sigmoid()
    return scores.clamp(0.0, 1.0)


def xywh_to_xyxy_last(boxes: Any):
    import torch

    x, y, w, h = boxes.unbind(dim=-1)
    half_w = w.clamp_min(1e-6) / 2.0
    half_h = h.clamp_min(1e-6) / 2.0
    return torch.stack((x - half_w, y - half_h, x + half_w, y + half_h), dim=-1)


def pairwise_iou_xywh(boxes_a: Any, boxes_b: Any):
    if boxes_a.numel() == 0 or boxes_b.numel() == 0:
        return boxes_a.new_zeros((boxes_a.shape[0], boxes_b.shape[0]))
    a = xywh_to_xyxy_last(boxes_a)
    b = xywh_to_xyxy_last(boxes_b)
    lt = torch_max(a[:, None, :2], b[None, :, :2])
    rb = torch_min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = ((a[:, 2] - a[:, 0]).clamp_min(0.0) * (a[:, 3] - a[:, 1]).clamp_min(0.0))[:, None]
    area_b = ((b[:, 2] - b[:, 0]).clamp_min(0.0) * (b[:, 3] - b[:, 1]).clamp_min(0.0))[None, :]
    return inter / (area_a + area_b - inter + 1e-9)


def torch_min(a: Any, b: Any):
    import torch

    return torch.minimum(a, b)


def torch_max(a: Any, b: Any):
    import torch

    return torch.maximum(a, b)


def weighted_mean(values: Any, weights: Any):
    if values.numel() == 0:
        return values.new_tensor(0.0)
    weights = weights.to(values.device, values.dtype).clamp_min(0.0)
    denom = weights.sum().clamp_min(1e-6)
    return (values * weights).sum() / denom


def nms_teacher_indices(boxes: Any, scores: Any, classes: Any, iou_thr: float, topk: int):
    import torch

    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    order = torch.argsort(scores, descending=True)
    keep: List[Any] = []
    while int(order.numel()) > 0 and len(keep) < int(topk):
        idx = order[0]
        keep.append(idx)
        if int(order.numel()) == 1:
            break
        rest = order[1:]
        same_class = classes[rest] == classes[idx]
        ious = pairwise_iou_xywh(boxes[idx].view(1, 4), boxes[rest]).view(-1)
        suppress = same_class & (ious > float(iou_thr))
        order = rest[~suppress]
    if not keep:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    return torch.stack(keep).long()


def prepare_candidates(pred: Any, score_thr: float, topk: int, nms_iou: float = 0.0, apply_nms: bool = False):
    import torch

    if pred.shape[0] <= 4:
        return {}
    boxes = pred[:4].transpose(0, 1)
    cls_values = pred[4:].transpose(0, 1)
    scores_raw, classes = cls_values.max(dim=1)
    scores = score_prob(scores_raw)
    keep = torch.nonzero(scores >= float(score_thr), as_tuple=False).flatten()
    if int(keep.numel()) == 0:
        limit = min(int(topk), int(scores.numel()))
        keep = torch.topk(scores, k=limit, dim=0).indices
    if int(keep.numel()) > int(topk):
        top_local = torch.topk(scores[keep], k=int(topk), dim=0).indices
        keep = keep[top_local]
    if apply_nms:
        local_keep = nms_teacher_indices(boxes[keep].detach(), scores[keep].detach(), classes[keep].detach(), nms_iou, topk)
        keep = keep[local_keep]
    return {
        "indices": keep,
        "boxes": boxes[keep],
        "cls": cls_values[keep],
        "scores": scores[keep],
        "classes": classes[keep],
    }


def matched_box_vectors(teacher_pred: Any, student_pred: Any, args: argparse.Namespace):
    import torch

    teacher = prediction_to_bcn(teacher_pred)
    student = prediction_to_bcn(student_pred)
    if teacher is None or student is None:
        return None
    batch = min(int(teacher.shape[0]), int(student.shape[0]))
    n = min(int(teacher.shape[2]), int(student.shape[2]))
    c = min(int(teacher.shape[1]), int(student.shape[1]))
    teacher = teacher[:batch, :c, :n]
    student = student[:batch, :c, :n]
    matched_teacher_boxes = []
    matched_student_boxes = []
    matched_teacher_cls = []
    matched_student_cls = []
    matched_teacher_scores = []
    matched_ious = []
    unmatched_student_scores = []
    teacher_after_nms = 0
    student_pool = 0

    for image_idx in range(batch):
        t = prepare_candidates(
            teacher[image_idx],
            score_thr=args.teacher_score_thr,
            topk=args.teacher_topk,
            nms_iou=args.teacher_nms_iou,
            apply_nms=True,
        )
        s = prepare_candidates(
            student[image_idx],
            score_thr=0.0,
            topk=args.student_topk,
            apply_nms=False,
        )
        if not t or not s:
            continue
        teacher_after_nms += int(t["boxes"].shape[0])
        student_pool += int(s["boxes"].shape[0])
        used = torch.zeros((s["boxes"].shape[0],), dtype=torch.bool, device=s["boxes"].device)
        order = torch.argsort(t["scores"].detach(), descending=True)
        for teacher_local in order:
            same_class = s["classes"] == t["classes"][teacher_local]
            available = same_class & (~used)
            if int(available.sum().item()) == 0:
                continue
            candidate_idx = torch.nonzero(available, as_tuple=False).flatten()
            ious = pairwise_iou_xywh(t["boxes"][teacher_local].detach().view(1, 4), s["boxes"][candidate_idx].detach()).view(-1)
            best_pos = torch.argmax(ious)
            best_iou = ious[best_pos]
            if float(best_iou.item()) < float(args.match_iou_thr):
                continue
            student_local = candidate_idx[best_pos]
            used[student_local] = True
            matched_teacher_boxes.append(t["boxes"][teacher_local].detach())
            matched_student_boxes.append(s["boxes"][student_local])
            matched_teacher_cls.append(t["cls"][teacher_local].detach())
            matched_student_cls.append(s["cls"][student_local])
            matched_teacher_scores.append(t["scores"][teacher_local].detach())
            matched_ious.append(best_iou.detach())
        if args.alpha_unmatched_suppress > 0:
            if matched_teacher_boxes:
                max_iou = pairwise_iou_xywh(s["boxes"].detach(), t["boxes"].detach()).max(dim=1).values
                unmatched = (~used) & (max_iou < float(args.match_iou_thr))
            else:
                unmatched = ~used
            if int(unmatched.sum().item()) > 0:
                unmatched_student_scores.append(s["scores"][unmatched])

    if not matched_teacher_boxes:
        zero = student.new_tensor(0.0)
        return {
            "teacher_boxes": student.new_zeros((0, 4)),
            "student_boxes": student.new_zeros((0, 4)),
            "teacher_cls": student.new_zeros((0, max(c - 4, 0))),
            "student_cls": student.new_zeros((0, max(c - 4, 0))),
            "teacher_scores": student.new_zeros((0,)),
            "match_ious": student.new_zeros((0,)),
            "unmatched_scores": student.new_zeros((0,)),
            "teacher_after_nms": teacher_after_nms,
            "student_pool": student_pool,
        }
    unmatched_scores = torch.cat(unmatched_student_scores, dim=0) if unmatched_student_scores else student.new_zeros((0,))
    return {
        "teacher_boxes": torch.stack(matched_teacher_boxes, dim=0),
        "student_boxes": torch.stack(matched_student_boxes, dim=0),
        "teacher_cls": torch.stack(matched_teacher_cls, dim=0),
        "student_cls": torch.stack(matched_student_cls, dim=0),
        "teacher_scores": torch.stack(matched_teacher_scores, dim=0),
        "match_ious": torch.stack(matched_ious, dim=0),
        "unmatched_scores": unmatched_scores,
        "teacher_after_nms": teacher_after_nms,
        "student_pool": student_pool,
    }


def matched_losses(teacher_pred: Any, student_pred: Any, args: argparse.Namespace, zero: Any):
    import torch.nn.functional as F

    matched = matched_box_vectors(teacher_pred, student_pred, args)
    if not matched or int(matched["student_boxes"].shape[0]) == 0:
        return (
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            {
                "matched_count": 0.0,
                "teacher_after_nms": 0.0,
                "student_pool": 0.0,
                "matched_iou_mean": 0.0,
                "matched_iou_p50": 0.0,
                "hard_match_count": 0.0,
                "unmatched_count": 0.0,
            },
        )
    teacher_boxes = matched["teacher_boxes"]
    student_boxes = matched["student_boxes"]
    teacher_scores = matched["teacher_scores"].clamp_min(1e-4)
    match_ious = matched["match_ious"]
    quality_weights = teacher_scores * match_ious.clamp_min(1e-4).pow(float(args.quality_gamma))

    per_box_l1 = F.smooth_l1_loss(student_boxes, teacher_boxes, reduction="none").mean(dim=1)
    loss_box_l1 = weighted_mean(per_box_l1, quality_weights)
    ciou = complete_iou_xywh(student_boxes, teacher_boxes)
    loss_box_ciou = weighted_mean(1.0 - ciou, quality_weights)
    per_cls = F.mse_loss(score_prob(matched["student_cls"]), score_prob(matched["teacher_cls"]), reduction="none").mean(dim=1)
    loss_cls = weighted_mean(per_cls, quality_weights)

    teacher_quality = score_prob(matched["teacher_cls"]).detach() * match_ious.detach().view(-1, 1).clamp(0.0, 1.0).pow(float(args.quality_gamma))
    per_quality = F.mse_loss(score_prob(matched["student_cls"]), teacher_quality, reduction="none").mean(dim=1)
    loss_quality_cls = weighted_mean(per_quality, teacher_scores)

    hard_mask = match_ious >= float(args.hard_match_iou_thr)
    if int(hard_mask.sum().item()) > 0:
        loss_hard_l1 = weighted_mean(per_box_l1[hard_mask], quality_weights[hard_mask])
    else:
        loss_hard_l1 = zero
    if matched["unmatched_scores"].numel() > 0:
        loss_unmatched = matched["unmatched_scores"].pow(2).mean()
    else:
        loss_unmatched = zero
    sorted_iou = match_ious.detach().sort().values
    p50 = float(sorted_iou[int(0.5 * (len(sorted_iou) - 1))].item()) if len(sorted_iou) else 0.0
    stats = {
        "matched_count": float(student_boxes.shape[0]),
        "teacher_after_nms": float(matched["teacher_after_nms"]),
        "student_pool": float(matched["student_pool"]),
        "matched_iou_mean": float(match_ious.mean().item()),
        "matched_iou_p50": p50,
        "hard_match_count": float(hard_mask.sum().item()),
        "unmatched_count": float(matched["unmatched_scores"].numel()),
    }
    return loss_box_l1, loss_box_ciou, loss_cls, loss_quality_cls, loss_hard_l1, loss_unmatched, stats


def dfl_shape_losses(teacher_levels: Sequence[Any], student_levels: Sequence[Any], args: argparse.Namespace):
    import torch
    import torch.nn.functional as F

    if not student_levels:
        raise RuntimeError("no student raw levels found")
    zero = student_levels[0].new_tensor(0.0)
    teacher_centers = torch.arange(16, dtype=torch.float32, device=student_levels[0].device)
    student_centers = dfl_centers(args.regmax, args.rp_range, args.dfl_centers).to(student_levels[0].device)
    tail_thresholds = parse_floats(args.dfl_tail_thresholds)
    var_losses = []
    entropy_losses = []
    tail_losses = []

    for teacher_level, student_level in zip(teacher_levels, student_levels):
        if teacher_level.shape[0] != student_level.shape[0] or teacher_level.shape[2:] != student_level.shape[2:]:
            continue
        b, _, h, w = student_level.shape
        n = h * w
        teacher_box = teacher_level[:, :64].reshape(b, 4, 16, n)
        student_box = student_level[:, : 4 * args.regmax].reshape(b, 4, args.regmax, n)
        teacher_prob = teacher_box.softmax(dim=2)
        student_prob = student_box.softmax(dim=2)

        teacher_center_view = teacher_centers.view(1, 1, 16, 1)
        student_center_view = student_centers.view(1, 1, args.regmax, 1)
        teacher_mean = (teacher_prob * teacher_center_view).sum(dim=2)
        student_mean = (student_prob * student_center_view).sum(dim=2)
        teacher_var = (teacher_prob * (teacher_center_view - teacher_mean.unsqueeze(2)).pow(2)).sum(dim=2)
        student_var = (student_prob * (student_center_view - student_mean.unsqueeze(2)).pow(2)).sum(dim=2)
        per_anchor_var = F.smooth_l1_loss(student_var, teacher_var, reduction="none").mean(dim=1)

        teacher_entropy = -(teacher_prob.clamp_min(1e-9) * teacher_prob.clamp_min(1e-9).log()).sum(dim=2)
        student_entropy = -(student_prob.clamp_min(1e-9) * student_prob.clamp_min(1e-9).log()).sum(dim=2)
        per_anchor_entropy = F.smooth_l1_loss(student_entropy, teacher_entropy, reduction="none").mean(dim=1)

        tail_terms = []
        for threshold in tail_thresholds:
            teacher_tail_mask = (teacher_centers >= threshold).to(teacher_prob.dtype).view(1, 1, 16, 1)
            student_tail_mask = (student_centers >= threshold).to(student_prob.dtype).view(1, 1, args.regmax, 1)
            teacher_tail = (teacher_prob * teacher_tail_mask).sum(dim=2)
            student_tail = (student_prob * student_tail_mask).sum(dim=2)
            tail_terms.append(F.smooth_l1_loss(student_tail, teacher_tail, reduction="none").mean(dim=1))
        per_anchor_tail = torch.stack(tail_terms, dim=0).mean(dim=0) if tail_terms else per_anchor_var.new_zeros(per_anchor_var.shape)

        teacher_cls = teacher_level[:, 64:144].reshape(b, 80, n)
        mask = foreground_mask(teacher_cls, args.topk, args.fg_thr)
        var_losses.append(masked_mean(per_anchor_var, mask))
        entropy_losses.append(masked_mean(per_anchor_entropy, mask))
        tail_losses.append(masked_mean(per_anchor_tail, mask))

    return (
        sum(var_losses) / max(len(var_losses), 1) if var_losses else zero,
        sum(entropy_losses) / max(len(entropy_losses), 1) if entropy_losses else zero,
        sum(tail_losses) / max(len(tail_losses), 1) if tail_losses else zero,
    )


def distill_one_batch(teacher: Any, student: Any, images: Any, args: argparse.Namespace, layers: Sequence[int]) -> Tuple[Any, Dict[str, float]]:
    import torch

    with torch.no_grad():
        with feature_capture(teacher, layers) as teacher_feats:
            teacher_pred, teacher_levels = forward_raw(teacher, images)
            teacher_feats = {k: v.detach() if torch.is_tensor(v) else v for k, v in teacher_feats.items()}
    with feature_capture(student, layers) as student_feats:
        student_pred, student_levels = forward_raw(student, images)
        student_feats = dict(student_feats)

    loss_dfl_kl, loss_dfl_exp, loss_raw_cls_kl = raw_level_losses(teacher_levels, student_levels, args)
    loss_dfl_var, loss_dfl_entropy, loss_dfl_tail = dfl_shape_losses(teacher_levels, student_levels, args)
    zero = loss_dfl_kl.new_tensor(0.0)
    loss_box_l1, loss_box_ciou, loss_match_cls, loss_quality_cls, loss_hard_l1, loss_unmatched, match_stats = matched_losses(
        teacher_pred, student_pred, args, zero
    )
    loss_feature = feature_loss(teacher_feats, student_feats).to(loss_dfl_kl.device)
    current_epoch = int(getattr(args, "current_epoch", 0) or 0)
    shape_warmup_epochs = int(getattr(args, "dfl_shape_warmup_epochs", 0) or 0)
    entropy_tail_scale = 0.0 if current_epoch > 0 and current_epoch <= shape_warmup_epochs else 1.0
    total = (
        args.alpha_dfl_kl * loss_dfl_kl
        + args.alpha_dfl_exp * loss_dfl_exp
        + args.alpha_dfl_var * loss_dfl_var
        + entropy_tail_scale * args.alpha_dfl_entropy * loss_dfl_entropy
        + entropy_tail_scale * args.alpha_dfl_tail * loss_dfl_tail
        + args.alpha_raw_cls_kl * loss_raw_cls_kl
        + args.alpha_match_box_l1 * loss_box_l1
        + args.alpha_match_box_ciou * loss_box_ciou
        + args.alpha_match_cls * loss_match_cls
        + args.alpha_quality_cls * loss_quality_cls
        + args.alpha_hard_box_l1 * loss_hard_l1
        + args.alpha_unmatched_suppress * loss_unmatched
        + args.alpha_feature * loss_feature
    )
    parts = {
        "loss": float(total.detach().item()),
        "loss_dfl_kl": float(loss_dfl_kl.detach().item()),
        "loss_dfl_exp": float(loss_dfl_exp.detach().item()),
        "loss_dfl_var": float(loss_dfl_var.detach().item()),
        "loss_dfl_entropy": float(loss_dfl_entropy.detach().item()),
        "loss_dfl_tail": float(loss_dfl_tail.detach().item()),
        "dfl_entropy_tail_scale": float(entropy_tail_scale),
        "loss_raw_cls_kl": float(loss_raw_cls_kl.detach().item()),
        "loss_match_box_l1": float(loss_box_l1.detach().item()),
        "loss_match_box_ciou": float(loss_box_ciou.detach().item()),
        "loss_match_cls": float(loss_match_cls.detach().item()),
        "loss_quality_cls": float(loss_quality_cls.detach().item()),
        "loss_hard_box_l1": float(loss_hard_l1.detach().item()),
        "loss_unmatched_suppress": float(loss_unmatched.detach().item()),
        "loss_feature": float(loss_feature.detach().item()),
    }
    parts.update(match_stats)
    return total, parts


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
        "# D3 Decode-Aware KD v3 Matched-Box Distillation",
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
        "## Matched-Box Settings",
        "",
        f"- Teacher score threshold: `{report['args']['teacher_score_thr']}`",
        f"- Teacher top-k / student top-k: `{report['args']['teacher_topk']}` / `{report['args']['student_topk']}`",
        f"- Teacher NMS IoU: `{report['args']['teacher_nms_iou']}`",
        f"- Match IoU threshold: `{report['args']['match_iou_thr']}`",
        f"- Hard match IoU threshold: `{report['args']['hard_match_iou_thr']}`",
        f"- Quality gamma: `{report['args']['quality_gamma']}`",
        "",
        "## Loss Terms",
        "",
        f"- DFL KL / expected distance / raw cls KL: `{report['args']['alpha_dfl_kl']}` / `{report['args']['alpha_dfl_exp']}` / `{report['args']['alpha_raw_cls_kl']}`",
        f"- DFL variance / entropy / tail: `{report['args'].get('alpha_dfl_var', 0.0)}` / `{report['args'].get('alpha_dfl_entropy', 0.0)}` / `{report['args'].get('alpha_dfl_tail', 0.0)}`",
        f"- DFL tail thresholds / shape warmup epochs: `{report['args'].get('dfl_tail_thresholds', '')}` / `{report['args'].get('dfl_shape_warmup_epochs', 0)}`",
        f"- Matched box L1 / CIoU: `{report['args']['alpha_match_box_l1']}` / `{report['args']['alpha_match_box_ciou']}`",
        f"- Matched cls / quality cls: `{report['args']['alpha_match_cls']}` / `{report['args']['alpha_quality_cls']}`",
        f"- Hard box L1 / unmatched suppression: `{report['args']['alpha_hard_box_l1']}` / `{report['args']['alpha_unmatched_suppress']}`",
        f"- Feature distill: `{report['args']['alpha_feature']}` on layers `{report['args']['feature_layers']}`",
        "",
        "## Artifacts",
        "",
        f"- Init checkpoint: `{report.get('init_pt', '')}`",
        f"- Best distill checkpoint: `{row.get('best_pt', '')}`",
        f"- Last distill checkpoint: `{row.get('last_pt', '')}`",
        f"- Finetuned checkpoint: `{row.get('finetuned_pt', '')}`",
    ]
    if report.get("epochs"):
        lines.extend(["", "## Epoch Summary", "", "| Epoch | Loss | Matched | Match IoU | DFL Var | DFL Tail | Box CIoU | Raw cls KL | Steps |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for item in report["epochs"]:
            lines.append(
                f"| {item.get('epoch', 0)} | {item.get('loss', 0.0):.6f} | {item.get('matched_count', 0.0):.2f} | "
                f"{item.get('matched_iou_mean', 0.0):.4f} | {item.get('loss_dfl_var', 0.0):.6f} | "
                f"{item.get('loss_dfl_tail', 0.0):.6f} | {item.get('loss_match_box_ciou', 0.0):.6f} | "
                f"{item.get('loss_raw_cls_kl', 0.0):.6f} | {item.get('steps', 0)} |"
            )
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
    name = args.name or f"d3_kdv3_regmax{args.regmax}_rp{args.rp_range:g}_img{args.imgsz}"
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

        if args.student_init.strip():
            student_init = ensure_weights(Path(args.student_init))
            student = YOLO(str(student_init))
            transfer = {
                "source": "student_init",
                "student_init": str(student_init),
                "matched_tensors": "",
                "dfl_resampled_tensors": "",
                "partial_sliced_tensors": "",
                "skipped_tensors": "",
                "loaded_params": "",
                "total_params": "",
                "loaded_param_ratio": "",
                "skipped": [],
            }
        else:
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
            if args.distill_epochs <= 0:
                best_loss = 0.0
                last_loss = 0.0
                save_model(student, best_pt)
                save_model(student, last_pt)
            for epoch in range(1, args.distill_epochs + 1):
                args.current_epoch = epoch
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

