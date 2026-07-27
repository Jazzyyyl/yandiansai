from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.d3_distill_rpdfl import partial_slice, resample_dfl_axis  # noqa: E402
from src.training.d3_regmax_train import ensure_weights, make_variant_yaml, model_state_dict  # noqa: E402


PROFILE_MAP = {
    "global16": (16, 16, 16),
    "global12": (12, 12, 12),
    "pl_a": (16, 12, 8),
    "pl_a_conservative_16_12_8": (16, 12, 8),
    "pl_b": (16, 14, 10),
    "pl_b_accuracy_16_14_10": (16, 14, 10),
    "pl_c": (14, 12, 8),
    "pl_c_balanced_14_12_8": (14, 12, 8),
    "pl_d": (12, 10, 8),
    "pl_d_speed_12_10_8": (12, 10, 8),
    "pl_e": (16, 10, 8),
    "pl_e_p3safe_16_10_8": (16, 10, 8),
    "pl_f": (12, 12, 8),
    "pl_f_tail_12_12_8": (12, 12, 8),
    "pl_g": (12, 12, 10),
    "pl_g_p5safe_12_12_10": (12, 12, 10),
    "pl_h": (12, 10, 10),
    "pl_h_midtail_12_10_10": (12, 10, 10),
    "pl_i": (12, 12, 12),
    "pl_i_all12_12_12": (12, 12, 12),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-probe per-level RegMax Detect variants")
    parser.add_argument("--profile", default="pl_c", help="Known profile name or p3,p4,p5")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--weights", default="models/raw/yolo11n.pt")
    parser.add_argument("--rp-range", type=float, default=15.0)
    parser.add_argument("--arch-dir", default="models/arch/d3")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json", default="")
    parser.add_argument("--csv", default="results/raw_csv/d3_per_level_regmax_probe.csv")
    parser.add_argument("--md", default="")
    return parser.parse_args()


def parse_regmaxes(raw: str) -> Tuple[int, int, int]:
    key = raw.strip().lower()
    if key in PROFILE_MAP:
        return PROFILE_MAP[key]
    values = [int(x) for x in key.replace("/", ",").replace(":", ",").split(",") if x.strip()]
    if len(values) != 3:
        raise ValueError(f"--profile must be a known profile or p3,p4,p5, got {raw!r}")
    return values[0], values[1], values[2]


def profile_name(raw: str, regmaxes: Sequence[int]) -> str:
    safe = raw.strip().lower().replace("/", "_").replace(",", "_").replace(":", "_")
    if safe and safe not in {"custom", ""}:
        return safe
    return f"pl_{regmaxes[0]}_{regmaxes[1]}_{regmaxes[2]}"


def torch_device_name(device: str) -> str:
    raw = str(device).strip()
    if raw.isdigit():
        return f"cuda:{raw}"
    if "," in raw and raw.split(",", 1)[0].isdigit():
        return f"cuda:{raw.split(',', 1)[0]}"
    return raw


def parse_perlevel_rp_ranges(raw: str | Sequence[float] | None, regmaxes: Sequence[int], fallback: float) -> List[float]:
    if isinstance(raw, str):
        values = [float(x) for x in raw.replace("/", ",").replace(":", ",").split(",") if x.strip()]
    elif raw is None:
        values = []
    else:
        values = [float(x) for x in raw]
    if not values:
        return [float(fallback)] * len(regmaxes)
    if len(values) != len(regmaxes):
        raise ValueError(f"per-level RP ranges length {len(values)} != detection levels {len(regmaxes)}")
    return values


def centers_for_regmax(regmax: int, rp_range: float):
    import torch

    if rp_range > 0:
        return torch.linspace(0.0, float(rp_range), int(regmax), dtype=torch.float)
    return torch.arange(int(regmax), dtype=torch.float)


def _level_index_from_param_key(key: str) -> int | None:
    parts = key.split(".")
    for idx, part in enumerate(parts[:-1]):
        if part == "cv2" and idx + 1 < len(parts):
            try:
                return int(parts[idx + 1])
            except ValueError:
                return None
    return None


def set_per_level_env(regmaxes: Sequence[int], rp_range: float, perlevel_rp_ranges: str | Sequence[float] | None = None) -> None:
    ranges = parse_perlevel_rp_ranges(perlevel_rp_ranges, regmaxes, rp_range)
    os.environ["YOLO_DFL_REG_MAXES"] = ",".join(str(int(x)) for x in regmaxes)
    os.environ["YOLO_DFL_REG_MAX"] = str(max(int(x) for x in regmaxes))
    if rp_range > 0:
        os.environ["YOLO_DFL_RP_RANGE"] = str(float(rp_range))
    else:
        os.environ.pop("YOLO_DFL_RP_RANGE", None)
    os.environ["YOLO_DFL_PERLEVEL_RP_RANGES"] = ",".join(str(float(x)) for x in ranges)
    os.environ.pop("YOLO_DFL_CENTERS", None)


def install_per_level_detect_patch(regmaxes: Sequence[int]) -> None:
    import copy
    import math

    import torch
    from torch import nn
    from ultralytics.nn.modules.block import Conv, DFL, DWConv
    from ultralytics.nn.modules.head import Detect, make_anchors

    regs = [int(x) for x in regmaxes]
    original_forward = getattr(Detect, "_d3_plregmax_original_forward", Detect.forward)
    original_inference = getattr(Detect, "_d3_plregmax_original_inference", Detect._inference)
    if not hasattr(Detect, "_d3_plregmax_original_forward"):
        Detect._d3_plregmax_original_forward = Detect.forward
        Detect._d3_plregmax_original_inference = Detect._inference

    def __init__(self, nc=80, ch=()):
        super(Detect, self).__init__()
        self.nc = nc
        self.nl = len(ch)
        raw = os.environ.get("YOLO_DFL_REG_MAXES", "").strip()
        if raw:
            local_regs = [int(x) for x in raw.replace("/", ",").split(",") if x.strip()]
        else:
            local_regs = list(regs)
        if len(local_regs) != self.nl:
            raise ValueError(f"YOLO_DFL_REG_MAXES length {len(local_regs)} != detection levels {self.nl}")
        self.regmaxes = local_regs
        self.reg_max = max(local_regs)
        self.no_list = [self.nc + 4 * r for r in self.regmaxes]
        self.no = max(self.no_list)
        self.stride = torch.zeros(self.nl)
        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100))
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * r, 1))
            for x, r in zip(ch, self.regmaxes)
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                nn.Conv2d(c3, self.nc, 1),
            )
            for x in ch
        )
        self.dfls = nn.ModuleList(DFL(r) if r > 1 else nn.Identity() for r in self.regmaxes)
        rp_raw = os.environ.get("YOLO_DFL_PERLEVEL_RP_RANGES", "").strip()
        rp_ranges = parse_perlevel_rp_ranges(rp_raw, self.regmaxes, float(os.environ.get("YOLO_DFL_RP_RANGE", "0") or 0))
        for dfl, regmax, level_range in zip(self.dfls, self.regmaxes, rp_ranges):
            if regmax > 1 and hasattr(dfl, "conv"):
                centers = centers_for_regmax(regmax, level_range).to(dfl.conv.weight.data.device, dfl.conv.weight.data.dtype)
                dfl.conv.weight.data[:] = centers.view(1, int(regmax), 1, 1)
        self.d3_perlevel_rp_ranges = rp_ranges
        self.dfl = self.dfls[0]
        if self.end2end:
            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_cv3 = copy.deepcopy(self.cv3)

    def forward(self, x):
        if not hasattr(self, "regmaxes"):
            return original_forward(self, x)
        if self.end2end:
            raise NotImplementedError("D3 per-level RegMax prototype does not support end2end Detect yet")
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)
        if self.training:
            return x
        y = self._inference(x)
        return y if self.export else (y, x)

    def _inference(self, x):
        if not hasattr(self, "regmaxes"):
            return original_inference(self, x)
        shape = x[0].shape
        views = [xi.view(shape[0], self.no_list[i], -1) for i, xi in enumerate(x)]
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (v.transpose(0, 1) for v in make_anchors(x, self.stride, 0.5))
            self.shape = shape

        boxes = []
        classes = []
        start = 0
        for i, xi in enumerate(views):
            n = xi.shape[2]
            regmax = self.regmaxes[i]
            box, cls = xi.split((regmax * 4, self.nc), 1)
            anchor_i = self.anchors[:, start : start + n].unsqueeze(0)
            stride_i = self.strides[:, start : start + n]
            boxes.append(self.decode_bboxes(self.dfls[i](box), anchor_i) * stride_i)
            classes.append(cls.sigmoid())
            start += n
        return torch.cat((torch.cat(boxes, 2), torch.cat(classes, 2)), 1)

    def bias_init(self):
        m = self
        for a, b, s in zip(m.cv2, m.cv3, m.stride):
            a[-1].bias.data[:] = 1.0
            b[-1].bias.data[: m.nc] = math.log(5 / m.nc / (640 / s) ** 2)

    Detect.__init__ = __init__
    Detect.forward = forward
    Detect._inference = _inference
    Detect.bias_init = bias_init


def install_per_level_loss_patch(regmaxes: Sequence[int], rp_range: float, perlevel_rp_ranges: str | Sequence[float] | None = None) -> None:
    import torch
    from ultralytics.utils.loss import DFLoss, bbox2dist, bbox_iou, dist2bbox, make_anchors, v8DetectionLoss

    regs = [int(x) for x in regmaxes]
    ranges = parse_perlevel_rp_ranges(perlevel_rp_ranges, regs, rp_range)
    original_init = getattr(v8DetectionLoss, "_d3_plregmax_original_init", v8DetectionLoss.__init__)
    original_call = getattr(v8DetectionLoss, "_d3_plregmax_original_call", v8DetectionLoss.__call__)
    if not hasattr(v8DetectionLoss, "_d3_plregmax_original_init"):
        v8DetectionLoss._d3_plregmax_original_init = v8DetectionLoss.__init__
        v8DetectionLoss._d3_plregmax_original_call = v8DetectionLoss.__call__

    def __init__(self, model, tal_topk=10):
        original_init(self, model, tal_topk)
        m = model.model[-1]
        if hasattr(m, "regmaxes"):
            self.regmaxes = [int(x) for x in m.regmaxes]
            self.no_list = [self.nc + 4 * r for r in self.regmaxes]
            self.rp_ranges = parse_perlevel_rp_ranges(getattr(m, "d3_perlevel_rp_ranges", ranges), self.regmaxes, rp_range)
            self.projs = [
                centers_for_regmax(r, self.rp_ranges[idx]).to(self.device)
                for idx, r in enumerate(self.regmaxes)
            ]
            self.dfl_losses = [DFLoss(r).to(self.device) if r > 1 else None for r in self.regmaxes]

    def decode_one(self, anchor_points, pred_dist, level_idx: int):
        regmax = self.regmaxes[level_idx]
        if regmax > 1:
            b, a, c = pred_dist.shape
            proj = self.projs[level_idx].type(pred_dist.dtype)
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(proj)
        return dist2bbox(pred_dist, anchor_points, xywh=False)

    def dfl_target(self, anchor_points, target_bboxes, level_idx: int):
        regmax = self.regmaxes[level_idx]
        if regmax <= 1:
            return None
        raw_range = float(self.rp_ranges[level_idx])
        if raw_range > 0:
            return bbox2dist(anchor_points, target_bboxes, raw_range) * ((regmax - 1) / raw_range)
        return bbox2dist(anchor_points, target_bboxes, regmax - 1)

    def __call__(self, preds, batch):
        if not hasattr(self, "regmaxes"):
            return original_call(self, preds, batch)

        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats = preds[1] if isinstance(preds, tuple) else preds
        batch_size = feats[0].shape[0]
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        pred_distri_levels = []
        pred_scores_levels = []
        pred_bboxes_levels = []
        start = 0
        for idx, feat in enumerate(feats):
            view = feat.view(batch_size, self.no_list[idx], -1)
            regmax = self.regmaxes[idx]
            pred_dist_i, pred_score_i = view.split((regmax * 4, self.nc), 1)
            pred_dist_i = pred_dist_i.permute(0, 2, 1).contiguous()
            pred_score_i = pred_score_i.permute(0, 2, 1).contiguous()
            n = pred_dist_i.shape[1]
            anchors_i = anchor_points[start : start + n]
            pred_bbox_i = decode_one(self, anchors_i, pred_dist_i, idx)
            pred_distri_levels.append(pred_dist_i)
            pred_scores_levels.append(pred_score_i)
            pred_bboxes_levels.append(pred_bbox_i)
            start += n

        pred_scores = torch.cat(pred_scores_levels, 1)
        pred_bboxes = torch.cat(pred_bboxes_levels, 1)
        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        target_scores_sum = max(target_scores.sum(), 1)
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum

        if fg_mask.sum():
            target_bboxes = target_bboxes / stride_tensor
            weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
            iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
            loss[0] = ((1.0 - iou) * weight).sum() / target_scores_sum

            dfl_total = pred_scores.new_tensor(0.0)
            start = 0
            for idx, pred_dist_i in enumerate(pred_distri_levels):
                n = pred_dist_i.shape[1]
                fg_i = fg_mask[:, start : start + n]
                dfl_loss = self.dfl_losses[idx]
                if dfl_loss is not None and fg_i.sum():
                    anchors_i = anchor_points[start : start + n]
                    target_i = dfl_target(self, anchors_i, target_bboxes[:, start : start + n], idx)
                    weight_i = target_scores.sum(-1)[:, start : start + n][fg_i].unsqueeze(-1)
                    loss_i = dfl_loss(pred_dist_i[fg_i].view(-1, self.regmaxes[idx]), target_i[fg_i]) * weight_i
                    dfl_total = dfl_total + loss_i.sum()
                start += n
            loss[2] = dfl_total / target_scores_sum

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return loss.sum() * batch_size, loss.detach()

    v8DetectionLoss.__init__ = __init__
    v8DetectionLoss.__call__ = __call__


def load_per_level_weights(
    model: Any,
    weights: Path,
    regmaxes: Sequence[int],
    rp_range: float,
    perlevel_rp_ranges: str | Sequence[float] | None = None,
) -> Dict[str, Any]:
    import torch
    from ultralytics import YOLO

    old_regmaxes = os.environ.pop("YOLO_DFL_REG_MAXES", None)
    os.environ["YOLO_DFL_REG_MAX"] = "16"
    os.environ.pop("YOLO_DFL_RP_RANGE", None)
    source = YOLO(str(weights))
    if old_regmaxes is not None:
        os.environ["YOLO_DFL_REG_MAXES"] = old_regmaxes
    os.environ["YOLO_DFL_REG_MAX"] = str(max(int(x) for x in regmaxes))
    if rp_range > 0:
        os.environ["YOLO_DFL_RP_RANGE"] = str(float(rp_range))
    rp_ranges = parse_perlevel_rp_ranges(perlevel_rp_ranges, regmaxes, rp_range)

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
        elif src.ndim >= 1 and dst.ndim >= 1 and src.shape[0] == 64 and dst.shape[0] % 4 == 0 and src.shape[1:] == dst.shape[1:]:
            dst_regmax = int(dst.shape[0] // 4)
            if dst_regmax in set(int(x) for x in regmaxes):
                level_idx = _level_index_from_param_key(key)
                level_range = rp_ranges[level_idx] if level_idx is not None and level_idx < len(rp_ranges) else float(rp_range)
                loaded[key] = resample_dfl_axis(src, 16, dst_regmax, level_range, "").to(dst.device, dst.dtype)
                dfl_resampled += 1
                loaded_params += int(dst.numel())
            else:
                skipped.append({"name": key, "source_shape": list(src.shape), "target_shape": list(dst.shape)})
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
        "weights": str(weights),
        "matched_tensors": matched,
        "dfl_resampled_tensors": dfl_resampled,
        "partial_sliced_tensors": sliced,
        "skipped_tensors": len(skipped),
        "loaded_params": loaded_params,
        "total_params": total_params,
        "loaded_param_ratio": loaded_params / total_params if total_params else 0.0,
        "skipped": skipped[:50],
    }


def append_csv(path: Path, row: Dict[str, Any]) -> None:
    fields = [
        "timestamp",
        "profile",
        "regmaxes",
        "imgsz",
        "rp_range",
        "status",
        "decoded_shape",
        "level_shapes",
        "loaded_param_ratio",
        "matched_tensors",
        "dfl_resampled_tensors",
        "partial_sliced_tensors",
        "skipped_tensors",
        "elapsed_sec",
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
        "# D3 Per-Level RegMax Probe",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Profile: `{row['profile']}`",
        f"- RegMaxes P3/P4/P5: `{row['regmaxes']}`",
        f"- ImgSz: `{row['imgsz']}`",
        f"- RP range: `{row['rp_range']}`",
        f"- Status: `{row['status']}`",
        "",
        "## Forward Smoke",
        "",
        f"- Decoded output shape: `{row.get('decoded_shape', '')}`",
        f"- Level output shapes: `{row.get('level_shapes', '')}`",
        "",
        "## Weight Transfer",
        "",
        f"- Matched tensors: `{transfer.get('matched_tensors', 0)}`",
        f"- DFL-resampled tensors: `{transfer.get('dfl_resampled_tensors', 0)}`",
        f"- Partial-sliced tensors: `{transfer.get('partial_sliced_tensors', 0)}`",
        f"- Skipped tensors: `{transfer.get('skipped_tensors', 0)}`",
        f"- Loaded parameter ratio: `{transfer.get('loaded_param_ratio', 0.0):.4f}`",
    ]
    if row.get("error"):
        lines.extend(["", "## Error", "", f"```text\n{row['error']}\n```"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    regs = parse_regmaxes(args.profile)
    name = profile_name(args.profile, regs)
    out_json = Path(args.json or f"results/json/d3_per_level_regmax_probe_{name}_img{args.imgsz}.json")
    out_md = Path(args.md or f"docs/report/d3_per_level_regmax_probe_{name}_img{args.imgsz}.md")
    row: Dict[str, Any] = {
        "timestamp": time.strftime("%F %T"),
        "profile": name,
        "regmaxes": "/".join(str(x) for x in regs),
        "imgsz": args.imgsz,
        "rp_range": args.rp_range,
        "status": "pending",
        "decoded_shape": "",
        "level_shapes": "",
        "loaded_param_ratio": 0.0,
        "matched_tensors": 0,
        "dfl_resampled_tensors": 0,
        "partial_sliced_tensors": 0,
        "skipped_tensors": 0,
        "elapsed_sec": 0.0,
        "error": "",
    }
    report: Dict[str, Any] = {"timestamp": row["timestamp"], "args": vars(args), "row": row, "transfer": {}}
    try:
        import torch
        from ultralytics import YOLO

        set_per_level_env(regs, args.rp_range)
        install_per_level_detect_patch(regs)
        weights = ensure_weights(Path(args.weights))
        yaml_path = make_variant_yaml(max(regs), Path(args.arch_dir))
        model = YOLO(str(yaml_path))
        transfer = load_per_level_weights(model, weights, regs, args.rp_range)
        report["transfer"] = transfer

        device = torch_device_name(args.device)
        model.model.to(device)
        model.model.eval()
        dummy = torch.zeros(1, 3, args.imgsz, args.imgsz, device=device)
        with torch.no_grad():
            decoded, levels = model.model(dummy)
        row["decoded_shape"] = "x".join(str(x) for x in decoded.shape)
        row["level_shapes"] = ";".join("x".join(str(x) for x in level.shape) for level in levels)
        row["loaded_param_ratio"] = transfer.get("loaded_param_ratio", 0.0)
        row["matched_tensors"] = transfer.get("matched_tensors", 0)
        row["dfl_resampled_tensors"] = transfer.get("dfl_resampled_tensors", 0)
        row["partial_sliced_tensors"] = transfer.get("partial_sliced_tensors", 0)
        row["skipped_tensors"] = transfer.get("skipped_tensors", 0)
        row["status"] = "passed"
    except Exception as exc:
        row["status"] = "failed"
        row["error"] = repr(exc)
    row["elapsed_sec"] = time.perf_counter() - started

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    append_csv(Path(args.csv), row)
    write_md(out_md, report)
    print(json.dumps({"status": row["status"], "json": str(out_json), "md": str(out_md)}, ensure_ascii=False, indent=2))
    if row["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

