from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def torch_device_name(device: str | int) -> str:
    raw = str(device).strip()
    if raw.isdigit():
        return f"cuda:{raw}"
    if "," in raw and raw.split(",", 1)[0].isdigit():
        return f"cuda:{raw.split(',', 1)[0]}"
    return raw


def load_yaml(path: Path) -> Dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_data_root(data_yaml: Path, data: Dict[str, Any]) -> Path:
    root = Path(str(data.get("path", data_yaml.parent))).expanduser()
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    return root


def resolve_split(data_yaml: Path, split: str) -> List[Path]:
    data = load_yaml(data_yaml)
    root = resolve_data_root(data_yaml, data)
    raw = data.get(split)
    if not raw:
        raise ValueError(f"split {split!r} missing in {data_yaml}")
    split_path = Path(str(raw)).expanduser()
    if not split_path.is_absolute():
        split_path = (root / split_path).resolve()
    if split_path.suffix.lower() == ".txt":
        paths: List[Path] = []
        for line in split_path.read_text(encoding="utf-8").splitlines():
            item = line.strip()
            if not item:
                continue
            path = Path(item).expanduser()
            if not path.is_absolute():
                path = (root / path).resolve()
            paths.append(path)
        return paths
    if split_path.is_dir():
        return sorted(p for p in split_path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    raise FileNotFoundError(split_path)


def select_images(paths: Sequence[Path], limit: int) -> List[Path]:
    selected = [Path(p) for p in paths if Path(p).exists()]
    return selected[: limit or None]


def make_dfl_centers(regmax: int, rp_range: float = 0.0):
    import torch

    centers_raw = os.environ.get("YOLO_DFL_CENTERS", "").strip()
    if rp_range and rp_range > 0 and centers_raw:
        values = [float(x) for x in centers_raw.replace(",", " ").split() if x.strip()]
        if len(values) != int(regmax):
            raise ValueError(f"YOLO_DFL_CENTERS length {len(values)} != regmax {regmax}")
        return torch.tensor(values, dtype=torch.float32)
    if rp_range and rp_range > 0:
        return torch.linspace(0.0, float(rp_range), int(regmax))
    return torch.arange(int(regmax), dtype=torch.float32)


def letterbox_image(path: Path, imgsz: int):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        gain = min(imgsz / w, imgsz / h)
        nw, nh = int(round(w * gain)), int(round(h * gain))
        resized = im.resize((nw, nh), Image.BILINEAR)
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        left = (imgsz - nw) // 2
        top = (imgsz - nh) // 2
        canvas[top : top + nh, left : left + nw, :] = np.asarray(resized)
    return canvas, {"path": str(path), "orig_w": w, "orig_h": h, "gain": gain, "pad_x": left, "pad_y": top}


def image_batch(paths: Sequence[Path], imgsz: int, device: str):
    import numpy as np
    import torch

    arrays = []
    metas = []
    for path in paths:
        array, meta = letterbox_image(Path(path), imgsz)
        arrays.append(array.transpose(2, 0, 1))
        metas.append(meta)
    batch = torch.from_numpy(np.stack(arrays, axis=0)).float().div_(255.0).to(torch_device_name(device))
    return batch, metas


def load_yolo_model(weights: str | Path, device: str):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    model.model.to(torch_device_name(device))
    model.model.eval()
    return model


def unpack_forward_output(output: Any) -> Tuple[Any, List[Any]]:
    import torch

    decoded = None
    levels: List[Any] = []
    if torch.is_tensor(output):
        decoded = output
    elif isinstance(output, (list, tuple)):
        for item in output:
            if torch.is_tensor(item):
                if item.ndim == 3 and decoded is None:
                    decoded = item
                elif item.ndim == 4:
                    levels.append(item)
            elif isinstance(item, (list, tuple)):
                for sub in item:
                    if torch.is_tensor(sub) and sub.ndim == 4:
                        levels.append(sub)
    return decoded, levels


def forward_raw(yolo_model: Any, images: Any) -> Tuple[Any, List[Any]]:
    output = yolo_model.model(images)
    return unpack_forward_output(output)


def prediction_to_bcn(pred: Any):
    if pred is None:
        return None
    if pred.ndim != 3:
        raise ValueError(f"expected 3D prediction tensor, got shape={tuple(pred.shape)}")
    # Ultralytics Detect normally returns B,C,N. Some export paths may return B,N,C.
    if pred.shape[1] <= pred.shape[2]:
        return pred
    return pred.transpose(1, 2).contiguous()


def raw_level_expected_distance(level: Any, regmax: int, rp_range: float = 0.0):
    import torch

    b, c, h, w = level.shape
    needed = 4 * int(regmax)
    if c < needed:
        raise ValueError(f"level channel count {c} smaller than 4*regmax={needed}")
    logits = level[:, :needed].reshape(b, 4, int(regmax), h * w)
    prob = logits.softmax(dim=2)
    centers = make_dfl_centers(regmax, rp_range).to(level.device, level.dtype).view(1, 1, int(regmax), 1)
    return (prob * centers).sum(dim=2)


def matched_distance_errors(
    teacher_levels: Sequence[Any],
    student_levels: Sequence[Any],
    teacher_regmax: int,
    student_regmax: int,
    teacher_rp_range: float = 0.0,
    student_rp_range: float = 0.0,
) -> List[Any]:
    errors = []
    for teacher_level, student_level in zip(teacher_levels, student_levels):
        if teacher_level.shape[0] != student_level.shape[0] or teacher_level.shape[2:] != student_level.shape[2:]:
            continue
        teacher_dist = raw_level_expected_distance(teacher_level, teacher_regmax, teacher_rp_range)
        student_dist = raw_level_expected_distance(student_level, student_regmax, student_rp_range)
        errors.append((student_dist - teacher_dist).abs())
    return errors


def xywh_to_xyxy(boxes: Any):
    import torch

    x, y, w, h = boxes.unbind(dim=1)
    return torch.stack((x - w / 2, y - h / 2, x + w / 2, y + h / 2), dim=1)


def aligned_iou_xywh(a: Any, b: Any):
    axy = xywh_to_xyxy(a)
    bxy = xywh_to_xyxy(b)
    x1 = axy[:, 0].maximum(bxy[:, 0])
    y1 = axy[:, 1].maximum(bxy[:, 1])
    x2 = axy[:, 2].minimum(bxy[:, 2])
    y2 = axy[:, 3].minimum(bxy[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area_a = (axy[:, 2] - axy[:, 0]).clamp(min=0) * (axy[:, 3] - axy[:, 1]).clamp(min=0)
    area_b = (bxy[:, 2] - bxy[:, 0]).clamp(min=0) * (bxy[:, 3] - bxy[:, 1]).clamp(min=0)
    return inter / (area_a + area_b - inter + 1e-9)


def gather_topk_alignment(teacher_pred: Any, student_pred: Any, topk: int) -> Dict[str, Any]:
    import torch

    teacher = prediction_to_bcn(teacher_pred)
    student = prediction_to_bcn(student_pred)
    if teacher is None or student is None:
        return {}
    n = min(teacher.shape[2], student.shape[2])
    c = min(teacher.shape[1], student.shape[1])
    teacher = teacher[:, :c, :n]
    student = student[:, :c, :n]
    if c <= 4:
        return {}
    k = min(int(topk), n)
    teacher_scores, teacher_cls = teacher[:, 4:, :].max(dim=1)
    student_scores, student_cls = student[:, 4:, :].max(dim=1)
    top_idx = torch.topk(teacher_scores, k=k, dim=1).indices
    batch_indices = torch.arange(teacher.shape[0], device=teacher.device).view(-1, 1).expand_as(top_idx)
    flat_idx = top_idx.reshape(-1)
    flat_batch = batch_indices.reshape(-1)
    teacher_boxes = teacher[flat_batch, :4, flat_idx]
    student_boxes = student[flat_batch, :4, flat_idx]
    teacher_score_top = teacher_scores[flat_batch, flat_idx]
    student_score_top = student_scores[flat_batch, flat_idx]
    teacher_cls_top = teacher_cls[flat_batch, flat_idx]
    student_cls_top = student_cls[flat_batch, flat_idx]
    return {
        "box_l1": (student_boxes - teacher_boxes).abs().mean(dim=1),
        "box_iou": aligned_iou_xywh(student_boxes, teacher_boxes),
        "score_l1": (student_score_top - teacher_score_top).abs(),
        "class_agreement": (student_cls_top == teacher_cls_top).float(),
    }


class StatAccumulator:
    def __init__(self, sample_limit: int = 200000) -> None:
        self.count = 0
        self.total = 0.0
        self.max_value = 0.0
        self.samples: List[float] = []
        self.sample_limit = sample_limit

    def add_tensor(self, tensor: Any) -> None:
        import torch

        if tensor is None:
            return
        values = tensor.detach().float().flatten()
        values = values[torch.isfinite(values)]
        if values.numel() == 0:
            return
        self.count += int(values.numel())
        self.total += float(values.sum().item())
        self.max_value = max(self.max_value, float(values.max().item()))
        remaining = self.sample_limit - len(self.samples)
        if remaining > 0:
            take = values[:remaining].cpu().tolist()
            self.samples.extend(float(v) for v in take)

    def mean(self) -> float:
        return self.total / self.count if self.count else 0.0

    def percentile(self, pct: float) -> float:
        if not self.samples:
            return 0.0
        ordered = sorted(self.samples)
        k = (len(ordered) - 1) * pct
        lo = math.floor(k)
        hi = math.ceil(k)
        if lo == hi:
            return float(ordered[lo])
        return float(ordered[lo] * (hi - k) + ordered[hi] * (k - lo))

    def summary(self, prefix: str) -> Dict[str, Any]:
        return {
            f"{prefix}_count": self.count,
            f"{prefix}_mean": self.mean(),
            f"{prefix}_p50": self.percentile(0.50),
            f"{prefix}_p95": self.percentile(0.95),
            f"{prefix}_max": self.max_value,
        }


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

