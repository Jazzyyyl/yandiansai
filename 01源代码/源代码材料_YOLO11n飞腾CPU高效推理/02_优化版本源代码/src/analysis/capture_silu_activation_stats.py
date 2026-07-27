from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import yaml
import cv2
from ultralytics import YOLO


PERCENTILES = [0.1, 1.0, 5.0, 50.0, 95.0, 99.0, 99.9]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture YOLO Conv-BN outputs that feed SiLU activations for FastSiLU design.")
    parser.add_argument("--model", default="models/raw/yolo11n.pt")
    parser.add_argument("--data", default="datasets/coco2017/coco_val2017_500.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--sample-per-forward", type=int, default=2048)
    parser.add_argument("--max-samples-per-module", type=int, default=50000)
    parser.add_argument("--samples-npz", default="results/npy/silu_activation_samples_yolo11n_subset64.npz")
    parser.add_argument("--json", default="results/json/silu_activation_stats_yolo11n_subset64.json")
    parser.add_argument("--csv", default="results/raw_csv/silu_activation_stats_yolo11n_subset64.csv")
    parser.add_argument("--md", default="docs/report/fastsilu_activation_distribution.md")
    return parser.parse_args()


def resolve_path(base: Path, raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else base / p


def read_images(data_yaml: Path, limit: int) -> List[str]:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base = Path(data.get("path", data_yaml.parent))
    val = resolve_path(base, str(data["val"]))
    if val.suffix.lower() == ".txt":
        images = [line.strip() for line in val.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif val.is_dir():
        images = [str(p) for ext in ("*.jpg", "*.jpeg", "*.png") for p in sorted(val.glob(ext))]
    else:
        images = [str(val)]
    resolved = [str(resolve_path(base, item)) if not Path(item).is_absolute() else item for item in images]
    return resolved[:limit] if limit > 0 else resolved


def load_letterbox(path: str, imgsz: int) -> torch.Tensor:
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(path)
    h, w = image.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = imgsz - new_w
    pad_h = imgsz - new_h
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    tensor = torch.from_numpy(chw).float().unsqueeze(0) / 255.0
    return tensor


class ModuleStats:
    def __init__(self, order: int, name: str) -> None:
        self.order = order
        self.name = name
        self.sample_key = f"m{order:03d}"
        self.count = 0
        self.sum = 0.0
        self.sumsq = 0.0
        self.min = float("inf")
        self.max = float("-inf")
        self.samples: List[np.ndarray] = []
        self.sample_count = 0

    def update(self, tensor: torch.Tensor, sample_per_forward: int, max_samples: int) -> None:
        x = tensor.detach().float().flatten()
        if x.numel() == 0:
            return
        self.count += int(x.numel())
        self.sum += float(x.sum().item())
        self.sumsq += float((x * x).sum().item())
        self.min = min(self.min, float(x.min().item()))
        self.max = max(self.max, float(x.max().item()))
        if self.sample_count >= max_samples:
            return
        n = int(x.numel())
        take = min(sample_per_forward, max_samples - self.sample_count, n)
        if take <= 0:
            return
        step = max(1, n // take)
        sample = x[::step][:take].cpu().numpy().astype(np.float32, copy=False)
        self.samples.append(sample)
        self.sample_count += int(sample.size)

    def finalize(self) -> Dict[str, Any]:
        mean = self.sum / self.count if self.count else 0.0
        var = max(0.0, self.sumsq / self.count - mean * mean) if self.count else 0.0
        if self.samples:
            sample = np.concatenate(self.samples)
            pct = np.percentile(sample, PERCENTILES)
        else:
            sample = np.array([], dtype=np.float32)
            pct = np.zeros(len(PERCENTILES), dtype=np.float64)
        row: Dict[str, Any] = {
            "order": self.order,
            "name": self.name,
            "sample_key": self.sample_key,
            "count": self.count,
            "sample_count": int(sample.size),
            "mean": mean,
            "std": math.sqrt(var),
            "min": 0.0 if self.min == float("inf") else self.min,
            "max": 0.0 if self.max == float("-inf") else self.max,
        }
        for p, value in zip(PERCENTILES, pct):
            key = f"p{str(p).replace('.', '_')}"
            row[key] = float(value)
        return row

    def sample_array(self) -> np.ndarray:
        if not self.samples:
            return np.array([], dtype=np.float32)
        return np.concatenate(self.samples).astype(np.float32, copy=False)


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["order", "name", "count", "sample_count", "mean", "std", "min", "p0_1", "p1_0", "p5_0", "p50_0", "p95_0", "p99_0", "p99_9", "max"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_count = sum(int(r["count"]) for r in rows)
    total_sum = sum(float(r["mean"]) * int(r["count"]) for r in rows)
    mean = total_sum / total_count if total_count else 0.0
    total_sumsq = sum((float(r["std"]) ** 2 + float(r["mean"]) ** 2) * int(r["count"]) for r in rows)
    var = max(0.0, total_sumsq / total_count - mean * mean) if total_count else 0.0
    weighted = {
        "count": total_count,
        "mean": mean,
        "std": math.sqrt(var),
        "min": min((float(r["min"]) for r in rows), default=0.0),
        "max": max((float(r["max"]) for r in rows), default=0.0),
    }
    for key in ["p0_1", "p1_0", "p5_0", "p50_0", "p95_0", "p99_0", "p99_9"]:
        weighted[key] = float(np.median([float(r[key]) for r in rows])) if rows else 0.0
    return weighted


def write_md(path: Path, payload: Dict[str, Any]) -> None:
    agg = payload["aggregate"]
    rows = payload["rows"]
    widest = sorted(rows, key=lambda r: abs(float(r["p99_9"]) - float(r["p0_1"])), reverse=True)[:12]
    lines = [
        "# FastSiLU Activation Distribution",
        "",
        f"Updated: {payload['timestamp']}",
        "",
        "## Scope",
        "",
        f"- Model: `{payload['model']}`",
        f"- Data: `{payload['data']}`",
        f"- Images sampled: `{payload['image_count']}`",
        f"- SiLU input sites captured: `{len(rows)}`",
        "- Statistics are collected from Conv-BN outputs that feed SiLU, because FastSiLU approximates `x * sigmoid(x)`.",
        "",
        "## Aggregate Readout",
        "",
        "| Count | Mean | Std | Min | P0.1 | P1 | P5 | P50 | P95 | P99 | P99.9 | Max |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {agg['count']} | {agg['mean']:.5f} | {agg['std']:.5f} | {agg['min']:.5f} | "
            f"{agg['p0_1']:.5f} | {agg['p1_0']:.5f} | {agg['p5_0']:.5f} | {agg['p50_0']:.5f} | "
            f"{agg['p95_0']:.5f} | {agg['p99_0']:.5f} | {agg['p99_9']:.5f} | {agg['max']:.5f} |"
        ),
        "",
        "## Widest Module Ranges",
        "",
        "| Order | Module | Count | P0.1 | P99.9 | Min | Max |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in widest:
        lines.append(
            f"| {row['order']} | `{row['name']}` | {row['count']} | {row['p0_1']:.5f} | "
            f"{row['p99_9']:.5f} | {row['min']:.5f} | {row['max']:.5f} |"
        )
    lines.extend(
        [
            "",
            "## Next Gate",
            "",
            "1. Build LUT/PWL FastSiLU candidates over the observed high-coverage activation interval.",
            "2. Compare approximation error on the sampled activation values before patching NCNN.",
            "3. Only patch NCNN if the activation-space error is lower than the HardSwish failure mode and the estimated operator cost is lower than exact Swish.",
            "",
            "## Evidence",
            "",
            f"- Raw JSON: `{payload['json_path']}`",
            f"- Samples NPZ: `{payload['samples_npz']}`",
            f"- CSV: `{payload['csv_path']}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    images = read_images(Path(args.data), args.limit)
    yolo = YOLO(args.model)
    net = yolo.model.cpu().eval()
    modules: List[tuple[str, torch.nn.Module]] = []
    for name, module in net.named_modules():
        act = getattr(module, "act", None)
        bn = getattr(module, "bn", None)
        if isinstance(act, torch.nn.SiLU) and isinstance(bn, torch.nn.Module):
            modules.append((name, bn))
    stats = {name: ModuleStats(i, name) for i, (name, _) in enumerate(modules)}
    hooks = []
    for name, module in modules:
        hooks.append(
            module.register_forward_hook(
                lambda mod, inputs, output, module_name=name: stats[module_name].update(
                    output, args.sample_per_forward, args.max_samples_per_module
                )
            )
        )
    try:
        for idx, image in enumerate(images):
            tensor = load_letterbox(image, args.imgsz)
            with torch.no_grad():
                net(tensor)
            if (idx + 1) % 10 == 0:
                print(f"processed {idx + 1}/{len(images)}", flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    rows = [stats[name].finalize() for name, _ in modules]
    samples_payload = {stats[name].sample_key: stats[name].sample_array() for name, _ in modules}
    samples_path = Path(args.samples_npz)
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(samples_path, **samples_payload)
    payload = {
        "timestamp": time.strftime("%F %T"),
        "model": args.model,
        "data": args.data,
        "imgsz": args.imgsz,
        "image_count": len(images),
        "silu_input_sites": len(rows),
        "aggregate": aggregate(rows),
        "rows": rows,
        "json_path": args.json,
        "csv_path": args.csv,
        "samples_npz": args.samples_npz,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), payload)
    print(f"silu activation json: {args.json}")
    print(f"silu activation csv: {args.csv}")
    print(f"silu activation md: {args.md}")


if __name__ == "__main__":
    main()

