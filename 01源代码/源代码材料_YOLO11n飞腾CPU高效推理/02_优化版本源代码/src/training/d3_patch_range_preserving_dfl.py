from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Patch Ultralytics DFL to support range-preserving bin centers")
    parser.add_argument("--json", default="results/json/d3_ultralytics_rpdfl_patch.json")
    parser.add_argument("--restore", action="store_true")
    return parser.parse_args()


def ultralytics_root() -> Path:
    spec = importlib.util.find_spec("ultralytics")
    if not spec or not spec.submodule_search_locations:
        raise ModuleNotFoundError("ultralytics")
    return Path(list(spec.submodule_search_locations)[0]).resolve()


def clear_pycache(path: Path) -> None:
    pycache = path.parent / "__pycache__"
    if pycache.exists():
        for item in pycache.glob(path.stem + "*.pyc"):
            item.unlink(missing_ok=True)


def backup_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".d3_rpdfl.bak")


def patch_file(path: Path, replacements: Dict[str, str]) -> Dict[str, Any]:
    backup = backup_path(path)
    text = path.read_text(encoding="utf-8")
    if "YOLO_DFL_RP_RANGE" in text:
        status = "already_patched"
    else:
        original = text
        for needle, replacement in replacements.items():
            if needle not in text:
                raise RuntimeError(f"expected needle not found in {path}: {needle!r}")
            text = text.replace(needle, replacement, 1)
        if not backup.exists():
            backup.write_text(original, encoding="utf-8")
        path.write_text(text, encoding="utf-8")
        clear_pycache(path)
        status = "patched"
    return {"path": str(path), "backup": str(backup), "status": status}


def ensure_backup(path: Path, original: str) -> Path:
    backup = backup_path(path)
    if not backup.exists():
        backup.write_text(original, encoding="utf-8")
    return backup


def patch_block_file(path: Path) -> Dict[str, Any]:
    backup = backup_path(path)
    text = path.read_text(encoding="utf-8")
    if "YOLO_DFL_CENTERS" in text:
        return {"path": str(path), "backup": str(backup), "status": "already_patched"}

    original = text
    old_rp = (
        "        rp_range = __import__(\"os\").environ.get(\"YOLO_DFL_RP_RANGE\", \"\")\n"
        "        x = torch.linspace(0, float(rp_range), c1, dtype=torch.float) if rp_range else torch.arange(c1, dtype=torch.float)\n"
        "        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))  # D3 RP-DFL env-configurable centers"
    )
    old_plain = (
        "        x = torch.arange(c1, dtype=torch.float)\n"
        "        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))"
    )
    new = (
        "        centers_raw = __import__(\"os\").environ.get(\"YOLO_DFL_CENTERS\", \"\")\n"
        "        rp_range = __import__(\"os\").environ.get(\"YOLO_DFL_RP_RANGE\", \"\")\n"
        "        if centers_raw:\n"
        "            x = torch.tensor([float(v) for v in centers_raw.replace(\",\", \" \").split()], dtype=torch.float)\n"
        "            if int(x.numel()) != c1:\n"
        "                raise ValueError(f\"YOLO_DFL_CENTERS length {int(x.numel())} != DFL channels {c1}\")\n"
        "        else:\n"
        "            x = torch.linspace(0, float(rp_range), c1, dtype=torch.float) if rp_range else torch.arange(c1, dtype=torch.float)\n"
        "        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))  # D3 flexible RP/QDFL centers"
    )
    if old_rp in text:
        text = text.replace(old_rp, new, 1)
    elif old_plain in text:
        text = text.replace(old_plain, new, 1)
    else:
        raise RuntimeError(f"expected DFL center initialization not found in {path}")
    ensure_backup(path, original)
    path.write_text(text, encoding="utf-8")
    clear_pycache(path)
    return {"path": str(path), "backup": str(backup), "status": "patched"}


def patch_loss_file(path: Path) -> Dict[str, Any]:
    backup = backup_path(path)
    text = path.read_text(encoding="utf-8")
    if "D3 flexible DFL centers" in text:
        return {"path": str(path), "backup": str(backup), "status": "already_patched"}

    original = text
    proj_old = "        self.proj = torch.arange(m.reg_max, dtype=torch.float, device=device)"
    proj_new = (
        "        centers_raw = __import__(\"os\").environ.get(\"YOLO_DFL_CENTERS\", \"\")\n"
        "        rp_range = __import__(\"os\").environ.get(\"YOLO_DFL_RP_RANGE\", \"\")\n"
        "        if centers_raw:\n"
        "            proj_values = [float(v) for v in centers_raw.replace(\",\", \" \").split()]\n"
        "            if len(proj_values) != m.reg_max:\n"
        "                raise ValueError(f\"YOLO_DFL_CENTERS length {len(proj_values)} != reg_max {m.reg_max}\")\n"
        "            self.proj = torch.tensor(proj_values, dtype=torch.float, device=device)\n"
        "        elif rp_range:\n"
        "            self.proj = torch.linspace(0, float(rp_range), m.reg_max, dtype=torch.float, device=device)\n"
        "        else:\n"
        "            self.proj = torch.arange(m.reg_max, dtype=torch.float, device=device)  # D3 flexible DFL centers"
    )
    if proj_old not in text:
        raise RuntimeError(f"expected projection initialization not found in {path}")
    text = text.replace(proj_old, proj_new, 1)

    target_old_rp = (
        "            rp_range = __import__(\"os\").environ.get(\"YOLO_DFL_RP_RANGE\", \"\")\n"
        "            if rp_range:\n"
        "                rp_range_f = float(rp_range)\n"
        "                target_ltrb = bbox2dist(anchor_points, target_bboxes, rp_range_f) * ((self.dfl_loss.reg_max - 1) / rp_range_f)\n"
        "            else:\n"
        "                target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)"
    )
    target_old_plain = "            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)"
    target_new = (
        "            centers_raw = __import__(\"os\").environ.get(\"YOLO_DFL_CENTERS\", \"\")\n"
        "            rp_range = __import__(\"os\").environ.get(\"YOLO_DFL_RP_RANGE\", \"\")\n"
        "            if centers_raw:\n"
        "                centers = torch.tensor([float(v) for v in centers_raw.replace(\",\", \" \").split()], device=target_bboxes.device, dtype=target_bboxes.dtype)\n"
        "                max_dist = float(centers[-1].detach().item())\n"
        "                raw_ltrb = bbox2dist(anchor_points, target_bboxes, max_dist)\n"
        "                flat = raw_ltrb.reshape(-1).clamp(float(centers[0].detach().item()), max_dist - 0.01)\n"
        "                right = torch.searchsorted(centers, flat, right=False).clamp(1, centers.numel() - 1)\n"
        "                left = right - 1\n"
        "                denom = (centers[right] - centers[left]).clamp_min(1e-6)\n"
        "                target_ltrb = (left.to(flat.dtype) + (flat - centers[left]) / denom).reshape_as(raw_ltrb)\n"
        "            elif rp_range:\n"
        "                rp_range_f = float(rp_range)\n"
        "                target_ltrb = bbox2dist(anchor_points, target_bboxes, rp_range_f) * ((self.dfl_loss.reg_max - 1) / rp_range_f)\n"
        "            else:\n"
        "                target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)  # D3 flexible DFL centers"
    )
    if target_old_rp in text:
        text = text.replace(target_old_rp, target_new, 1)
    elif target_old_plain in text:
        text = text.replace(target_old_plain, target_new, 1)
    else:
        raise RuntimeError(f"expected BboxLoss DFL target mapping not found in {path}")

    ensure_backup(path, original)
    path.write_text(text, encoding="utf-8")
    clear_pycache(path)
    return {"path": str(path), "backup": str(backup), "status": "patched"}


def patch() -> Dict[str, Any]:
    root = ultralytics_root()
    block = root / "nn/modules/block.py"
    loss = root / "utils/loss.py"

    return {
        "status": "patched",
        "files": [
            patch_block_file(block),
            patch_loss_file(loss),
        ],
        "env": {
            "YOLO_DFL_RP_RANGE": "Set to e.g. 15 to keep DFL decoded distance range at 0..15.",
            "YOLO_DFL_CENTERS": "Optional comma/space-separated decoded centers, e.g. HybridDFL RegMax12.",
        },
    }


def restore_file(path: Path) -> Dict[str, Any]:
    backup = backup_path(path)
    if not backup.exists():
        return {"path": str(path), "backup": str(backup), "status": "backup_missing"}
    path.write_text(backup.read_text(encoding="utf-8"), encoding="utf-8")
    clear_pycache(path)
    return {"path": str(path), "backup": str(backup), "status": "restored"}


def restore() -> Dict[str, Any]:
    root = ultralytics_root()
    return {
        "status": "restored",
        "files": [
            restore_file(root / "nn/modules/block.py"),
            restore_file(root / "utils/loss.py"),
        ],
    }


def main() -> None:
    args = parse_args()
    result = restore() if args.restore else patch()
    result["timestamp"] = time.strftime("%F %T")
    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

