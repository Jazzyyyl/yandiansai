#!/usr/bin/env python3
"""Patch NCNN with a narrow Winograd63 blocked input-pack candidate."""

from __future__ import annotations

import argparse
from pathlib import Path


MARKER = "PHYT_WINOGRAD63_BLOCKED_INPUT_PACK"


def extract_helper(project_root: Path) -> str:
    cpp = (project_root / "src/ncnn/ncnn_winograd_input_fusion_microbench.cpp").read_text(encoding="utf-8")
    start = cpp.index("void pack_local_block_8lanes")
    end = cpp.index("\nncnn::Mat make_bt_tile", start)
    helper = cpp[start:end]
    helper = helper.replace("kWinogradBatch", "phyt_winograd_batch")
    helper = helper.replace("pack_local_block_8lanes", "phyt_winograd63_pack_local_block_8lanes")
    helper = helper.replace("append_jj_blocks", "phyt_winograd63_append_jj_blocks")
    helper = helper.replace("transform_input_blocked_local_pack8", "phyt_winograd63_transform_input_blocked_local_pack8")
    helper = helper.replace(
        "void phyt_winograd63_pack_local_block_8lanes(",
        "static void phyt_winograd63_pack_local_block_8lanes(",
    )
    helper = helper.replace(
        "void phyt_winograd63_transform_input_blocked_local_pack8(",
        "static void phyt_winograd63_transform_input_blocked_local_pack8(",
    )
    append_start = helper.index("void phyt_winograd63_append_jj_blocks")
    append_end = helper.index("\nstatic void phyt_winograd63_transform_input_blocked_local_pack8", append_start)
    array_append = r"""static int phyt_winograd63_append_jj_blocks(int max_jj, int starts[128], int blocks[128]) {
    int count = 0;
    int jj = 0;
    for (; jj + 11 < max_jj; jj += 12) {
        starts[count] = jj;
        blocks[count] = 12;
        count += 1;
    }
    for (; jj + 7 < max_jj; jj += 8) {
        starts[count] = jj;
        blocks[count] = 8;
        count += 1;
    }
    for (; jj + 3 < max_jj; jj += 4) {
        starts[count] = jj;
        blocks[count] = 4;
        count += 1;
    }
    for (; jj + 1 < max_jj; jj += 2) {
        starts[count] = jj;
        blocks[count] = 2;
        count += 1;
    }
    for (; jj < max_jj; jj++) {
        starts[count] = jj;
        blocks[count] = 1;
        count += 1;
    }
    return count;
}"""
    helper = helper[:append_start] + array_append + helper[append_end:]
    helper = helper.replace(
        """    if (elempack != 8 || max_kk % 8 != 0) {
        throw std::runtime_error("blocked prototype supports elempack=8 and max_kk multiple of 8 only");
    }
""",
        """    if (elempack != 8 || max_kk % 8 != 0) {
        return;
    }
""",
    )
    helper = helper.replace(
        """    std::vector<int> jj_starts;
    std::vector<int> jj_blocks;
    phyt_winograd63_append_jj_blocks(max_jj, jj_starts, jj_blocks);
    const int block_count = static_cast<int>(jj_starts.size());
""",
        """    int jj_starts[128];
    int jj_blocks[128];
    const int block_count = phyt_winograd63_append_jj_blocks(max_jj, jj_starts, jj_blocks);
""",
    )
    return helper


def helper_block(project_root: Path) -> str:
    helper = extract_helper(project_root)
    return f"""
// {MARKER}: exact-shape Winograd63 blocked local input-pack candidate.
// Generated from ncnn_winograd_input_fusion_microbench.cpp; keep candidate scope narrow.
static const int phyt_winograd_batch = 64;

static bool phyt_winograd63_blocked_input_pack_candidate(const Mat& bottom_blob, int max_jj, int max_kk)
{{
    if (bottom_blob.elempack != 8 || max_kk % 8 != 0)
    {{
        return false;
    }}
    const int in_channels = bottom_blob.c * bottom_blob.elempack;
    if (bottom_blob.w == 82 && bottom_blob.h == 82 && in_channels == 32 && max_jj == 196 && max_kk == 32) return true;
    if (bottom_blob.w == 162 && bottom_blob.h == 162 && in_channels == 16 && max_jj == 729 && max_kk == 16) return true;
    if (bottom_blob.w == 22 && bottom_blob.h == 22 && in_channels == 64 && max_jj == 16 && max_kk == 64) return true;
    return false;
}}

{helper}
"""


def patch_text(text: str, project_root: Path) -> str:
    if MARKER not in text:
        anchor = "static void conv3x3s1_winograd63_fp16sa("
        idx = text.index(anchor)
        text = text[:idx] + helper_block(project_root) + "\n" + text[idx:]

    replacements = [
        (
            """            // transform input
            conv3x3s1_winograd63_transform_input_tile_fp16sa(bottom_blob, B_tile, j, max_jj, k, max_kk, nT);

            Mat BT_tile = BT.channel(j / TILE_N).depth(k / TILE_K);

            conv3x3s1_winograd_transpose_pack_B_tile_fp16(B_tile, BT_tile, B, max_jj, max_kk, nT);
""",
            """            Mat BT_tile = BT.channel(j / TILE_N).depth(k / TILE_K);

            // PHYT_WINOGRAD63_BLOCKED_INPUT_PACK: direct blocked local pack for promoted exact shapes.
            if (phyt_winograd63_blocked_input_pack_candidate(bottom_blob, max_jj, max_kk))
            {
                phyt_winograd63_transform_input_blocked_local_pack8(bottom_blob, BT_tile, j, max_jj, k, max_kk, nT);
            }
            else
            {
                // transform input
                conv3x3s1_winograd63_transform_input_tile_fp16sa(bottom_blob, B_tile, j, max_jj, k, max_kk, nT);
                conv3x3s1_winograd_transpose_pack_B_tile_fp16(B_tile, BT_tile, B, max_jj, max_kk, nT);
            }
""",
        ),
        (
            """            // transform input
            conv3x3s1_winograd63_transform_input_tile_fp16sa(bottom_blob, B_tile, j, max_jj, k, max_kk, 1);

            Mat BT_tile = BT.channel(j / TILE_N).depth(k / TILE_K);

            conv3x3s1_winograd_transpose_pack_B_tile_fp16(B_tile, BT_tile, B, max_jj, max_kk, 1);
""",
            """            Mat BT_tile = BT.channel(j / TILE_N).depth(k / TILE_K);

            // PHYT_WINOGRAD63_BLOCKED_INPUT_PACK: direct blocked local pack for promoted exact shapes.
            if (phyt_winograd63_blocked_input_pack_candidate(bottom_blob, max_jj, max_kk))
            {
                phyt_winograd63_transform_input_blocked_local_pack8(bottom_blob, BT_tile, j, max_jj, k, max_kk, 1);
            }
            else
            {
                // transform input
                conv3x3s1_winograd63_transform_input_tile_fp16sa(bottom_blob, B_tile, j, max_jj, k, max_kk, 1);
                conv3x3s1_winograd_transpose_pack_B_tile_fp16(B_tile, BT_tile, B, max_jj, max_kk, 1);
            }
""",
        ),
    ]
    for old, new in replacements:
        if new in text:
            continue
        if old not in text:
            raise RuntimeError("expected Winograd63 transform+pack call site not found")
        text = text.replace(old, new, 1)
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ncnn-root", required=True)
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    header = Path(args.ncnn_root) / "src/layer/arm/convolution_3x3_winograd_fp16s.h"
    text = header.read_text(encoding="utf-8")
    patched = patch_text(text, project_root)
    if patched != text:
        backup = header.with_suffix(header.suffix + ".bak_phyt_winograd_blocked")
        if not backup.exists():
            backup.write_text(text, encoding="utf-8")
        header.write_text(patched, encoding="utf-8")
        print(f"patched {header}")
    else:
        print(f"already patched {header}")


if __name__ == "__main__":
    main()

