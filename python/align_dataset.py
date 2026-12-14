"""
align_dataset.py — Công cụ khử vạch kẻ mép & căn tâm đồng loạt ảnh OMR 16x16 (.hex)
cho dự án OMR_CNN_FPGA.

Hỗ trợ duyệt đệ quy giữ nguyên cấu trúc thư mục lớp (empty/, filled/, crossed/, ...)
và bảo toàn dữ liệu gốc (ghi kết quả sang --output-dir mới).

Cách chạy trên Windows venv của dự án:
    .\\venv\\Scripts\\python.exe align_dataset.py ^
        --input-dir dataset_raw ^
        --output-dir dataset_aligned ^
        --save-png ^
        --preview align_preview.png

Có thể import trực tiếp hàm `align_bubble_16x16(img)` vào pipeline OpenCV trên PC
trước khi gửi 256 Bytes xuống FPGA để đảm bảo tiền xử lý Train == Inference.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_hex_16x16(path: Path) -> np.ndarray:
    """Đọc file .hex (256 dòng uint8 Inverted Grayscale) thành mảng (16, 16)."""
    with path.open("r", encoding="utf-8") as f:
        vals = [int(line.strip(), 16) for line in f if line.strip()]
    if len(vals) != 256:
        raise ValueError(f"{path.name}: cần đúng 256 dòng hex, tìm thấy {len(vals)}")
    return np.array(vals, dtype=np.uint8).reshape(16, 16)


def save_hex_16x16(img: np.ndarray, path: Path) -> None:
    """Lưu mảng (16, 16) uint8 thành file .hex (256 dòng, 2 ký tự hex/dòng)."""
    flat = np.clip(img, 0, 255).astype(np.uint8).reshape(-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for v in flat:
            f.write(f"{int(v):02X}\n")


def save_png_16x16(img: np.ndarray, path: Path) -> None:
    """Lưu ảnh xem trước .png (nền trắng 255, mực tối = 255 - img)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), 255 - np.clip(img, 0, 255).astype(np.uint8))


def remove_border_bars(img: np.ndarray, min_cols: int = 13, thresh: int = 16) -> Tuple[np.ndarray, List[int]]:
    """
    Khử đường kẻ bảng nằm ngang dính sát mép trên (r00..r02) hoặc mép dưới (r13..r15).
    Một hàng bị coi là đường kẻ nếu có >= `min_cols` cột đạt cường độ >= `thresh`.
    """
    work = img.copy()
    removed: List[int] = []

    # Quét mép trên (r00 -> r02)
    for r in (0, 1, 2):
        if int((work[r, :] >= thresh).sum()) >= min_cols:
            work[r, :] = 0
            removed.append(r)
        elif removed:
            # Xóa thêm 1 hàng viền mờ (anti-aliasing) ngay sát đường kẻ nếu trải dài
            if int((work[r, :] >= 10).sum()) >= min_cols:
                work[r, :] = 0
                removed.append(r)
            break

    # Quét mép dưới (r15 -> r13)
    bot_removed: List[int] = []
    for r in (15, 14, 13):
        if int((work[r, :] >= thresh).sum()) >= min_cols:
            work[r, :] = 0
            bot_removed.append(r)
        elif bot_removed:
            if int((work[r, :] >= 10).sum()) >= min_cols:
                work[r, :] = 0
                bot_removed.append(r)
            break

    removed.extend(sorted(bot_removed))
    return work, removed


def align_bubble_16x16(
    img: np.ndarray,
    strip_bars: bool = True,
    fg_thresh: int = 16,
    target_center: float = 7.5,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Khử vạch kẻ mép, lọc nhiễu điểm rìa và dịch nguyên pixel đưa tâm Bounding Box
    của ô đáp án về gần đúng (7.5, 7.5) trên lưới 16x16 (không nội suy để tránh nhòe).
    """
    if strip_bars:
        work, removed_rows = remove_border_bars(img, min_cols=13, thresh=fg_thresh)
    else:
        work, removed_rows = img.copy(), []

    mask = (work >= fg_thresh).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    if num_labels <= 1:
        return work, {"dx": 0, "dy": 0, "removed_rows": removed_rows, "empty_mask": True}

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    min_keep = max(4, int(0.15 * max_area))

    # Giữ thành phần chính của ô (và các nét lớn của lớp crossed nếu bị đứt nét nhẹ)
    keep_mask = np.zeros_like(mask)
    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_keep:
            keep_mask[labels == lbl] = 1

    ys, xs = np.where(keep_mask > 0)
    if len(xs) == 0:
        return work, {"dx": 0, "dy": 0, "removed_rows": removed_rows, "empty_mask": True}

    cx = 0.5 * (float(xs.min()) + float(xs.max()))
    cy = 0.5 * (float(ys.min()) + float(ys.max()))
    dx = int(round(target_center - cx))
    dy = int(round(target_center - cy))

    # Dịch nguyên pixel kèm đệm 0x00 để giữ sắc nét tuyệt đối
    out = np.zeros_like(work)
    src_x0 = max(0, -dx)
    src_x1 = min(16, 16 - dx)
    src_y0 = max(0, -dy)
    src_y1 = min(16, 16 - dy)
    dst_x0 = max(0, dx)
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    dst_y0 = max(0, dy)
    dst_y1 = dst_y0 + (src_y1 - src_y0)

    if src_x1 > src_x0 and src_y1 > src_y0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = work[src_y0:src_y1, src_x0:src_x1]

    info = {
        "dx": dx,
        "dy": dy,
        "orig_center": (cx, cy),
        "new_center": (cx + dx, cy + dy),
        "removed_rows": removed_rows,
        "empty_mask": False,
    }
    return out, info


def save_before_after_preview(
    pairs: List[Tuple[str, np.ndarray, np.ndarray, Dict[str, object]]],
    preview_path: Path,
) -> None:
    """Xuất ảnh lưới Trước / Sau căn tâm kèm đường tâm tham chiếu (7.5, 7.5)."""
    n_cols = min(5, len(pairs))
    if n_cols == 0:
        return

    # Tối đa 2 nhóm (10 ảnh: 5 ảnh trên, 5 ảnh dưới) để dễ so sánh trực quan
    groups = [pairs[i : i + n_cols] for i in range(0, min(len(pairs), 10), n_cols)]
    n_rows = len(groups) * 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.2, n_rows * 2.1), dpi=160)
    if n_rows == 1:
        axes = axes[None, :]
    if n_cols == 1:
        axes = axes[:, None]

    for g_idx, group in enumerate(groups):
        r_before = g_idx * 2
        r_after = g_idx * 2 + 1
        for c in range(n_cols):
            ax_b = axes[r_before, c]
            ax_a = axes[r_after, c]
            if c >= len(group):
                ax_b.axis("off")
                ax_a.axis("off")
                continue

            name, orig, aligned, info = group[c]
            ocx, ocy = info.get("orig_center", (7.5, 7.5))
            ncx, ncy = info.get("new_center", (7.5, 7.5))
            dx, dy = info["dx"], info["dy"]
            rem = info["removed_rows"]

            ax_b.imshow(255 - orig, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax_b.axhline(7.5, color="#E63946", linestyle="--", linewidth=0.7, alpha=0.6)
            ax_b.axvline(7.5, color="#E63946", linestyle="--", linewidth=0.7, alpha=0.6)
            ax_b.set_title(f"{name}\nGốc ({ocx:.1f}, {ocy:.1f})", fontsize=8, pad=3)

            ax_a.imshow(255 - aligned, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax_a.axhline(7.5, color="#2A9D8F", linestyle="--", linewidth=0.7, alpha=0.7)
            ax_a.axvline(7.5, color="#2A9D8F", linestyle="--", linewidth=0.7, alpha=0.7)
            bar_txt = " | -bar" if rem else ""
            ax_a.set_title(f"Sau ({ncx:.1f}, {ncy:.1f})\nshift=({dx:+d},{dy:+d}){bar_txt}", fontsize=8, pad=3)

            for ax in (ax_b, ax_a):
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor("#CCCCCC")
                    sp.set_linewidth(0.8)

            if c == 0:
                ax_b.set_ylabel("Trước căn tâm", fontsize=9, fontweight="bold", labelpad=6)
                ax_a.set_ylabel("Sau căn tâm", fontsize=9, fontweight="bold", labelpad=6)

    fig.suptitle("Kiểm chứng khử vạch kẻ & căn tâm Bounding Box về (7.5, 7.5)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Khử vạch kẻ mép và căn tâm đồng loạt toàn bộ dataset OMR 16x16 (.hex)."
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Thư mục gốc chứa các file .hex (duyệt đệ quy)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Thư mục đầu ra (giữ nguyên cấu trúc thư mục con)")
    parser.add_argument("--no-strip-bars", action="store_true", help="Tắt chế độ tự xóa vạch kẻ ngang ở mép trên/dưới")
    parser.add_argument("--save-png", action="store_true", help="Lưu kèm ảnh .png xem trước cạnh mỗi file .hex")
    parser.add_argument("--preview", type=Path, default=None, help="Đường dẫn ảnh lưới Trước/Sau (.png)")
    args = parser.parse_args()

    hex_files = sorted(args.input_dir.rglob("*.hex"))
    if not hex_files:
        raise FileNotFoundError(f"Không tìm thấy file .hex nào trong {args.input_dir}")

    if args.input_dir.resolve() == args.output_dir.resolve():
        raise ValueError("--output-dir phải khác --input-dir để tránh ghi đè dữ liệu gốc.")

    stats_by_group: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "bars": 0, "shifted": 0, "empty": 0})
    preview_pairs: List[Tuple[str, np.ndarray, np.ndarray, Dict[str, object]]] = []
    preview_per_group: Dict[str, int] = defaultdict(int)

    for src in hex_files:
        rel = src.relative_to(args.input_dir)
        group = rel.parts[0] if len(rel.parts) > 1 else "root"
        dst_hex = args.output_dir / rel

        orig = load_hex_16x16(src)
        aligned, info = align_bubble_16x16(orig, strip_bars=not args.no_strip_bars)

        save_hex_16x16(aligned, dst_hex)
        if args.save_png:
            save_png_16x16(aligned, dst_hex.with_suffix(".png"))

        st = stats_by_group[group]
        st["total"] += 1
        if info["removed_rows"]:
            st["bars"] += 1
        if info["dx"] != 0 or info["dy"] != 0:
            st["shifted"] += 1
        if info["empty_mask"]:
            st["empty"] += 1

        # Chọn tối đa 5 mẫu mỗi nhóm (tổng tối đa 10 mẫu) cho ảnh preview
        if preview_per_group[group] < 5 and len(preview_pairs) < 10:
            preview_pairs.append((src.stem, orig, aligned, info))
            preview_per_group[group] += 1

    print(f"Hoàn tất căn chỉnh {len(hex_files)} file .hex -> {args.output_dir}")
    for grp, st in sorted(stats_by_group.items()):
        print(
            f"  [{grp}] tổng={st['total']} | đã dịch={st['shifted']} | "
            f"đã xóa vạch kẻ={st['bars']} | rỗng/lỗi mask={st['empty']}"
        )

    if args.preview is not None:
        save_before_after_preview(preview_pairs, args.preview)
        print(f"Đã xuất ảnh preview Trước/Sau: {args.preview}")


if __name__ == "__main__":
    main()