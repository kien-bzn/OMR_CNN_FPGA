"""
generate_faint.py — Công cụ tự động sinh dữ liệu lớp `faint` (nhãn 3 / 2'b11)
từ ảnh `empty` thật định dạng 16x16 Inverted Grayscale (.hex) cho dự án OMR_CNN_FPGA.

Phiên bản v3 (tách dứt điểm ranh giới với `crossed` trên độ phân giải 16x16):
  - 70% Dạng 1 (light_erased): tô mờ đều / vệt tẩy rộng phủ 75%–100% lòng ô,
    cường độ nhạt-trung bình 0x1E–0x4E (30–78), làm mịn Gaussian.
  - 30% Dạng 2 (soft_smudge): vệt tẩy loang không đều phủ 55%–85% lòng ô,
    cường độ mềm 0x22–0x54 (34–84), bỏ hoàn toàn chấm đậm cục bộ (0x90) của v2
    vì trên lưới 16x16 chấm đậm nhỏ trong lòng ô trùng đặc trưng với nét gạch `crossed`.

Cách chạy trên Windows venv của dự án:
    .\\venv\\Scripts\\python.exe generate_faint.py `
        --input-dir "F:\\HUST-o-F\\VHDL-2026.1\\Project cuoi ky\\data\\bubble_16x16_aligned\\empty" `
        --output-dir "F:\\HUST-o-F\\VHDL-2026.1\\Project cuoi ky\\data\\bubble_16x16_aligned\\faint" `
        --num-samples 500 `
        --save-png `
        --preview "F:\\HUST-o-F\\VHDL-2026.1\\Project cuoi ky\\data\\faint_preview_v3.png" `
        --filled-ref-dir "F:\\HUST-o-F\\VHDL-2026.1\\Project cuoi ky\\data\\bubble_16x16_aligned\\filled"
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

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
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for v in flat:
            f.write(f"{int(v):02X}\n")


def save_png_16x16(img: np.ndarray, path: Path) -> None:
    """Lưu ảnh xem trước .png (nền trắng 255, mực tối = 255 - img)."""
    normal_gray = 255 - np.clip(img, 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), normal_gray)


def extract_inner_mask(img: np.ndarray, ring_thresh: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tìm mặt nạ lòng elip (inner_mask) và mặt nạ cả ô (bubble_mask) từ ảnh empty 16x16.
    Dùng floodFill từ viền ngoài trên lưới đệm 18x18 để bắt đúng hình dáng và độ lệch tâm thật.
    """
    ring = (img >= ring_thresh).astype(np.uint8)

    padded = np.pad(ring, pad_width=1, mode="constant", constant_values=0)
    flood = padded.copy()
    mask_ff = np.zeros((20, 20), dtype=np.uint8)
    cv2.floodFill(flood, mask_ff, (0, 0), 2)

    inner = (flood[1:-1, 1:-1] == 0).astype(np.uint8)

    if inner.sum() < 8:
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        ring_closed = cv2.morphologyEx(ring, cv2.MORPH_CLOSE, kernel)
        padded2 = np.pad(ring_closed, pad_width=1, mode="constant", constant_values=0)
        flood2 = padded2.copy()
        mask_ff2 = np.zeros((20, 20), dtype=np.uint8)
        cv2.floodFill(flood2, mask_ff2, (0, 0), 2)
        inner = (flood2[1:-1, 1:-1] == 0).astype(np.uint8)

    if inner.sum() < 6:
        ys, xs = np.where(ring > 0)
        if len(xs) >= 5:
            cx, cy = float(xs.mean()), float(ys.mean())
            rx = max(2.0, (xs.max() - xs.min()) * 0.35)
            ry = max(1.5, (ys.max() - ys.min()) * 0.35)
            yy, xx = np.ogrid[:16, :16]
            inner = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0).astype(np.uint8)
            inner = inner * (1 - ring)

    bubble_mask = np.clip(inner + ring, 0, 1).astype(np.uint8)
    return inner, bubble_mask


def synth_light_erased(
    img: np.ndarray, inner: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """
    Dạng 1 (70%): Tô mờ đều hoặc tẩy xóa còn vệt xám mịn phủ rộng trong lòng ô.
    Cường độ lòng ô 0x1E–0x4E (30–78), phủ 75%–100% lòng elip, làm mịn Gaussian.
    """
    out = img.astype(np.float32).copy()
    ys, xs = np.where(inner > 0)
    if len(xs) == 0:
        return img.copy()

    base_intensity = rng.uniform(34.0, 72.0)
    yy, xx = np.mgrid[:16, :16].astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    grad = np.cos(angle) * (xx - xs.mean()) + np.sin(angle) * (yy - ys.mean())
    grad = grad / (np.abs(grad).max() + 1e-5)

    field = base_intensity * (1.0 + rng.uniform(0.08, 0.22) * grad)
    field += rng.normal(0.0, rng.uniform(3.0, 6.0), size=(16, 16))
    field = np.clip(field, 30.0, 78.0)

    coverage = rng.uniform(0.75, 1.0)
    if coverage < 0.98:
        drop_mask = rng.random((16, 16)) < coverage
        mark = field * inner * drop_mask
    else:
        mark = field * inner

    mark = cv2.GaussianBlur(mark.astype(np.float32), (3, 3), sigmaX=rng.uniform(0.55, 0.85))
    allow = cv2.dilate(inner, np.ones((3, 3), np.uint8), iterations=1)
    mark = np.clip(mark * allow, 0.0, 82.0)

    out = np.maximum(out, mark)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def synth_soft_smudge(
    img: np.ndarray, inner: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """
    Dạng 2 (30%): Vệt tẩy loang không đều phủ 55%–85% lòng ô, cường độ mềm 0x22–0x54 (34–84).
    Không tạo chấm đậm sắc cạnh để tách biệt hoàn toàn với nét gạch của lớp `crossed`.
    """
    out = img.astype(np.float32).copy()
    ys, xs = np.where(inner > 0)
    if len(xs) == 0:
        return img.copy()

    cx = float(xs.mean()) + rng.uniform(-1.5, 1.5)
    cy = float(ys.mean()) + rng.uniform(-1.0, 1.0)

    inner_w = max(2.5, float(xs.max() - xs.min() + 1))
    inner_h = max(2.0, float(ys.max() - ys.min() + 1))
    rx = rng.uniform(0.52, 0.78) * inner_w
    ry = rng.uniform(0.55, 0.82) * inner_h

    yy, xx = np.mgrid[:16, :16].astype(np.float32)
    dist2 = ((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2
    falloff = np.exp(-0.9 * dist2)

    peak = rng.uniform(42.0, 82.0)
    mark = (peak * falloff + rng.normal(0.0, 4.0, size=(16, 16))) * inner
    mark = np.clip(mark, 0.0, 84.0)

    mark = cv2.GaussianBlur(mark.astype(np.float32), (3, 3), sigmaX=rng.uniform(0.65, 0.95))
    allow = cv2.dilate(inner, np.ones((3, 3), np.uint8), iterations=1)
    mark = np.clip(mark * allow, 0.0, 86.0)

    out = np.maximum(out, mark)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def generate_one_faint(
    empty_img: np.ndarray, rng: np.random.Generator, mode: str | None = None
) -> Tuple[np.ndarray, str]:
    """Sinh 1 mẫu faint v3 từ 1 ảnh empty thật (70% light_erased, 30% soft_smudge)."""
    inner, _ = extract_inner_mask(empty_img)
    if mode is None:
        mode = str(rng.choice(["light_erased", "soft_smudge"], p=[0.7, 0.3]))

    if mode == "light_erased":
        return synth_light_erased(empty_img, inner, rng), mode
    if mode == "soft_smudge":
        return synth_soft_smudge(empty_img, inner, rng), mode
    raise ValueError(f"Mode không hợp lệ: {mode}")


def save_preview_grid(
    empty_samples: list[Tuple[str, np.ndarray]],
    rng: np.random.Generator,
    preview_path: Path,
    filled_samples: list[Tuple[str, np.ndarray]] | None = None,
) -> None:
    """Xuất ảnh lưới so sánh: Empty gốc | 2 dạng Faint v3 | Filled tham chiếu."""
    n_cols = min(5, len(empty_samples))
    rows_meta = [
        ("Empty (gốc)", None),
        ("Faint 1: Tô mờ đều (70%)", "light_erased"),
        ("Faint 2: Vệt tẩy loang (30%)", "soft_smudge"),
    ]
    if filled_samples:
        rows_meta.append(("Filled (tham chiếu)", "filled_ref"))

    n_rows = len(rows_meta)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.2, n_rows * 2.1), dpi=160)
    if n_cols == 1:
        axes = axes[:, None]

    for c in range(n_cols):
        name, empty_img = empty_samples[c]
        for r, (row_label, mode) in enumerate(rows_meta):
            ax = axes[r, c]
            if mode is None:
                vis = 255 - empty_img
                title = f"{name}\nmax=0x{empty_img.max():02X}"
            elif mode == "filled_ref":
                f_name, f_img = filled_samples[c % len(filled_samples)]
                vis = 255 - f_img
                title = f"{f_name}\nmax=0x{f_img.max():02X}"
            else:
                faint_img, _ = generate_one_faint(empty_img, rng, mode=mode)
                inner, _ = extract_inner_mask(empty_img)
                inner_vals = faint_img[inner > 0]
                in_max = int(inner_vals.max()) if len(inner_vals) else 0
                in_nz = int((inner_vals >= 16).sum())
                in_tot = max(1, int(inner.sum()))
                vis = 255 - faint_img
                title = f"in_max=0x{in_max:02X} ({in_nz}/{in_tot})"

            ax.imshow(vis, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_title(title, fontsize=8, pad=3)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#CCCCCC")
                spine.set_linewidth(0.8)
            if c == 0:
                ax.set_ylabel(row_label, fontsize=9, fontweight="bold", rotation=90, labelpad=8)

    fig.suptitle("Faint v3 (70% Tô mờ đều + 30% Vệt tẩy loang mềm, bỏ chấm đậm cục bộ)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinh dữ liệu lớp faint v3 (16x16 .hex) từ ảnh empty thật.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Thư mục chứa các file empty_*.hex")
    parser.add_argument("--output-dir", type=Path, required=True, help="Thư mục lưu file faint_*.hex đầu ra")
    parser.add_argument("--num-samples", type=int, default=500, help="Số lượng mẫu faint cần sinh (mặc định: 500)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed để tái lập kết quả")
    parser.add_argument("--save-png", action="store_true", help="Lưu kèm file .png xem trước cạnh mỗi file .hex")
    parser.add_argument("--preview", type=Path, default=None, help="Đường dẫn ảnh lưới preview (.png)")
    parser.add_argument("--filled-ref-dir", type=Path, default=None, help="(Tùy chọn) Thư mục filled_*.hex để đối chiếu trên lưới preview")
    args = parser.parse_args()

    empty_files = sorted(args.input_dir.glob("*.hex"))
    if not empty_files:
        raise FileNotFoundError(f"Không tìm thấy file .hex nào trong {args.input_dir}")

    rng = np.random.default_rng(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    counts = {"light_erased": 0, "soft_smudge": 0}
    for idx in range(args.num_samples):
        src_path = empty_files[idx % len(empty_files)]
        empty_img = load_hex_16x16(src_path)
        faint_img, mode = generate_one_faint(empty_img, rng)
        counts[mode] += 1

        stem = f"faint_{idx + 1:04d}"
        save_hex_16x16(faint_img, args.output_dir / f"{stem}.hex")
        if args.save_png:
            save_png_16x16(faint_img, args.output_dir / f"{stem}.png")

    print(f"Đã sinh {args.num_samples} mẫu faint v3 vào: {args.output_dir}")
    print(f"Phân bố dạng faint: {counts}")

    if args.preview is not None:
        empty_samples = [(p.stem, load_hex_16x16(p)) for p in empty_files[:5]]
        filled_samples = None
        if args.filled_ref_dir and args.filled_ref_dir.exists():
            f_files = sorted(args.filled_ref_dir.glob("*.hex"))[:5]
            if f_files:
                filled_samples = [(p.stem, load_hex_16x16(p)) for p in f_files]
        save_preview_grid(empty_samples, np.random.default_rng(args.seed + 1), args.preview, filled_samples)
        print(f"Đã xuất ảnh preview: {args.preview}")


if __name__ == "__main__":
    main()