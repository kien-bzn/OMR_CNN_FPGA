"""
generate_faint.py — Công cụ tự động sinh dữ liệu lớp `faint` (nhãn 3 / 2'b11)
từ ảnh `empty` thật định dạng 16x16 Inverted Grayscale (.hex) cho dự án OMR_CNN_FPGA.

Cách chạy trên Windows venv của dự án:
    .\\venv\\Scripts\\python.exe generate_faint.py ^
        --input-dir dataset\\empty ^
        --output-dir dataset\\faint ^
        --num-samples 500 ^
        --save-png ^
        --preview faint_preview.png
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
    Dạng 1 (40%): Tô mờ đều hoặc tẩy xóa còn vệt xám trong lòng ô.
    Cường độ lòng ô: 0x14–0x48 (20–72), phủ 60%–100% lòng elip.
    """
    out = img.astype(np.float32).copy()
    ys, xs = np.where(inner > 0)
    if len(xs) == 0:
        return img.copy()

    base_intensity = rng.uniform(22.0, 62.0)
    yy, xx = np.mgrid[:16, :16].astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    grad = np.cos(angle) * (xx - xs.mean()) + np.sin(angle) * (yy - ys.mean())
    grad = grad / (np.abs(grad).max() + 1e-5)

    field = base_intensity * (1.0 + rng.uniform(0.15, 0.35) * grad)
    field += rng.normal(0.0, rng.uniform(4.0, 10.0), size=(16, 16))
    field = np.clip(field, 14.0, 72.0)

    coverage = rng.uniform(0.60, 1.0)
    if coverage < 0.98:
        drop_mask = rng.random((16, 16)) < coverage
        mark = field * inner * drop_mask
    else:
        mark = field * inner

    mark = cv2.GaussianBlur(mark.astype(np.float32), (3, 3), sigmaX=rng.uniform(0.45, 0.75))
    allow = cv2.dilate(inner, np.ones((3, 3), np.uint8), iterations=1)
    mark = np.clip(mark * allow, 0.0, 74.0)

    out = np.maximum(out, mark)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def synth_partial_fill(
    img: np.ndarray, inner: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """
    Dạng 2 (40%): Tô dở một phần diện tích lòng ô (< 50%), phần còn lại trống.
    Cường độ vùng tô dở: 0x38–0x90 (56–144).
    """
    out = img.astype(np.float32).copy()
    ys, xs = np.where(inner > 0)
    if len(xs) == 0:
        return img.copy()

    idx = int(rng.integers(0, len(xs)))
    px, py = float(xs[idx]), float(ys[idx])

    inner_w = max(2.0, float(xs.max() - xs.min() + 1))
    inner_h = max(2.0, float(ys.max() - ys.min() + 1))
    rx = rng.uniform(0.28, 0.48) * inner_w
    ry = rng.uniform(0.32, 0.55) * inner_h

    yy, xx = np.mgrid[:16, :16].astype(np.float32)
    dist2 = ((xx - px) / max(rx, 0.8)) ** 2 + ((yy - py) / max(ry, 0.8)) ** 2
    blob_mask = (dist2 <= 1.0) & (inner > 0)

    frac = blob_mask.sum() / max(1, inner.sum())
    if frac > 0.48:
        blob_mask = (dist2 <= 0.65) & (inner > 0)
    elif frac < 0.15:
        blob_mask = (dist2 <= 1.6) & (inner > 0)

    intensity = rng.uniform(56.0, 138.0)
    mark = np.zeros((16, 16), dtype=np.float32)
    noise = rng.normal(0.0, 10.0, size=(16, 16))
    mark[blob_mask] = np.clip(intensity + noise[blob_mask], 40.0, 144.0)

    mark = cv2.GaussianBlur(mark, (3, 3), sigmaX=rng.uniform(0.4, 0.65))
    allow = cv2.dilate(inner, np.ones((3, 3), np.uint8), iterations=1)
    mark = mark * allow

    out = np.maximum(out, mark)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def synth_short_stroke(
    img: np.ndarray, inner: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """
    Dạng 3 (20%): 1–2 nét quẹt hoặc chấm ngắn nằm gọn trong lòng elip (không xuyên viền).
    Cường độ: 0x28–0x78 (40–120).
    """
    out = img.astype(np.float32).copy()
    ys, xs = np.where(inner > 0)
    if len(xs) < 2:
        return img.copy()

    canvas = np.zeros((16, 16), dtype=np.float32)
    num_strokes = int(rng.choice([1, 2], p=[0.65, 0.35]))

    for _ in range(num_strokes):
        i1 = int(rng.integers(0, len(xs)))
        p1 = (int(xs[i1]), int(ys[i1]))
        dists = np.hypot(xs - p1[0], ys - p1[1])
        cand = np.where((dists >= 1.0) & (dists <= 3.2))[0]
        if len(cand) > 0:
            i2 = int(rng.choice(cand))
            p2 = (int(xs[i2]), int(ys[i2]))
        else:
            p2 = p1

        val = float(rng.uniform(44.0, 118.0))
        cv2.line(canvas, p1, p2, color=val, thickness=1)

    canvas = cv2.GaussianBlur(canvas, (3, 3), sigmaX=rng.uniform(0.35, 0.55))
    canvas = canvas * inner
    out = np.maximum(out, canvas)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def generate_one_faint(
    empty_img: np.ndarray, rng: np.random.Generator, mode: str | None = None
) -> Tuple[np.ndarray, str]:
    """Sinh 1 mẫu faint từ 1 ảnh empty thật."""
    inner, _ = extract_inner_mask(empty_img)
    if mode is None:
        mode = str(rng.choice(["light_erased", "partial_fill", "short_stroke"], p=[0.4, 0.4, 0.2]))

    if mode == "light_erased":
        return synth_light_erased(empty_img, inner, rng), mode
    if mode == "partial_fill":
        return synth_partial_fill(empty_img, inner, rng), mode
    if mode == "short_stroke":
        return synth_short_stroke(empty_img, inner, rng), mode
    raise ValueError(f"Mode không hợp lệ: {mode}")


def save_preview_grid(
    empty_samples: list[Tuple[str, np.ndarray]],
    rng: np.random.Generator,
    preview_path: Path,
    filled_samples: list[Tuple[str, np.ndarray]] | None = None,
) -> None:
    """Xuất ảnh lưới so sánh: Empty gốc | 3 dạng Faint | Filled tham chiếu (nếu có)."""
    n_cols = min(5, len(empty_samples))
    rows_meta = [
        ("Empty (gốc)", None),
        ("Faint 1: Tô mờ / Tẩy", "light_erased"),
        ("Faint 2: Tô dở (<50%)", "partial_fill"),
        ("Faint 3: Chấm / Quẹt ngắn", "short_stroke"),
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
                in_nz = int((inner_vals >= 12).sum())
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

    fig.suptitle("So sánh Empty gốc → 3 dạng Faint tự sinh → Filled tham chiếu (16×16)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinh dữ liệu lớp faint (16x16 .hex) từ ảnh empty thật.")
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

    counts = {"light_erased": 0, "partial_fill": 0, "short_stroke": 0}
    for idx in range(args.num_samples):
        src_path = empty_files[idx % len(empty_files)]
        empty_img = load_hex_16x16(src_path)
        faint_img, mode = generate_one_faint(empty_img, rng)
        counts[mode] += 1

        stem = f"faint_{idx + 1:04d}"
        save_hex_16x16(faint_img, args.output_dir / f"{stem}.hex")
        if args.save_png:
            save_png_16x16(faint_img, args.output_dir / f"{stem}.png")

    print(f"Đã sinh {args.num_samples} mẫu faint vào: {args.output_dir}")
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