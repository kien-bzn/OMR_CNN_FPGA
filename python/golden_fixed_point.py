"""
golden_fixed_point.py — Mô phỏng bit-accurate số học Fixed-Point Q1.6 (INT8)
khớp tuyệt đối từng phép dịch bit và độ rộng bit với kiến trúc Verilog RTL
của dự án OMR_CNN_FPGA (Cyclone IV EP4CE6E22C8N).

Đặc tả scale & độ rộng bit:
  - Input pixel_in      : unsigned [7:0]   (scale 2^8)
  - Weights / Bias      : signed   [7:0]   (Q1.6, scale 2^6, hex bù 2)
  - Conv2D MAC          : signed   [19:0]  (scale 2^14)
  - Conv2D + Bias       : Acc_1 + (bias_1 << 8), signed [20:0] (scale 2^14)
  - ReLU + Requant      : max(0, (Sum_1 + 128) >> 8), unsigned [11:0] (scale 2^6)
  - MaxPool 2x2 (s=2)   : unsigned [11:0]  (scale 2^6), Flatten NCHW (196 phần tử)
  - FC MAC + Bias       : sum(f_j * W_2) + (bias_2 << 6), signed [25:0] (scale 2^12)
  - ArgMax              : unsigned [1:0]   (0: filled, 1: empty, 2: crossed, 3: faint)

Cách chạy kiểm tra 1 ảnh test:
    .\\venv\\Scripts\\python.exe golden_fixed_point.py --mem-dir . --sample test_sample_class_0.mem
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

CLASS_NAMES = ["filled", "empty", "crossed", "faint"]


def load_hex_uint8(path: Path, expected_len: int = 256) -> np.ndarray:
    """Đọc file .hex / .mem unsigned 8-bit (2 ký tự hex/dòng)."""
    with path.open("r", encoding="utf-8") as f:
        vals = [int(line.strip(), 16) for line in f if line.strip()]
    if len(vals) != expected_len:
        raise ValueError(f"{path.name}: cần {expected_len} dòng, tìm thấy {len(vals)}")
    return np.array(vals, dtype=np.int64)


def load_hex_int8(path: Path, expected_len: int) -> np.ndarray:
    """Đọc file .mem signed 8-bit bù 2 (2 ký tự hex/dòng) -> int64 trong [-128, 127]."""
    raw = load_hex_uint8(path, expected_len=expected_len)
    return np.where(raw >= 128, raw - 256, raw).astype(np.int64)


def load_mem_weights(mem_dir: Path) -> Dict[str, np.ndarray]:
    """Nạp đầy đủ 4 file trọng số/bias .mem từ thư mục chỉ định."""
    conv_w = load_hex_int8(mem_dir / "conv_weights.mem", 4 * 1 * 3 * 3).reshape(4, 3, 3)
    conv_b = load_hex_int8(mem_dir / "conv_bias.mem", 4)
    fc_w = load_hex_int8(mem_dir / "fc_weights.mem", 4 * 196).reshape(4, 196)
    fc_b = load_hex_int8(mem_dir / "fc_bias.mem", 4)
    return {"conv_w": conv_w, "conv_b": conv_b, "fc_w": fc_w, "fc_b": fc_b}


def infer_fixed_point(
    pixel_img_16x16: np.ndarray,
    weights: Dict[str, np.ndarray],
    check_bitwidths: bool = True,
) -> Tuple[int, np.ndarray, Dict[str, int]]:
    """
    Chạy suy luận bit-accurate trên 1 ảnh 16x16 uint8.
    Trả về: (pred_class, logits_int64[4], telemetry_bitwidths).
    """
    img = np.asarray(pixel_img_16x16, dtype=np.int64).reshape(16, 16)
    conv_w = weights["conv_w"]  # (4, 3, 3) int64 in [-128, 127]
    conv_b = weights["conv_b"]  # (4,)
    fc_w = weights["fc_w"]      # (4, 196)
    fc_b = weights["fc_b"]      # (4,)

    # --- Layer 1: Conv2D (valid 3x3 -> 4x14x14) ---
    acc1 = np.zeros((4, 14, 14), dtype=np.int64)
    for f in range(4):
        for r in range(14):
            for c in range(14):
                patch = img[r : r + 3, c : c + 3]
                acc1[f, r, c] = int(np.sum(patch * conv_w[f]))

    # Bias alignment: scale 2^6 << 8 -> 2^14
    sum1 = acc1 + (conv_b[:, None, None] << 8)

    # ReLU + Requant with Rounding: max(0, (Sum_1 + 128) >>> 8) -> unsigned [11:0]
    requant = (sum1 + 128) >> 8
    relu_out = np.maximum(0, requant)

    # --- Layer 2: MaxPool2D (2x2, stride=2 -> 4x7x7) ---
    pool_out = relu_out.reshape(4, 7, 2, 7, 2).max(axis=(2, 4))

    # Flatten theo đúng thứ tự NCHW (filter 0 [7x7] -> filter 1 -> filter 2 -> filter 3)
    flat = pool_out.reshape(196)

    # --- Layer 3: FC (196 -> 4) ---
    # f_j (scale 2^6) * W_2 (scale 2^6) -> scale 2^12; bias_2 (scale 2^6) << 6 -> scale 2^12
    logits = (fc_w @ flat) + (fc_b << 6)
    pred = int(np.argmax(logits))

    telemetry = {
        "acc1_min": int(acc1.min()),
        "acc1_max": int(acc1.max()),
        "sum1_min": int(sum1.min()),
        "sum1_max": int(sum1.max()),
        "relu_max": int(relu_out.max()),
        "logit_min": int(logits.min()),
        "logit_max": int(logits.max()),
    }

    if check_bitwidths:
        if not (-524288 <= telemetry["acc1_min"] and telemetry["acc1_max"] <= 524287):
            raise OverflowError(f"Tràn signed [19:0] tại Conv MAC: {telemetry['acc1_min']}..{telemetry['acc1_max']}")
        if not (-1048576 <= telemetry["sum1_min"] and telemetry["sum1_max"] <= 1048575):
            raise OverflowError(f"Tràn signed [20:0] tại Conv+Bias: {telemetry['sum1_min']}..{telemetry['sum1_max']}")
        if telemetry["relu_max"] > 4095:
            raise OverflowError(f"Tràn unsigned [11:0] tại ReLU+Requant: max={telemetry['relu_max']}")
        if not (-33554432 <= telemetry["logit_min"] and telemetry["logit_max"] <= 33554431):
            raise OverflowError(f"Tràn signed [25:0] tại FC Logits: {telemetry['logit_min']}..{telemetry['logit_max']}")

    return pred, logits, telemetry


def main() -> None:
    parser = argparse.ArgumentParser(description="Mô phỏng bit-accurate Q1.6 INT8 cho OMR_CNN_FPGA.")
    parser.add_argument("--mem-dir", type=Path, default=Path("."), help="Thư mục chứa 4 file *_weights.mem / *_bias.mem")
    parser.add_argument("--sample", type=Path, default=None, help="File ảnh 16x16 (.hex/.mem) cần kiểm tra")
    args = parser.parse_args()

    weights = load_mem_weights(args.mem_dir)

    if args.sample is not None:
        img = load_hex_uint8(args.sample, 256).reshape(16, 16)
        pred, logits, tel = infer_fixed_point(img, weights, check_bitwidths=True)
        print(f"Sample   : {args.sample}")
        print(f"Logits   : {logits.tolist()} (signed 26-bit, scale 2^12)")
        print(f"Predicted: class {pred} ({CLASS_NAMES[pred]}) | 2'b{pred:02b}")
        print(f"Bitwidths: {tel}")
    else:
        # Mặc định kiểm tra 4 file test_sample_class_0..3.mem trong mem-dir
        correct = 0
        for cls_id in range(4):
            p = args.mem_dir / f"test_sample_class_{cls_id}.mem"
            if not p.exists():
                continue
            img = load_hex_uint8(p, 256).reshape(16, 16)
            pred, logits, _ = infer_fixed_point(img, weights, check_bitwidths=True)
            ok = pred == cls_id
            correct += int(ok)
            status = "PASS" if ok else "FAIL"
            print(
                f"[{status}] {p.name} | GT={cls_id} ({CLASS_NAMES[cls_id]:7s}) "
                f"| Pred={pred} ({CLASS_NAMES[pred]:7s}) | Logits={logits.tolist()}"
            )
        print(f"Tổng kết test_sample_class_0..3: {correct}/4")


if __name__ == "__main__":
    main()