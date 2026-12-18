"""
fpga_uart_demo.py — Giao tiếp PC <-> Cyclone IV EP4CE6E22C8N qua UART (115200 bps, 8N2)
để kiểm chứng suy luận CNN thời gian thực trên phần cứng FPGA thật (`rtl/fpga_top.v`).

Giao thức khung bản tin (theo `rtl/fpga_top.v`):
  - PC -> FPGA (259 bytes): [0xAA, ID_HI, ID_LO, pixel_0 .. pixel_255]
  - FPGA -> PC (4 bytes)  : [0x55, ID_HI, ID_LO, class_out] (class_out in 0..3)

Lưu ý kỹ thuật về chuẩn 8N2 (2 stop bits):
  IP Intel UP RS-232 (`uart_sys`) dùng `BAUD_TICK_COUNT = 434` (tức 435 chu kỳ/bit ở 50 MHz,
  tương đương 87.00 us/frame 10-bit, nhỉnh hơn 86.81 us của chuẩn 115200 8N1).
  Khi truyền 259 byte liên tục từ PC bằng 8N2 (2 stop bits), mỗi byte có khoảng nghỉ dư ~8.7 us
  để bộ thu RTL thoát trạng thái bận sạch sẽ trước start bit kế tiếp mà không cần sửa RTL.

Ví dụ chạy demo (tại thư mục gốc dự án):
  1) Kiểm tra nhanh 4 mẫu đại diện:
     .\\venv\\Scripts\\python.exe python\\fpga_uart_demo.py --port COM7 --mode 4samples
  2) Benchmark toàn bộ 329 ảnh tập Test trên kit FPGA thật:
     .\\venv\\Scripts\\python.exe python\\fpga_uart_demo.py --port COM7 --mode batch
  3) Kiểm tra 1 file .hex bất kỳ do giảng viên chọn:
     .\\venv\\Scripts\\python.exe python\\fpga_uart_demo.py --port COM7 --sample weights\\test_sample_class_0.mem
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import serial

from golden_fixed_point import CLASS_NAMES, infer_fixed_point, load_hex_uint8, load_mem_weights


def open_fpga_port(port: str, baud: int = 115200, timeout: float = 1.0) -> serial.Serial:
    """Mở cổng COM chuẩn 8N2 và xả sạch FSM nếu còn kẹt từ phiên trước."""
    ser = serial.Serial(
        port=port,
        baudrate=baud,
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_TWO,
        timeout=timeout,
        write_timeout=timeout,
    )
    ser.dtr = False
    ser.rts = False
    time.sleep(0.05)
    # Gửi 300 byte 0x00 để đảm bảo fpga_top thoát S_PIXELS về S_WAIT_SYNC nếu bị ngắt giữa chừng
    ser.write(b"\x00" * 300)
    ser.flush()
    time.sleep(0.05)
    ser.reset_input_buffer()
    return ser


def infer_on_fpga(
    ser: serial.Serial,
    pixels_u8: np.ndarray,
    req_id: int,
    retries: int = 1,
) -> Tuple[int, float, int]:
    """
    Gửi 1 ảnh 16x16 (256 bytes) xuống FPGA và đọc phản hồi 4 bytes.
    Trả về: (pred_class, roundtrip_ms, retry_count).
    """
    flat = np.asarray(pixels_u8, dtype=np.uint8).reshape(256)
    id_hi = (req_id >> 8) & 0xFF
    id_lo = req_id & 0xFF
    packet = bytes([0xAA, id_hi, id_lo]) + flat.tobytes()

    last_err: Exception | None = None
    for attempt in range(retries + 1):
        ser.reset_input_buffer()
        t0 = time.perf_counter()
        ser.write(packet)
        ser.flush()
        resp = ser.read(4)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if len(resp) != 4:
            last_err = TimeoutError(f"ID={req_id}: nhận {len(resp)}/4 bytes (resp={resp.hex(' ')})")
        elif resp[0] != 0x55 or resp[1] != id_hi or resp[2] != id_lo or resp[3] > 3:
            last_err = ValueError(
                f"ID={req_id}: sai định dạng phản hồi {resp.hex(' ')} "
                f"(kỳ vọng 55 {id_hi:02x} {id_lo:02x} 00..03)"
            )
        else:
            return int(resp[3]), elapsed_ms, attempt

        # Nếu lỗi tạm thời, xả lại đường truyền trước khi thử lại
        ser.write(b"\x00" * 300)
        ser.flush()
        time.sleep(0.05)
        ser.reset_input_buffer()

    assert last_err is not None
    raise last_err


def run_4samples(ser: serial.Serial, mem_dir: Path) -> None:
    weights = load_mem_weights(mem_dir)
    passed = 0
    print("=== KIỂM CHỨNG 4 MẪU ĐẠI DIỆN TRÊN KIT CYCLONE IV ===")
    for cls_id in range(4):
        p = mem_dir / f"test_sample_class_{cls_id}.mem"
        img = load_hex_uint8(p, 256)
        py_pred, logits, _ = infer_fixed_point(img, weights, check_bitwidths=True)
        fpga_pred, rtt_ms, n_retry = infer_on_fpga(ser, img.astype(np.uint8), req_id=cls_id)
        ok = (fpga_pred == py_pred) and (fpga_pred == cls_id)
        passed += int(ok)
        tag = "PASS" if ok else "FAIL"
        print(
            f"[{tag}] {p.name} | GT={cls_id} ({CLASS_NAMES[cls_id]:7s}) "
            f"| Py={py_pred} | FPGA={fpga_pred} ({CLASS_NAMES[fpga_pred]:7s}) "
            f"| RTT={rtt_ms:5.2f} ms | retries={n_retry} | GoldenLogits={logits.tolist()}"
        )
    print(f"Tổng kết 4 mẫu: {passed}/4 PASSED")


def run_single(ser: serial.Serial, mem_dir: Path, sample_path: Path) -> None:
    weights = load_mem_weights(mem_dir)
    img = load_hex_uint8(sample_path, 256)
    py_pred, logits, _ = infer_fixed_point(img, weights, check_bitwidths=True)
    fpga_pred, rtt_ms, n_retry = infer_on_fpga(ser, img.astype(np.uint8), req_id=1)
    match = "EXACT MATCH" if fpga_pred == py_pred else "MISMATCH"
    print(f"File       : {sample_path}")
    print(f"Py Golden  : class {py_pred} ({CLASS_NAMES[py_pred]}) | Logits={logits.tolist()}")
    print(f"FPGA UART  : class {fpga_pred} ({CLASS_NAMES[fpga_pred]}) | 2'b{fpga_pred:02b} | RTT={rtt_ms:.2f} ms (retries={n_retry})")
    print(f"Parity     : {match}")


def run_batch(
    ser: serial.Serial,
    mem_dir: Path,
    csv_path: Path,
    out_csv: Path | None,
) -> None:
    weights = load_mem_weights(mem_dir)
    name_to_id = {name: i for i, name in enumerate(CLASS_NAMES)}

    with csv_path.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    total = len(rows)
    match_py = 0
    correct_gt = 0
    total_retries = 0
    rtts: List[float] = []
    cm = np.zeros((4, 4), dtype=np.int64)
    out_records: List[List[object]] = []

    print(f"=== CHẠY BENCHMARK {total} ẢNH HELD-OUT TEST TRÊN FPGA THẬT ===")
    t_wall_start = time.perf_counter()

    for idx, row in enumerate(rows, 1):
        img_path = Path(row["full_path"])
        gt_cls = name_to_id[row["gt_class"].strip()]
        img = load_hex_uint8(img_path, 256)
        py_pred, _, _ = infer_fixed_point(img, weights, check_bitwidths=True)

        fpga_pred, rtt_ms, n_retry = infer_on_fpga(ser, img.astype(np.uint8), req_id=idx)
        total_retries += n_retry
        rtts.append(rtt_ms)

        is_parity = int(fpga_pred == py_pred)
        is_correct = int(fpga_pred == gt_cls)
        match_py += is_parity
        correct_gt += is_correct
        cm[gt_cls, fpga_pred] += 1

        if fpga_pred != py_pred:
            print(
                f"[PARITY MISMATCH] #{idx} {img_path.name}: "
                f"GT={gt_cls} | Py={py_pred} | FPGA={fpga_pred}"
            )

        out_records.append(
            [
                idx,
                img_path.name,
                CLASS_NAMES[gt_cls],
                CLASS_NAMES[py_pred],
                CLASS_NAMES[fpga_pred],
                is_parity,
                is_correct,
                f"{rtt_ms:.3f}",
                n_retry,
            ]
        )

        if idx % 50 == 0 or idx == total:
            print(
                f"  Tiến độ {idx:3d}/{total} | Parity={match_py}/{idx} "
                f"| Acc={100.0 * correct_gt / idx:5.2f}% | Avg RTT={np.mean(rtts):.2f} ms"
            )

    wall_s = time.perf_counter() - t_wall_start

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "stt",
                    "filename",
                    "gt_class",
                    "py_int8_pred",
                    "fpga_hw_pred",
                    "bit_exact_match",
                    "correct",
                    "rtt_ms",
                    "retries",
                ]
            )
            w.writerows(out_records)

    print("\n================ KẾT QUẢ PHẦN CỨNG THẬT (EP4CE6E22C8N) ================")
    print(f"Tổng ảnh đã kiểm chứng           : {total}")
    print(f"Bit-Exact Parity (FPGA == Py)    : {match_py}/{total} ({100.0 * match_py / total:.2f}%)")
    print(f"FPGA Hardware Accuracy           : {correct_gt}/{total} ({100.0 * correct_gt / total:.2f}%)")
    print(f"Số lần retry UART                : {total_retries}")
    print(
        f"Round-Trip Time (min/avg/max)    : "
        f"{np.min(rtts):.2f} / {np.mean(rtts):.2f} / {np.max(rtts):.2f} ms"
    )
    print(f"Tổng thời gian chạy lô (329 ảnh) : {wall_s:.2f} s ({total / wall_s:.1f} bubbles/s qua UART)")

    print("\nChi tiết từng lớp (FPGA Hardware):")
    print(f"{'Lớp':10s} | {'Precision':>9s} | {'Recall':>9s} | {'F1-Score':>9s} | {'Support':>7s}")
    for c, cname in enumerate(CLASS_NAMES):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        sup = int(cm[c, :].sum())
        print(f"{cname:10s} | {prec*100:8.2f}% | {rec*100:8.2f}% | {f1*100:8.2f}% | {sup:7d}")

    print("\nConfusion Matrix (FPGA Hardware — hàng=GT, cột=Pred):")
    print("          " + " ".join(f"{c:>7s}" for c in CLASS_NAMES))
    for i, cname in enumerate(CLASS_NAMES):
        print(f"{cname:9s} " + " ".join(f"{int(cm[i, j]):7d}" for j in range(4)))
    if out_csv is not None:
        print(f"\nĐã xuất log chi tiết ra: {out_csv.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo & benchmark FPGA OMR_CNN_FPGA qua UART (115200 8N2).")
    parser.add_argument("--port", default="COM7", help="Tên cổng COM (mặc định: COM7)")
    parser.add_argument("--baud", type=int, default=115200, help="Tốc độ baud (mặc định: 115200)")
    parser.add_argument(
        "--mode",
        choices=["4samples", "batch", "single"],
        default="4samples",
        help="Chế độ chạy: 4samples | batch | single",
    )
    parser.add_argument("--mem-dir", type=Path, default=Path("weights"), help="Thư mục chứa *.mem")
    parser.add_argument("--csv", type=Path, default=Path("weights/test_results.csv"), help="File CSV danh sách 329 ảnh Test")
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("report/fpga_hw_test_329.csv"),
        help="File CSV lưu kết quả phần cứng",
    )
    parser.add_argument("--sample", type=Path, default=None, help="Đường dẫn file .hex/.mem nếu chạy 1 mẫu")
    args = parser.parse_args()

    mode = "single" if args.sample is not None else args.mode
    with open_fpga_port(args.port, baud=args.baud) as ser:
        if mode == "4samples":
            run_4samples(ser, args.mem_dir)
        elif mode == "single":
            assert args.sample is not None
            run_single(ser, args.mem_dir, args.sample)
        else:
            run_batch(ser, args.mem_dir, args.csv, args.out_csv)


if __name__ == "__main__":
    main()
