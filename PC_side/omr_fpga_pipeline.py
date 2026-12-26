#!/usr/bin/env python3
"""End-to-end OMR PC Pipeline:
1. Crop & name every bubble by template position (Script 1 verbatim)
2. Normalize each crop to 16x16 8-bit inverted ink intensity (Script 2 verbatim)
3. Stream framed packets to the EP4CE6E22 FPGA over UART and render visual comparisons

Usage:
    python omr_fpga_pipeline.py photo.jpg --port COM3 [-o output] [-t template.jpg]
"""
import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import serial

# ==================== SCRIPT 1 CONFIG (VERBATIM) ====================
SIZE = 36          # crop width/height in template pixels (bubble is about 27)
TEMPLATE_W = 1557  # layout numbers below assume this template width
SPLIT = 730        # template row between the header and the answer area

# ==================== SCRIPT 2 CONFIG ====================
IMG_SIZE = 16
PAD_PX = 8         # zero-pad each side of 36x36 ink crop -> 52x52 before 16x16 (~5/8 bubble ratio)
NOISE_THRESH = 19  # suppress faint paper grain / shadow below this ink value (0..255)

# ==================== FPGA UART PROTOCOL CONFIG =====================
SYNC_REQ = 0xAA
SYNC_ACK = 0x55
DEFAULT_BAUD = 115200
FPGA_CLK_MHZ = 50.0
FPGA_COMPUTE_CYCLES = 9621.0

CLASS_NAMES = ["Filled", "Empty", "Crossed", "Faint"]
CLASS_COLORS_BGR = {
    0: (40, 190, 40),    # Filled  -> Green
    1: (160, 160, 160),  # Empty   -> Gray
    2: (40, 40, 230),    # Crossed -> Red
    3: (0, 165, 255),    # Faint   -> Orange
}


# ====================================================================
# PART 1: EXACT FUNCTIONS FROM SCRIPT 1 (CROP & POSITION NAMING)
# ====================================================================
def read(path):
    # np.fromfile + imdecode also works with non-ASCII paths on Windows
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Cannot read image: {path}")
    return img


def write(path, img):
    cv2.imencode(path.suffix, img)[1].tofile(str(path))


def find_squares(gray, thresh=80):
    """Solid black registration squares: (cx, cy, width)."""
    _, t = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY_INV)
    found = []
    for c in cv2.findContours(t, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if 15 <= w <= 60 and 15 <= h <= 60 and 0.7 < w / h < 1.4 \
                and cv2.contourArea(c) / (w * h) > 0.75:
            found.append((x + w / 2, y + h / 2, w))
    return found


def find_circles(template):
    """Printed circles on the (red-ink) blank template: (cx, cy)."""
    sat = cv2.cvtColor(template, cv2.COLOR_BGR2HSV)[:, :, 1]
    _, t = cv2.threshold(sat, 60, 255, cv2.THRESH_BINARY)
    found = []
    for c in cv2.findContours(t, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if 20 <= w <= 34 and 20 <= h <= 34 and abs(w - h) <= 3 \
                and cv2.contourArea(c) / (w * h) > 0.7:
            p = (x + w / 2, y + h / 2)
            if all(abs(p[0] - q[0]) > 8 or abs(p[1] - q[1]) > 8 for q in found):
                found.append(p)
    return found


def clusters(values, gap=12):
    """Group sorted 1-D coordinates; returns the centre of each group."""
    groups = []
    for v in sorted(values):
        if groups and v - groups[-1][-1] <= gap:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [float(np.mean(g)) for g in groups]


def nearest(value, centres):
    return int(np.argmin([abs(value - c) for c in centres]))


def build_layout(circles):
    """Name every bubble: list of (folder, filename, block_id, x, y)."""
    out = []

    def pick(x0, x1, y0, y1, expected):
        pts = [p for p in circles if x0 <= p[0] < x1 and y0 <= p[1] < y1]
        if len(pts) != expected:
            sys.exit(f"Template problem: expected {expected} bubbles, got {len(pts)}")
        return pts

    # candidate number (8 columns) and exam code (4 columns); the x limits
    # leave out the printed 0-9 row labels on either side
    for folder, x0, x1, ncol in (("so_bao_danh", 1045, 1320, 8), ("ma_de", 1345, 1480, 4)):
        pts = pick(x0, x1, 190, 660, ncol * 10)
        cols, rows = clusters([p[0] for p in pts]), clusters([p[1] for p in pts])
        for x, y in pts:
            out.append((folder, f"cot_{nearest(x, cols)+1}_so_{nearest(y, rows)}",
                        folder, x, y))

    # Part I: 4 blocks of 10 questions, choices A-D
    xs = (130, 440, 780, 1120, 1440)
    for b in range(4):
        pts = pick(xs[b], xs[b+1], 800, 1200, 40)
        cols, rows = clusters([p[0] for p in pts]), clusters([p[1] for p in pts])
        for x, y in pts:
            q = b * 10 + nearest(y, rows) + 1
            out.append(("phan_1", f"cau_{q:02d}_{'ABCD'[nearest(x, cols)]}",
                        f"p1_{b}", x, y))

    # Part II: 8 questions, items a-d, Dung / Sai
    for b in range(4):
        pts = pick(xs[b], xs[b+1], 1330, 1490, 16)
        cols, rows = clusters([p[0] for p in pts]), clusters([p[1] for p in pts])
        for x, y in pts:
            c = nearest(x, cols)
            out.append(("phan_2",
                        f"cau_{b*2 + c//2 + 1}_{'abcd'[nearest(y, rows)]}_{('dung','sai')[c%2]}",
                        f"p2_{b}", x, y))

    # Part III: 6 numeric answers, 4 character positions each
    edges = (125, 343, 561, 778, 996, 1214, 1432)
    for q in range(6):
        pts = pick(edges[q], edges[q+1], 1640, 2100, 43)
        cols, rows = clusters([p[0] for p in pts]), clusters([p[1] for p in pts])
        for x, y in pts:
            r = nearest(y, rows)
            sym = "dau_tru" if r == 0 else "dau_phay" if r == 1 else f"so_{r-2}"
            out.append(("phan_3", f"cau_{q+1}_cot_{nearest(x, cols)+1}_{sym}",
                        f"p3_{q}", x, y))
    return out


def coarse_homography(template, photo, y0, y1, search_to=None):
    """SIFT match of one part of the sheet: rotation, scale and perspective."""
    sift = cv2.SIFT_create(8000)
    g1 = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    part = np.zeros_like(g1)          # use only this part of the template
    part[y0:y1] = 255
    k1, d1 = sift.detectAndCompute(g1, part)
    where = None
    if search_to:                     # photo already levelled: look only up here
        where = np.zeros_like(g2)
        where[:search_to] = 255
    k2, d2 = sift.detectAndCompute(g2, where)
    if d2 is None:
        return None
    good = [m[0] for m in cv2.BFMatcher().knnMatch(d1, d2, k=2)
            if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    best = {}
    for m in sorted(good, key=lambda m: m.distance):
        best.setdefault(tuple(np.round(k2[m.trainIdx].pt).astype(int)), m)
    good = list(best.values())
    if len(good) < 12:
        return None
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    if search_to:       # already levelled: an affine correction is all we need
        A, mask = cv2.estimateAffine2D(src, dst, ransacReprojThreshold=8.0,
                                       maxIters=10000, confidence=0.999)
        H = None if A is None else np.vstack([A, [0, 0, 1]])
    else:
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0,
                                     maxIters=10000, confidence=0.999)
    if H is None or mask.sum() < 12:
        return None
    if not 0.2 < np.linalg.det(H[:2, :2] / H[2, 2]) < 5:
        return None
    return H


def match_markers(warped, markers, reach):
    """Find each template square near its expected place in the warped photo."""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    cand = []
    for level in (60, 90, 120):
        _, t = cv2.threshold(gray, level, 255, cv2.THRESH_BINARY)
        t = cv2.morphologyEx(t, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cand += [(x, y) for x, y, w in find_squares(t, 128) if 15 < w < 60]
    src, dst = [], []
    for x, y, _ in markers:
        if not cand:
            break
        best = min(cand, key=lambda p: np.hypot(p[0] - x, p[1] - y))
        if np.hypot(best[0] - x, best[1] - y) < reach:
            src.append((x, y))
            dst.append(best)
    return np.array(src, float).reshape(-1, 2), np.array(dst, float).reshape(-1, 2)


def tps(src, values, query, smooth=1e-3):
    """Thin-plate spline: interpolate the marker offsets (paper bend)."""
    def k(a, b):
        r2 = ((a[:, None] - b[None]) ** 2).sum(-1)
        return 0.5 * r2 * np.log(r2 + 1e-12)
    s = 1000.0
    a, q, n = src / s, query / s, len(src)
    P = np.hstack([np.ones((n, 1)), a])
    L = np.block([[k(a, a) + smooth * np.eye(n), P], [P.T, np.zeros((3, 3))]])
    w = np.linalg.solve(L, np.vstack([values, np.zeros((3, 2))]))
    return k(q, a) @ w[:n] + np.hstack([np.ones((len(q), 1)), q]) @ w[n:]


def rectify_part(photo, template, markers, y0, y1, label, guide=None):
    """Redraw rows y0..y1 of the template from the photo."""
    H = coarse_homography(template, photo, y0, y1) if guide is None else None
    if guide is not None:
        h0, w0 = template.shape[:2]
        pad = 200
        guide = guide @ np.array([[1, 0, -pad], [0, 1, -pad], [0, 0, 1]], float)
        level = cv2.warpPerspective(photo, guide, (w0 + 2*pad, h0 + 2*pad),
                                    flags=cv2.WARP_INVERSE_MAP,
                                    borderValue=(255, 255, 255))
        fix = coarse_homography(template, level, y0, y1, search_to=y1 + 2*pad)
        H = None if fix is None else guide @ fix
    if H is None:
        sys.exit(f"Could not find the {label} of the sheet in this photo.")
    h, w = template.shape[:2]
    mine = [m for m in markers if y0 <= m[1] < y1]

    def warp(H):
        return cv2.warpPerspective(photo, H, (w, h), flags=cv2.WARP_INVERSE_MAP,
                                   borderValue=(255, 255, 255))

    found = {}
    for reach in (30, 30, 40, 40, 50, 50, 60, 60):
        src, dst = match_markers(warp(H), mine, reach)
        if len(src):
            dst = cv2.perspectiveTransform(dst[:, None], H)[:, 0]
        for key, point in zip(map(tuple, src), dst):
            if key not in found and all(np.linalg.norm(point - q) > 10
                                        for q in found.values()):
                found[key] = point
        if len(found) >= 6:
            keys = np.array(list(found))
            fit = cv2.findHomography(keys, np.array([found[tuple(k)] for k in keys]),
                                     cv2.RANSAC, 10.0)[0]
            H = H if fit is None else fit
    src = np.array(list(found), float).reshape(-1, 2)
    dst = np.array(list(found.values()), float).reshape(-1, 2)
    if len(dst):
        dst = cv2.perspectiveTransform(dst[:, None], np.linalg.inv(H))[:, 0]
    if len(src) < 0.75 * len(mine):
        sys.exit(f"{label}: only {len(src)}/{len(mine)} black squares found. "
                 "Retake the photo with the whole sheet visible and in focus.")

    step = 8
    gx, gy = np.meshgrid(np.arange(0, w + step, step), np.arange(y0, y1 + step, step))
    grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)
    off = tps(src, dst - src, grid).reshape(*gx.shape, 2).astype(np.float32)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32),
                         np.arange(y0, y1, dtype=np.float32))
    off = cv2.remap(off, xx / step, (yy - y0) / step, cv2.INTER_LINEAR)
    pts = np.dstack([xx + off[..., 0], yy + off[..., 1]]).astype(np.float32)
    m = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(y1 - y0, w, 2)
    return cv2.remap(photo, m[..., 0], m[..., 1], cv2.INTER_CUBIC,
                     borderValue=(255, 255, 255)), len(src), H


def rectify(photo, template, markers):
    """Return the photo redrawn in template coordinates, plus marker count."""
    body, n2, H = rectify_part(photo, template, markers, SPLIT, template.shape[0],
                               "answer area")
    top, n1, _ = rectify_part(photo, template, markers, 0, SPLIT, "header", guide=H)
    return np.vstack([top, body]), n1 + n2


def refine(rect, layout):
    """Snap each block of bubbles onto the printed rings actually in the photo."""
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 12).astype(np.float32)
    ring = np.zeros((33, 33), np.float32)
    cv2.circle(ring, (16, 16), 13, 255, 2)
    R = 8
    shifts = []
    for *_, x, y in layout:
        cx, cy = int(round(x)), int(round(y))
        roi = dark[cy-16-R:cy+17+R, cx-16-R:cx+17+R]
        res = cv2.matchTemplate(roi, ring, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        shifts.append((cx + loc[0] - R - x, cy + loc[1] - R - y, score))
    shifts = np.array(shifts)
    centres = np.array([(x, y) for *_, x, y in layout])
    blocks = np.array([item[2] for item in layout])
    for b in np.unique(blocks):
        idx = np.where(blocks == b)[0]
        A = np.hstack([centres[idx], np.ones((len(idx), 1))])
        use = shifts[idx, 2] > 0.35
        if use.sum() < 6:
            continue
        for _ in range(3):
            coef = np.linalg.lstsq(A[use], shifts[idx][use, :2], rcond=None)[0]
            err = np.linalg.norm(A @ coef - shifts[idx, :2], axis=1)
            keep = (err < 2.5) & (shifts[idx, 2] > 0.35)
            if keep.sum() < 6:
                break
            use = keep
        centres[idx] += A @ coef
    return centres


# ====================================================================
# PART 2: EXACT TRANSFORMATION FROM SCRIPT 2 (16x16 GRAY / .HEX)
# ====================================================================
def process_image_gray(
    img: Image.Image,
    pad_px: int = PAD_PX,
    noise_thresh: int = NOISE_THRESH,
) -> np.ndarray:
    """Returns 16x16 uint8 array (0 = clean paper, 255 = dark ink).

    Normalizes and inverts on the raw 36x36 crop first, zero-pads by `pad_px`
    per side (36x36 -> 52x52 when pad_px=8) to match the trained dataset's
    ~5/8 bubble-to-frame scale without grabbing neighboring rows, then resizes
    to 16x16.
    """
    # 1. Convert raw crop to grayscale float32 BEFORE resizing
    arr = np.array(img.convert("L"), dtype=np.float32)

    # 2. Lighting normalization: estimate local paper brightness (90th percentile)
    paper_white = np.percentile(arr, 90)
    if paper_white > 10:  # avoid division by zero on corrupted black images
        arr = (arr / paper_white) * 255.0
    arr = np.clip(arr, 0, 255)

    # 3. Invert so ink = high value (1..255), paper background = low value (~0)
    ink = 255.0 - arr

    # 4. Suppress faint paper grain / shadow noise (values < noise_thresh become 0)
    ink[ink < noise_thresh] = 0.0

    # 5. Zero-pad ink crop so resized bubble diameter/side matches ~5/8 (10/16 px)
    if pad_px > 0:
        ink = np.pad(ink, pad_px, mode="constant", constant_values=0.0)

    # 6. Resize to 16x16 and suppress minor Lanczos halo noise
    pil_ink = Image.fromarray(np.round(ink).astype(np.uint8)).resize(
        (IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS
    )
    out = np.array(pil_ink, dtype=np.uint8)
    out[out < noise_thresh] = 0

    return out


def gray_to_hex(gray_arr: np.ndarray) -> list[str]:
    """Exports 256 bytes (row-major) for Verilog $readmemh"""
    return [f"{val:02X}" for val in gray_arr.flatten()]


# ====================================================================
# PART 3: SYSTEM GLUE (PC <-> FPGA UART + VISUAL COMPARISON OUTPUTS)
# ====================================================================
def open_fpga_serial(
    port: str,
    baud: int = DEFAULT_BAUD,
    timeout: float = 1.0,
) -> serial.Serial:
    """Opens FPGA USB-UART in 8N2 mode and flushes the RTL framing FSM.

    Why 8N2 (2 stop bits)?
      The Intel UP RS-232 IP (`altera_up_rs232_counters.v`) uses
      `BAUD_TICK_COUNT = 434` (435 cycles/bit at 50 MHz, 87.00 us per 10-bit
      frame vs. 86.81 us ideal 115200 8N1). Using 2 stop bits adds an extra
      stop-bit guard interval so continuous 259-byte bursts never drop trailing
      bytes without modifying RTL.
    """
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
    # Flush RTL FSM out of S_PIXELS back to S_WAIT_SYNC if a prior session aborted
    ser.write(b"\x00" * 300)
    ser.flush()
    time.sleep(0.05)
    ser.reset_input_buffer()
    return ser


def send_bubble_stop_and_wait(
    ser: serial.Serial,
    bubble_id: int,
    ink_arr: np.ndarray,
    max_retries: int = 3,
):
    """Transmits [0xAA, ID_HI, ID_LO, P[0..255]] (259B) and blocks for 4B ACK."""
    assert ink_arr.shape == (IMG_SIZE, IMG_SIZE) and ink_arr.dtype == np.uint8
    id_hi = (bubble_id >> 8) & 0xFF
    id_lo = bubble_id & 0xFF
    packet = bytes([SYNC_REQ, id_hi, id_lo]) + ink_arr.tobytes()

    for attempt in range(1, max_retries + 1):
        ser.reset_input_buffer()
        t0 = time.perf_counter()
        ser.write(packet)
        ser.flush()
        resp = ser.read(4)
        rtt_ms = (time.perf_counter() - t0) * 1000.0

        if (
            len(resp) == 4
            and resp[0] == SYNC_ACK
            and resp[1] == id_hi
            and resp[2] == id_lo
            and resp[3] <= 3
        ):
            return int(resp[3]), rtt_ms, attempt - 1

        # Re-sync RTL framing FSM before retrying
        ser.write(b"\x00" * 300)
        ser.flush()
        time.sleep(0.05)
        ser.reset_input_buffer()

    raise TimeoutError(f"FPGA failed to ACK bubble_id={bubble_id} after {max_retries} retries")


def render_outputs(
    root: Path,
    rect: np.ndarray,
    grid_overlay: np.ndarray,
    records: list[dict],
    fpga_compute_ms: float,
):
    """Saves OpenCV alignment check, FPGA prediction overlay, crop audit grid, and CSV."""
    # 1. OpenCV Grid Alignment check (from Script 1)
    write(root / "kiem_tra_grid.jpg", grid_overlay)

    # 2. Full-Sheet FPGA Prediction Overlay (matches returned predictions to (x, y))
    pred_overlay = rect.copy()
    r_vis = 13
    for rec in records:
        pred = rec["fpga_pred"]
        cx, cy = int(round(rec["x"])), int(round(rec["y"]))
        color = CLASS_COLORS_BGR[pred]
        if pred == 1:  # Empty -> subtle center dot
            cv2.circle(pred_overlay, (cx, cy), 3, color, -1)
        elif pred == 2:  # Crossed -> Red X
            r = max(6, r_vis - 2)
            cv2.line(pred_overlay, (cx - r, cy - r), (cx + r, cy + r), color, 2)
            cv2.line(pred_overlay, (cx - r, cy + r), (cx + r, cy - r), color, 2)
        else:  # Filled (Green F) or Faint (Orange ?)
            cv2.circle(pred_overlay, (cx, cy), r_vis, color, 2)
            tag = "F" if pred == 0 else "?"
            cv2.putText(pred_overlay, tag, (cx - 5, cy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    write(root / "sheet_prediction_overlay.png", pred_overlay)

    # 3. Side-by-Side Crop Audit Grid ("Actual 16x16 Crop vs. FPGA Label")
    cols = 10
    cell_w, cell_h = 118, 86
    rows = max(1, (len(records) + cols - 1) // cols)
    audit_grid = np.full((rows * cell_h, cols * cell_w, 3), 245, dtype=np.uint8)

    for idx, rec in enumerate(records):
        r_idx, c_idx = divmod(idx, cols)
        x0, y0 = c_idx * cell_w, r_idx * cell_h
        pred = rec["fpga_pred"]
        # Invert back (255 - ink_arr) so dark ink looks natural to human eyes
        visual = 255 - rec["ink_arr"]
        vis_up = cv2.resize(visual, (48, 48), interpolation=cv2.INTER_NEAREST)
        audit_grid[y0 + 6 : y0 + 54, x0 + 35 : x0 + 83] = cv2.cvtColor(vis_up, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(audit_grid, (x0 + 34, y0 + 5), (x0 + 84, y0 + 55), CLASS_COLORS_BGR[pred], 2)
        short_tag = f"{rec['name'][-11:]}:{CLASS_NAMES[pred][:4]}"
        cv2.putText(audit_grid, short_tag, (x0 + 4, y0 + 73),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.31, (20, 20, 20), 1)

    write(root / "bubble_audit_grid.png", audit_grid)

    # 4. Export Per-Bubble Telemetry & Position Lookup CSV
    csv_path = root / "fpga_omr_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "bubble_id", "folder", "name", "x", "y",
            "fpga_pred", "pred_name", "rtt_ms", "fpga_compute_ms", "retries"
        ])
        for rec in records:
            writer.writerow([
                rec["bubble_id"],
                rec["folder"],
                rec["name"],
                round(rec["x"], 1),
                round(rec["y"], 1),
                rec["fpga_pred"],
                CLASS_NAMES[rec["fpga_pred"]],
                f"{rec['rtt_ms']:.3f}",
                f"{fpga_compute_ms:.4f}",
                rec["retries"],
            ])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("photos", nargs="+", help="Input test paper photo(s)")
    ap.add_argument("-p", "--port", default="COM3", help="FPGA USB-UART port (e.g., COM3)")
    ap.add_argument("-b", "--baud", type=int, default=DEFAULT_BAUD, help="UART baud rate (default: 115200)")
    ap.add_argument("-o", "--out", default="output", help="Output folder")
    ap.add_argument("-t", "--template", default=str(Path(__file__).with_name("template.jpg")))
    ap.add_argument("--pad", type=int, default=PAD_PX,
                    help=f"Zero-padding px per side on 36x36 ink crop before resizing to 16x16 (default: {PAD_PX})")
    ap.add_argument("--noise-thresh", type=int, default=NOISE_THRESH,
                    help=f"Paper noise/shadow cutoff threshold 0..255 (default: {NOISE_THRESH})")
    ap.add_argument("--save-hex", action="store_true", help="Also export 256-byte .hex files for RTL debug")
    ap.add_argument("--dry-run", action="store_true", help="Skip UART hardware and test preprocessing only")
    args = ap.parse_args()

    template = read(args.template)
    if template.shape[1] != TEMPLATE_W:
        sys.exit(f"Use the original template ({TEMPLATE_W} px wide).")
    markers = find_squares(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY))
    layout = build_layout(find_circles(template))

    fpga_compute_ms = (FPGA_COMPUTE_CYCLES / (FPGA_CLK_MHZ * 1e6)) * 1000.0

    for path in map(Path, args.photos):
        t_prep0 = time.perf_counter()
        rect, nmark = rectify(read(path), template, markers)
        centres = refine(rect, layout)

        root = Path(args.out) / path.stem
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True, exist_ok=True)
        if args.save_hex:
            (root / "hex").mkdir(parents=True, exist_ok=True)

        grid_overlay = rect.copy()
        records = []

        # Step 1 + Step 2 in memory: crop each bubble by position & convert to 16x16 uint8
        for bubble_id, ((folder, name, *_), (x, y)) in enumerate(zip(layout, centres)):
            crop = cv2.getRectSubPix(rect, (SIZE, SIZE), (float(x), float(y)))
            cv2.rectangle(
                grid_overlay,
                (int(x) - SIZE // 2, int(y) - SIZE // 2),
                (int(x) + SIZE // 2, int(y) + SIZE // 2),
                (0, 180, 0),
                1,
            )

            # Bridge OpenCV BGR crop -> PIL Image -> process_image_gray() with zero-padding
            pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            ink_arr = process_image_gray(pil_crop, pad_px=args.pad, noise_thresh=args.noise_thresh)

            if args.save_hex:
                hex_bytes = gray_to_hex(ink_arr)
                with open(root / "hex" / f"{bubble_id:03d}_{folder}_{name}.hex", "w") as f:
                    f.write("\n".join(hex_bytes) + "\n")

            records.append({
                "bubble_id": bubble_id,
                "folder": folder,
                "name": name,
                "x": float(x),
                "y": float(y),
                "ink_arr": ink_arr,
                "fpga_pred": 1,
                "rtt_ms": 0.0,
                "retries": 0,
            })

        prep_ms = (time.perf_counter() - t_prep0) * 1000.0
        print(f"{path.name}: {len(records)} bubbles cropped & normalized in {prep_ms:.1f} ms "
              f"({nmark}/{len(markers)} squares matched)")
        if nmark < len(markers):
            print(f"  WARNING: some squares were missed, check {root / 'kiem_tra_grid.jpg'}")

        # Step 3: Stream all 602 bubbles to FPGA and receive predictions
        total_retries = 0
        t_uart0 = time.perf_counter()
        if not args.dry_run:
            with open_fpga_serial(args.port, baud=args.baud) as ser:
                for rec in records:
                    pred, rtt_ms, retries = send_bubble_stop_and_wait(
                        ser, rec["bubble_id"], rec["ink_arr"]
                    )
                    rec["fpga_pred"] = pred
                    rec["rtt_ms"] = rtt_ms
                    rec["retries"] = retries
                    total_retries += retries
        uart_wall_s = time.perf_counter() - t_uart0

        render_outputs(root, rect, grid_overlay, records, fpga_compute_ms)

        if not args.dry_run:
            avg_rtt = sum(r["rtt_ms"] for r in records) / max(1, len(records))
            print(f"  FPGA UART done in {uart_wall_s:.2f}s ({len(records)/max(uart_wall_s,1e-6):.1f} bubbles/s) | "
                  f"Avg RTT: {avg_rtt:.2f} ms | Pure CNN: {fpga_compute_ms:.4f} ms | Retries: {total_retries}")
        print(f"  Saved comparison outputs to: {root.resolve()}")


if __name__ == "__main__":
    main()