"""
train_real_dataset.py — Huấn luyện mô hình CNN siêu nhẹ OMR_CNN_Baseline (828 tham số)
trên dữ liệu ô đáp án thật 4 lớp, lượng tử hóa sang số dấu phẩy tĩnh Q1.6 INT8, xuất
file .mem cho phần cứng FPGA (Cyclone IV EP4CE6E22C8N) và đối chiếu độ chính xác
giữa Float32 (PyTorch) với Fixed-Point INT8 (bit-accurate giống hệt mạch RTL).

Luồng hoạt động chính (6 bước):
    1. Đọc toàn bộ ảnh 16x16 dạng file .hex từ 4 thư mục lớp (filled, empty, crossed, faint).
    2. Chia tập dữ liệu theo tỷ lệ phân tầng (Stratified) 70% Train / 15% Val / 15% Test.
    3. Huấn luyện mạng CNN 828 tham số bằng PyTorch (có tăng cường dữ liệu và bù mất cân bằng lớp).
    4. Trong lúc train, luôn kẹp trọng số vào [-1.95, +1.95] để không bị tràn khi chuyển sang Q1.6 INT8.
    5. Lượng tử hóa trọng số tốt nhất sang Q1.6 INT8 và xuất các file .mem cho ModelSim / Quartus.
    6. Đánh giá đối chiếu Float32 vs INT8 trên tập Test (15%), kiểm tra tràn bit và vẽ biểu đồ báo cáo.

Cách chạy trên Windows venv của dự án:
    # Cách 1: Truyền 1 thư mục gộp (script tự chia 70% Train / 15% Val / 15% Test)
    .\\venv\\Scripts\\python.exe train_real_dataset.py ^
        --data-dir "F:\\HUST-o-F\\VHDL-2026.1\\Project cuoi ky\\data\\bubble_16x16_aligned" ^
        --out-dir "outputs_real_v1"

    # Cách 2: Truyền thư mục đã chia sẵn 3 tập con train / val / test
    .\\venv\\Scripts\\python.exe train_real_dataset.py ^
        --split-dir "F:\\HUST-o-F\\VHDL-2026.1\\Project cuoi ky\\data\\bubble_16x16_split_v2" ^
        --out-dir "outputs_real_v2"
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from golden_fixed_point import CLASS_NAMES, infer_fixed_point, load_mem_weights

# --------------------------------------------------------------------
# CẤU HÌNH ĐỊNH DẠNG SỐ & NHÃN LỚP (PHẢI KHỚP VỚI PHẦN CỨNG FPGA)
# --------------------------------------------------------------------
# Định dạng Q1.6 INT8 có tổng cộng 8 bit có dấu: 1 bit dấu + 1 bit nguyên + 6 bit lẻ.
# Hệ số nhân = 2^6 = 64. Dải biểu diễn: [-128/64, +127/64] = [-2.0, +1.984375].
SCALE_FACTOR = 64.0  # Q1.6 (2^6)

# Ánh xạ tên thư mục lớp sang mã số 0..3.
# Quy ước này khớp trực tiếp với đầu ra 2 bit class_out[1:0] trên mạch Verilog:
#   0 (00): filled  — ô tô đậm hợp lệ
#   1 (01): empty   — ô bỏ trống
#   2 (10): crossed — ô bị gạch chéo/bỏ
#   3 (11): faint   — ô tô mờ / tẩy chưa sạch
CLASS_TO_IDX = {"filled": 0, "empty": 1, "crossed": 2, "faint": 3}


class OMRCNNBaseline(nn.Module):
    """Kiến trúc CNN cố định 828 tham số thiết kế riêng cho Intel Cyclone IV EP4CE6E22C8N.

    Sơ đồ luồng dữ liệu & kích thước tensor (Batch B, Kênh C, Cao H, Rộng W):
        Input       : (B, 1, 16, 16)  — ảnh xám đảo màu 16x16 (0=giấy, 255=mực)
        conv1 (3x3) : (B, 4, 14, 14)  — 4 bộ lọc trích cạnh/vòng/nét gạch; 4*(1*3*3) + 4 bias = 40 tham số
        relu        : (B, 4, 14, 14)  — giữ giá trị >= 0, khớp tầng ReLU trong conv_pool.v
        pool (2x2)  : (B, 4, 7, 7)    — gộp cực đại giảm nửa kích thước (không tốn tham số)
        reshape     : (B, 196)        — duỗi phẳng theo thứ tự NCHW (4*7*7=196), khớp fc_argmax.v
        fc1         : (B, 4)          — 4 điểm số (logit) cho 4 lớp; 196*4 + 4 bias = 788 tham số
        Tổng cộng   : 40 + 788 = 828 tham số (vừa khít bộ nhớ/tài nguyên nhỏ của EP4CE6).
    """

    def __init__(self) -> None:
        super().__init__()
        # Tầng tích chập: 1 kênh vào -> 4 bản đồ đặc trưng, kernel 3x3
        self.conv1 = nn.Conv2d(1, 4, kernel_size=3, stride=1, padding=0, bias=True)
        # Hàm kích hoạt phi tuyến: biến mọi số âm thành 0
        self.relu = nn.ReLU()
        # Lấy giá trị lớn nhất trong mỗi ô 2x2 để giảm kích thước dữ liệu
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        # Fully Connected: ánh xạ 196 đặc trưng sang 4 điểm logit của 4 lớp.
        self.fc1 = nn.Linear(4 * 7 * 7, 4, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        # Duỗi tensor 4x7x7 -> vector 196 theo thứ tự kênh -> hàng -> cột (NCHW).
        x = x.reshape(x.size(0), -1)  # NCHW flatten (196)
        x = self.fc1(x)
        # Không đặt Softmax ở đây vì CrossEntropyLoss của PyTorch đã tự tính sẵn,
        # còn trên FPGA chỉ cần tìm lớp có logit lớn nhất (ArgMax).
        return x


def load_hex_array(path: Path) -> np.ndarray:
    """Đọc 1 file ảnh .hex (256 dòng hex 00..FF) và chuyển thành mảng 16x16 uint8.

    Quy ước giá trị pixel (đã đảo thang xám từ bước tiền xử lý):
        0   = nền giấy trắng (không có mực)
        255 = nét mực rất đậm
    """
    with path.open("r", encoding="utf-8") as f:
        vals = [int(line.strip(), 16) for line in f if line.strip()]
    if len(vals) != 256:
        raise ValueError(f"{path}: cần 256 dòng hex, gặp {len(vals)}")
    return np.array(vals, dtype=np.uint8).reshape(16, 16)


def load_dataset(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, List[Path]]:
    """Quét 4 thư mục con (filled, empty, crossed, faint) và gom toàn bộ ảnh .hex thành bộ dữ liệu.

    Trả về:
        images : mảng (N, 16, 16) uint8 chứa toàn bộ N ảnh
        labels : mảng (N,) int64 chứa nhãn số 0..3 tương ứng
        paths  : danh sách đường dẫn file gốc để tiện kiểm tra/đối chiếu
    """
    images: List[np.ndarray] = []
    labels: List[int] = []
    paths: List[Path] = []

    for cls_name, cls_idx in CLASS_TO_IDX.items():
        cls_dir = data_dir / cls_name
        if not cls_dir.exists():
            raise FileNotFoundError(f"Thiếu thư mục lớp '{cls_name}': {cls_dir}")
        files = sorted(cls_dir.glob("*.hex"))
        if not files:
            raise FileNotFoundError(f"Không có file .hex trong {cls_dir}")
        for p in files:
            images.append(load_hex_array(p))
            labels.append(cls_idx)
            paths.append(p)

    return np.stack(images, axis=0), np.array(labels, dtype=np.int64), paths


def stratified_split(
    labels: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chia Stratified 70% Train / 15% Val / 15% Test thuần NumPy (không cần sklearn).

    Chức năng:
        - Chia riêng trong từng lớp để cả 3 tập Train/Val/Test đều giữ đúng tỷ lệ 4 lớp
          (rất quan trọng khi số lượng mẫu giữa các lớp không đều nhau).
        - Dùng seed cố định (mặc định 42) để mỗi lần chạy lại đều ra đúng cùng 1 tập Test,
          đảm bảo so sánh công bằng giữa Float32, INT8 Python, ModelSim và FPGA thật.
    """
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []

    for cls_id in range(4):
        idx = np.where(labels == cls_id)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_val = max(1, (n - n_train) // 2)
        train_idx.append(idx[:n_train])
        val_idx.append(idx[n_train : n_train + n_val])
        test_idx.append(idx[n_train + n_val :])

    return (
        np.concatenate(train_idx),
        np.concatenate(val_idx),
        np.concatenate(test_idx),
    )


class OMRHexDataset(Dataset):
    """Lớp đóng gói dữ liệu theo chuẩn PyTorch Dataset để nạp vào DataLoader theo từng batch.

    Nhiệm vụ:
        - Khi augment=True (chỉ dùng cho tập Train): biến đổi nhẹ ảnh để model tổng quát tốt hơn
          và chống học vẹt (overfitting) trên ảnh thực tế.
        - Khi augment=False (dùng cho Val/Test): giữ nguyên ảnh gốc để đánh giá khách quan.
        - Chuẩn hóa pixel từ [0..255] sang khoảng [0.0..1.0] theo đúng quy ước chia 2^8 của FPGA.
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False) -> None:
        self.images = images  # (N, 16, 16) uint8
        self.labels = labels  # (N,) int64
        self.augment = augment

    def __len__(self) -> int:
        """Trả về tổng số mẫu ảnh trong tập này."""
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Lấy 1 cặp (tensor ảnh 1x16x16, nhãn số nguyên 0..3) tại vị trí idx."""
        img = self.images[idx].astype(np.float32)

        if self.augment:
            # 1. Dịch nguyên pixel nhẹ ±1 px để chịu sai số căn tâm thực tế khi cắt ô từ phiếu chụp.
            dx = int(np.random.randint(-1, 2))
            dy = int(np.random.randint(-1, 2))
            if dx != 0 or dy != 0:
                shifted = np.zeros_like(img)
                sx0, sx1 = max(0, -dx), min(16, 16 - dx)
                sy0, sy1 = max(0, -dy), min(16, 16 - dy)
                dx0, dy0 = max(0, dx), max(0, dy)
                shifted[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = img[sy0:sy1, sx0:sx1]
                img = shifted

            # 2. Lật ngang ngẫu nhiên (50%) vì ô tròn/gạch chéo vẫn giữ nguyên ý nghĩa khi lật ngang.
            if np.random.rand() < 0.5:
                img = np.fliplr(img).copy()

            # 3. Biến thiên độ đậm mực nhẹ (±10%) để mô phỏng lực tô bút khác nhau và ánh sáng chụp.
            scale = float(np.random.uniform(0.90, 1.10))
            img = np.clip(img * scale, 0.0, 255.0)

        # Chia cho 256.0 (= 2^8) thay vì 255.0 để khớp tuyệt đối với mạch FPGA:
        # trên phần cứng Verilog, phép chia 256 chỉ là dịch phải 8 bit (>>> 8), không tốn mạch chia!
        # unsqueeze(0) thêm chiều kênh C=1 để tạo tensor shape (1, 16, 16).
        tensor = torch.from_numpy(img / 256.0).unsqueeze(0)
        return tensor, int(self.labels[idx])


# --------------------------------------------------------------------
# NHÓM HÀM LƯỢNG TỬ HÓA & XUẤT FILE BỘ NHỚ (.MEM) CHO VERILOG/FPGA
# --------------------------------------------------------------------
def quantize_to_int8_q16(arr: np.ndarray) -> np.ndarray:
    """Chuyển trọng số/bias từ số thực Float32 sang số nguyên có dấu 8-bit định dạng Q1.6.

    Công thức: q = clip(round(arr * 64), -128, 127).
    """
    q = np.round(arr * SCALE_FACTOR).astype(np.int64)
    return np.clip(q, -128, 127)


def write_int8_mem(arr: np.ndarray, path: Path) -> None:
    """Ghi mảng INT8 có dấu ra file text .hex (mỗi dòng 1 byte 2 ký tự hex).

    Phép toán (int(v) & 0xFF) giúp biểu diễn các số âm theo chuẩn bù 2 (two's complement),
    ví dụ -1 -> FF, -64 -> C0, để lệnh $readmemh trong Verilog nạp trực tiếp vào ROM/RAM.
    """
    flat = arr.reshape(-1)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for v in flat:
            u8 = int(v) & 0xFF
            f.write(f"{u8:02X}\n")


def write_uint8_mem(arr: np.ndarray, path: Path) -> None:
    """Ghi mảng ảnh uint8 không dấu (0..255) ra file .mem để testbench ModelSim đọc vào."""
    flat = np.clip(arr, 0, 255).astype(np.uint8).reshape(-1)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for v in flat:
            f.write(f"{int(v):02X}\n")


def export_model_to_mem(model: OMRCNNBaseline, out_dir: Path) -> None:
    """Trích xuất toàn bộ 828 tham số của mô hình, lượng tử hóa Q1.6 và lưu ra 4 file .mem.

    Danh sách file xuất (được dùng bởi golden_fixed_point.py, ModelSim và Quartus):
        - conv_weights.mem : 36 trọng số Conv2D (4 filter x 1 kênh x 3 x 3)
        - conv_bias.mem    : 4 hệ số bias Conv2D
        - fc_weights.mem   : 784 trọng số FC (4 lớp x 196 đầu vào)
        - fc_bias.mem      : 4 hệ số bias FC
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    conv_w = quantize_to_int8_q16(model.conv1.weight.detach().cpu().numpy())
    conv_b = quantize_to_int8_q16(model.conv1.bias.detach().cpu().numpy())
    fc_w = quantize_to_int8_q16(model.fc1.weight.detach().cpu().numpy())
    fc_b = quantize_to_int8_q16(model.fc1.bias.detach().cpu().numpy())

    write_int8_mem(conv_w, out_dir / "conv_weights.mem")
    write_int8_mem(conv_b, out_dir / "conv_bias.mem")
    write_int8_mem(fc_w, out_dir / "fc_weights.mem")
    write_int8_mem(fc_b, out_dir / "fc_bias.mem")


# --------------------------------------------------------------------
# NHÓM HÀM ĐÁNH GIÁ ĐỘ CHÍNH XÁC & VẼ BIỂU ĐỒ CHO BÁO CÁO
# --------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, np.ndarray, Dict[str, Dict[str, float]]]:
    """Tính độ chính xác tổng (Accuracy), ma trận nhầm lẫn 4x4 và Precision/Recall/F1 từng lớp."""
    # cm[hàng=nhãn thật, cột=nhãn dự đoán]
    cm = np.zeros((4, 4), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    acc = float((y_true == y_pred).mean())
    per_class: Dict[str, Dict[str, float]] = {}
    for c, name in enumerate(CLASS_NAMES):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class[name] = {"precision": prec, "recall": rec, "f1": f1, "support": int(cm[c, :].sum())}
    return acc, cm, per_class


def plot_confusion_matrices(
    cm_float: np.ndarray, acc_float: float, cm_int8: np.ndarray, acc_int8: float, out_path: Path
) -> None:
    """Vẽ song song 2 ma trận nhầm lẫn (Float32 PyTorch vs Q1.6 INT8 FPGA) để đưa vào báo cáo."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=160)
    configs = [
        (axes[0], cm_float, f"Float32 PyTorch (Acc = {acc_float * 100:.2f}%)", "Blues"),
        (axes[1], cm_int8, f"Fixed-Point Q1.6 INT8 FPGA (Acc = {acc_int8 * 100:.2f}%)", "Greens"),
    ]
    for ax, cm, title, cmap in configs:
        ax.imshow(cm, cmap=cmap)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(CLASS_NAMES, fontsize=9)
        ax.set_yticklabels(CLASS_NAMES, fontsize=9)
        ax.set_xlabel("Predicted", fontsize=9.5)
        ax.set_ylabel("Ground Truth", fontsize=9.5)
        thresh = cm.max() * 0.5 if cm.max() > 0 else 1
        for i in range(4):
            for j in range(4):
                color = "white" if cm[i, j] > thresh else "black"
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history: Dict[str, List[float]], out_path: Path) -> None:
    """Vẽ biểu đồ Loss và Accuracy của tập Train / Val qua từng epoch để theo dõi hội tụ."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=160)

    ax1.plot(epochs, history["train_loss"], label="Train Loss", linewidth=1.8)
    ax1.plot(epochs, history["val_loss"], label="Val Loss", linewidth=1.8)
    ax1.set_title("Loss theo Epoch", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, [x * 100 for x in history["train_acc"]], label="Train Acc (%)", linewidth=1.8)
    ax2.plot(epochs, [x * 100 for x in history["val_acc"]], label="Val Acc (%)", linewidth=1.8)
    ax2.set_title("Accuracy theo Epoch", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 102)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Hàm điều phối toàn bộ quy trình từ đọc dữ liệu -> huấn luyện -> xuất .mem -> kiểm chứng."""
    # [Bước 1] Đọc tham số dòng lệnh và cố định random seed để tái lập kết quả
    parser = argparse.ArgumentParser(description="Huấn luyện OMR_CNN_Baseline 4 lớp & đo Float32 vs INT8 Q1.6.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Thư mục dataset gộp 4 lớp (script tự chia 70/15/15)")
    parser.add_argument("--split-dir", type=Path, default=None, help="Thư mục đã chia sẵn 3 thư mục con: train, val, test")
    parser.add_argument("--train-dir", type=Path, default=None, help="Thư mục Train riêng (dùng kèm --val-dir)")
    parser.add_argument("--val-dir", type=Path, default=None, help="Thư mục Validation riêng (dùng kèm --train-dir)")
    parser.add_argument("--test-dir", type=Path, default=None, help="Thư mục Test riêng (tùy chọn; mặc định dùng --val-dir nếu bỏ trống)")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs_real_v1"), help="Thư mục lưu model, .mem và báo cáo")
    parser.add_argument("--epochs", type=int, default=80, help="Số epoch huấn luyện (mặc định: 80)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (mặc định: 32)")
    parser.add_argument("--lr", type=float, default=3e-3, help="Learning rate ban đầu (mặc định: 3e-3)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # [Bước 2] Đọc bộ ảnh .hex theo chế độ người dùng chọn:
    #   - Nếu truyền --split-dir hoặc (--train-dir, --val-dir): nạp trực tiếp từng tập đã chia sẵn.
    #   - Nếu truyền --data-dir: nạp 1 thư mục gộp và chia phân tầng 70% Train / 15% Val / 15% Test.
    if args.split_dir is not None or (args.train_dir is not None and args.val_dir is not None):
        tr_dir = args.train_dir if args.train_dir is not None else (args.split_dir / "train")
        va_dir = args.val_dir if args.val_dir is not None else (args.split_dir / "val")
        te_dir = args.test_dir if args.test_dir is not None else (
            (args.split_dir / "test") if (args.split_dir is not None and (args.split_dir / "test").exists()) else va_dir
        )
        tr_imgs, tr_lbls, _ = load_dataset(tr_dir)
        va_imgs, va_lbls, _ = load_dataset(va_dir)
        te_imgs, te_lbls, _ = load_dataset(te_dir)

        images = np.concatenate([tr_imgs, va_imgs, te_imgs], axis=0)
        labels = np.concatenate([tr_lbls, va_lbls, te_lbls], axis=0)
        n_tr_tot = len(tr_lbls)
        n_va_tot = len(va_lbls)
        train_idx = np.arange(0, n_tr_tot)
        val_idx = np.arange(n_tr_tot, n_tr_tot + n_va_tot)
        test_idx = np.arange(n_tr_tot + n_va_tot, len(labels))
        print(f"Chế độ thư mục chia sẵn: train={tr_dir} | val={va_dir} | test={te_dir}")
    elif args.data_dir is not None:
        images, labels, _ = load_dataset(args.data_dir)
        train_idx, val_idx, test_idx = stratified_split(labels, 0.70, 0.15, seed=args.seed)
    else:
        parser.error("Cần truyền --data-dir, hoặc --split-dir, hoặc cả --train-dir và --val-dir.")

    print("=== THỐNG KÊ DATASET 4 LỚP ===")
    for cid, cname in enumerate(CLASS_NAMES):
        n_tr = int((labels[train_idx] == cid).sum())
        n_va = int((labels[val_idx] == cid).sum())
        n_te = int((labels[test_idx] == cid).sum())
        print(f"  Class {cid} ({cname:7s}): tổng={n_tr+n_va+n_te:4d} | Train={n_tr:3d} | Val={n_va:3d} | Test={n_te:3d}")

    # Chỉ bật augment=True cho tập Train; Val và Test giữ nguyên ảnh thật
    train_ds = OMRHexDataset(images[train_idx], labels[train_idx], augment=True)
    val_ds = OMRHexDataset(images[val_idx], labels[val_idx], augment=False)
    test_ds = OMRHexDataset(images[test_idx], labels[test_idx], augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    # [Bước 3] Tính trọng số lớp (Class-weighted loss) để bù mất cân bằng số mẫu
    # Ví dụ lớp 'filled' ít mẫu hơn 'empty' -> gán phạt lớn hơn nếu đoán sai lớp ít mẫu.
    train_counts = np.bincount(labels[train_idx], minlength=4).astype(np.float32)
    class_weights = train_counts.sum() / (4.0 * np.maximum(train_counts, 1.0))
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights))

    # [Bước 4] Khởi tạo mô hình, bộ tối ưu AdamW và lịch giảm learning rate theo đường cosin
    model = OMRCNNBaseline()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Tổng tham số OMR_CNN_Baseline: {n_params} (chuẩn 828)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_state = None

    # [Bước 5] Vòng lặp huấn luyện & đánh giá sau mỗi epoch
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss, tr_ok, tr_tot = 0.0, 0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad()          # Xóa gradient cũ
            logits = model(xb)             # Lan truyền xuôi
            loss = criterion(logits, yb)   # Tính độ lỗi
            loss.backward()                # Lan truyền ngược tính gradient
            optimizer.step()               # Cập nhật trọng số

            # Hardware-aware weight clamping:
            # Kẹp trọng số vào [-1.95, +1.95] ngay trong lúc train để khớp dải Q1.6 INT8 [-2.0, +1.984].
            # Nhờ vậy khi xuất sang FPGA sẽ không bị cắt ngọn mạnh và giảm sai số lượng tử hóa về ~0%.
            with torch.no_grad():
                for p in model.parameters():
                    p.clamp_(-1.95, 1.95)

            tr_loss += float(loss.item()) * yb.size(0)
            tr_ok += int((logits.argmax(dim=1) == yb).sum().item())
            tr_tot += int(yb.size(0))

        # Giảm nhẹ learning rate sau mỗi epoch theo lịch CosineAnnealingLR
        scheduler.step()

        # Đánh giá nhanh trên tập Validation (tắt tính gradient để chạy nhanh và không sửa trọng số)
        model.eval()
        va_loss, va_ok, va_tot = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss += float(loss.item()) * yb.size(0)
                va_ok += int((logits.argmax(dim=1) == yb).sum().item())
                va_tot += int(yb.size(0))

        tr_acc = tr_ok / max(1, tr_tot)
        va_acc = va_ok / max(1, va_tot)
        history["train_loss"].append(tr_loss / max(1, tr_tot))
        history["val_loss"].append(va_loss / max(1, va_tot))
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        # Lưu lại bản trọng số có độ chính xác Validation cao nhất (checkpoint tốt nhất)
        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"Train Loss={history['train_loss'][-1]:.4f}, Acc={tr_acc*100:.2f}% | "
                f"Val Loss={history['val_loss'][-1]:.4f}, Acc={va_acc*100:.2f}%"
            )

    # [Bước 6] Nạp lại trọng số tốt nhất, lưu model PyTorch (.pth) và xuất file .mem cho FPGA
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out_dir / "model_real.pth")
    export_model_to_mem(model, args.out_dir)

    # Xuất 4 mẫu test thật đại diện cho từng lớp (từ tập Test) để testbench ModelSim kiểm tra nhanh
    for cid in range(4):
        cls_test_positions = np.where(labels[test_idx] == cid)[0]
        if len(cls_test_positions) > 0:
            sample_img = images[test_idx[cls_test_positions[0]]]
            write_uint8_mem(sample_img, args.out_dir / f"test_sample_class_{cid}.mem")

    # [Bước 7] Đánh giá đối chiếu trên tập Test (15% dữ liệu chưa từng thấy khi train)
    # --- 7a. Đánh giá Float32 (chuẩn phần mềm PyTorch) ---
    y_true = labels[test_idx]
    preds_float: List[int] = []
    with torch.no_grad():
        for xb, _ in test_loader:
            preds_float.extend(model(xb).argmax(dim=1).cpu().numpy().tolist())
    y_pred_float = np.array(preds_float, dtype=np.int64)
    acc_float, cm_float, rep_float = compute_metrics(y_true, y_pred_float)

    # --- 7b. Đánh giá Bit-Accurate Fixed-Point INT8 Q1.6 (mô phỏng đúng số bit phần cứng FPGA) ---
    # Đồng thời kiểm tra không xảy ra tràn bit ở đầu ra ReLU (12-bit unsigned <= 4095)
    # và đầu ra Logit FC (26-bit signed: |logit| <= 33,554,431).
    mem_weights = load_mem_weights(args.out_dir)
    preds_int8: List[int] = []
    max_relu_seen = 0
    max_logit_abs = 0
    for img in images[test_idx]:
        pred_i, _, tel = infer_fixed_point(img, mem_weights, check_bitwidths=True)
        preds_int8.append(pred_i)
        max_relu_seen = max(max_relu_seen, tel["relu_max"])
        max_logit_abs = max(max_logit_abs, abs(tel["logit_min"]), abs(tel["logit_max"]))
    y_pred_int8 = np.array(preds_int8, dtype=np.int64)
    acc_int8, cm_int8, rep_int8 = compute_metrics(y_true, y_pred_int8)

    # In báo cáo đối chiếu tổng hợp và chi tiết từng lớp
    print("\n================ KẾT QUẢ TẬP TEST (HELD-OUT 15%) ================")
    print(f"Float32 PyTorch Accuracy        : {acc_float * 100:.2f}% ({int((y_true == y_pred_float).sum())}/{len(y_true)})")
    print(f"Fixed-Point Q1.6 INT8 Accuracy  : {acc_int8 * 100:.2f}% ({int((y_true == y_pred_int8).sum())}/{len(y_true)})")
    print(f"Chênh lệch lượng tử hóa (Delta) : {(acc_int8 - acc_float) * 100:+.2f}%")
    print(f"Kiểm tra tràn bit FPGA          : PASS (ReLU max={max_relu_seen}/4095, |Logit| max={max_logit_abs}/33554431)")

    print("\nChi tiết từng lớp (Fixed-Point INT8 FPGA):")
    print(f"{'Lớp':10s} | {'Precision':>9s} | {'Recall':>9s} | {'F1-Score':>9s} | {'Support':>7s}")
    for cname in CLASS_NAMES:
        m = rep_int8[cname]
        print(
            f"{cname:10s} | {m['precision']*100:8.2f}% | {m['recall']*100:8.2f}% | "
            f"{m['f1']*100:8.2f}% | {m['support']:7d}"
        )

    print("\nConfusion Matrix (Fixed-Point INT8 — hàng=GT, cột=Pred):")
    print("          " + " ".join(f"{c:>7s}" for c in CLASS_NAMES))
    for i, cname in enumerate(CLASS_NAMES):
        print(f"{cname:9s} " + " ".join(f"{int(cm_int8[i, j]):7d}" for j in range(4)))

    # Lưu 2 biểu đồ trực quan (ma trận nhầm lẫn & đường cong học) để chèn vào báo cáo
    plot_confusion_matrices(cm_float, acc_float, cm_int8, acc_int8, args.out_dir / "confusion_matrix_float_vs_int8.png")
    plot_training_curves(history, args.out_dir / "training_curves.png")
    print(f"\nĐã lưu toàn bộ model, file .mem và biểu đồ vào: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()