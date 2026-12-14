"""
train_real_dataset.py — Huấn luyện OMR_CNN_Baseline (828 tham số) trên dữ liệu thật 4 lớp
đã căn tâm, lượng tử hóa Q1.6 INT8, xuất file .mem và đo đối chiếu độ chính xác
Float32 vs Fixed-Point INT8 bit-accurate.

Cách chạy trên Windows venv của dự án:
    .\\venv\\Scripts\\python.exe train_real_dataset.py ^
        --data-dir "F:\\HUST-o-F\\VHDL-2026.1\\Project cuoi ky\\data\\bubble_16x16_aligned" ^
        --out-dir "outputs_real_v1"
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

SCALE_FACTOR = 64.0  # Q1.6 (2^6)
CLASS_TO_IDX = {"filled": 0, "empty": 1, "crossed": 2, "faint": 3}


class OMRCNNBaseline(nn.Module):
    """Kiến trúc cố định 828 tham số cho Intel Cyclone IV EP4CE6E22C8N."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, kernel_size=3, stride=1, padding=0, bias=True)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(4 * 7 * 7, 4, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.reshape(x.size(0), -1)  # NCHW flatten (196)
        x = self.fc1(x)
        return x


def load_hex_array(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8") as f:
        vals = [int(line.strip(), 16) for line in f if line.strip()]
    if len(vals) != 256:
        raise ValueError(f"{path}: cần 256 dòng hex, gặp {len(vals)}")
    return np.array(vals, dtype=np.uint8).reshape(16, 16)


def load_dataset(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, List[Path]]:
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
    """Chia Stratified 70% Train / 15% Val / 15% Test thuần NumPy (không cần sklearn)."""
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
    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False) -> None:
        self.images = images  # (N, 16, 16) uint8
        self.labels = labels  # (N,) int64
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = self.images[idx].astype(np.float32)

        if self.augment:
            # 1. Dịch nguyên pixel nhẹ ±1 px để chịu sai số căn tâm thực tế
            dx = int(np.random.randint(-1, 2))
            dy = int(np.random.randint(-1, 2))
            if dx != 0 or dy != 0:
                shifted = np.zeros_like(img)
                sx0, sx1 = max(0, -dx), min(16, 16 - dx)
                sy0, sy1 = max(0, -dy), min(16, 16 - dy)
                dx0, dy0 = max(0, dx), max(0, dy)
                shifted[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = img[sy0:sy1, sx0:sx1]
                img = shifted

            # 2. Lật ngang ngẫu nhiên (50%)
            if np.random.rand() < 0.5:
                img = np.fliplr(img).copy()

            # 3. Biến thiên độ đậm mực nhẹ (±10%)
            scale = float(np.random.uniform(0.90, 1.10))
            img = np.clip(img * scale, 0.0, 255.0)

        # Quy ước chuẩn hóa train float [0.0, 1.0] (tương ứng scale 2^8 trên FPGA)
        tensor = torch.from_numpy(img / 256.0).unsqueeze(0)
        return tensor, int(self.labels[idx])


def quantize_to_int8_q16(arr: np.ndarray) -> np.ndarray:
    q = np.round(arr * SCALE_FACTOR).astype(np.int64)
    return np.clip(q, -128, 127)


def write_int8_mem(arr: np.ndarray, path: Path) -> None:
    flat = arr.reshape(-1)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for v in flat:
            u8 = int(v) & 0xFF
            f.write(f"{u8:02X}\n")


def write_uint8_mem(arr: np.ndarray, path: Path) -> None:
    flat = np.clip(arr, 0, 255).astype(np.uint8).reshape(-1)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for v in flat:
            f.write(f"{int(v):02X}\n")


def export_model_to_mem(model: OMRCNNBaseline, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    conv_w = quantize_to_int8_q16(model.conv1.weight.detach().cpu().numpy())
    conv_b = quantize_to_int8_q16(model.conv1.bias.detach().cpu().numpy())
    fc_w = quantize_to_int8_q16(model.fc1.weight.detach().cpu().numpy())
    fc_b = quantize_to_int8_q16(model.fc1.bias.detach().cpu().numpy())

    write_int8_mem(conv_w, out_dir / "conv_weights.mem")
    write_int8_mem(conv_b, out_dir / "conv_bias.mem")
    write_int8_mem(fc_w, out_dir / "fc_weights.mem")
    write_int8_mem(fc_b, out_dir / "fc_bias.mem")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, np.ndarray, Dict[str, Dict[str, float]]]:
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
    parser = argparse.ArgumentParser(description="Huấn luyện OMR_CNN_Baseline 4 lớp & đo Float32 vs INT8 Q1.6.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Thư mục dataset đã căn tâm (gồm filled, empty, crossed, faint)")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs_real_v1"), help="Thư mục lưu model, .mem và báo cáo")
    parser.add_argument("--epochs", type=int, default=80, help="Số epoch huấn luyện (mặc định: 80)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (mặc định: 32)")
    parser.add_argument("--lr", type=float, default=3e-3, help="Learning rate ban đầu (mặc định: 3e-3)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    images, labels, _ = load_dataset(args.data_dir)
    train_idx, val_idx, test_idx = stratified_split(labels, 0.70, 0.15, seed=args.seed)

    print("=== THỐNG KÊ DATASET 4 LỚP ===")
    for cid, cname in enumerate(CLASS_NAMES):
        n_tr = int((labels[train_idx] == cid).sum())
        n_va = int((labels[val_idx] == cid).sum())
        n_te = int((labels[test_idx] == cid).sum())
        print(f"  Class {cid} ({cname:7s}): tổng={n_tr+n_va+n_te:4d} | Train={n_tr:3d} | Val={n_va:3d} | Test={n_te:3d}")

    train_ds = OMRHexDataset(images[train_idx], labels[train_idx], augment=True)
    val_ds = OMRHexDataset(images[val_idx], labels[val_idx], augment=False)
    test_ds = OMRHexDataset(images[test_idx], labels[test_idx], augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    # Class-weighted loss để bù mất cân bằng số mẫu
    train_counts = np.bincount(labels[train_idx], minlength=4).astype(np.float32)
    class_weights = train_counts.sum() / (4.0 * np.maximum(train_counts, 1.0))
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights))

    model = OMRCNNBaseline()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Tổng tham số OMR_CNN_Baseline: {n_params} (chuẩn 828)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss, tr_ok, tr_tot = 0.0, 0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            # Clamp trọng số vào [-1.95, +1.95] để khớp dải Q1.6 INT8 [-2.0, +1.984]
            with torch.no_grad():
                for p in model.parameters():
                    p.clamp_(-1.95, 1.95)

            tr_loss += float(loss.item()) * yb.size(0)
            tr_ok += int((logits.argmax(dim=1) == yb).sum().item())
            tr_tot += int(yb.size(0))

        scheduler.step()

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

        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"Train Loss={history['train_loss'][-1]:.4f}, Acc={tr_acc*100:.2f}% | "
                f"Val Loss={history['val_loss'][-1]:.4f}, Acc={va_acc*100:.2f}%"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out_dir / "model_real.pth")
    export_model_to_mem(model, args.out_dir)

    # Xuất 4 mẫu test thật đại diện cho từng lớp (từ tập Test) để testbench ModelSim dùng
    for cid in range(4):
        cls_test_positions = np.where(labels[test_idx] == cid)[0]
        if len(cls_test_positions) > 0:
            sample_img = images[test_idx[cls_test_positions[0]]]
            write_uint8_mem(sample_img, args.out_dir / f"test_sample_class_{cid}.mem")

    # --- Đánh giá Float32 trên tập Test ---
    y_true = labels[test_idx]
    preds_float: List[int] = []
    with torch.no_grad():
        for xb, _ in test_loader:
            preds_float.extend(model(xb).argmax(dim=1).cpu().numpy().tolist())
    y_pred_float = np.array(preds_float, dtype=np.int64)
    acc_float, cm_float, rep_float = compute_metrics(y_true, y_pred_float)

    # --- Đánh giá Bit-Accurate Fixed-Point INT8 Q1.6 trên đúng tập Test ---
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

    # In báo cáo đầy đủ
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

    plot_confusion_matrices(cm_float, acc_float, cm_int8, acc_int8, args.out_dir / "confusion_matrix_float_vs_int8.png")
    plot_training_curves(history, args.out_dir / "training_curves.png")
    print(f"\nĐã lưu toàn bộ model, file .mem và biểu đồ vào: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()