# Sổ Tay Lệnh Terminal — Demo Trực Tiếp `OMR_CNN_FPGA`

Tất cả lệnh dưới đây chạy trong **Windows PowerShell** tại thư mục gốc của dự án. Các lệnh demo tạo dữ liệu/train mới đều xuất ra thư mục tạm (`*_demo`) để **không ghi đè** bộ trọng số `weights/` (`97.87%`) đã chốt.

## 0. Di chuyển vào dự án và kiểm tra môi trường

```powershell
cd "F:\HUST-o-F\VHDL-2026.1\Project cuoi ky\OMR_CNN_FPGA"
.\venv\Scripts\Activate.ps1
.\venv\Scripts\python.exe --version
```

## 1. Kiểm chứng suy luận Fixed-Point Q1.6 INT8 (Nhanh nhất — < 1 giây)

### Chạy đối chiếu toàn bộ 4 mẫu chuẩn (`filled`, `empty`, `crossed`, `faint`)

```powershell
.\venv\Scripts\python.exe golden_fixed_point.py --mem-dir weights
```

### Kiểm tra 1 file `.hex` bất kỳ do giảng viên chỉ định

```powershell
.\venv\Scripts\python.exe golden_fixed_point.py `
    --mem-dir weights `
    --sample "F:\HUST-o-F\VHDL-2026.1\Project cuoi ky\data\bubble_16x16_aligned\filled\filled_0014.hex"
```

*(Thay đường dẫn sau `--sample` bằng bất kỳ ảnh `16x16` `.hex` nào cần kiểm tra.)*

## 2. Demo tiền xử lý căn tâm & lọc nhiễu viền bảng (`align_dataset.py`)

Chạy căn tâm dữ liệu thô sang thư mục tạm `bubble_16x16_aligned_demo` kèm ảnh xem trước:

```powershell
.\venv\Scripts\python.exe align_dataset.py `
    --input-dir "F:\HUST-o-F\VHDL-2026.1\Project cuoi ky\data\bubble_16x16_gray\hex" `
    --output-dir "F:\HUST-o-F\VHDL-2026.1\Project cuoi ky\data\bubble_16x16_aligned_demo" `
    --save-png
```

## 3. Demo sinh dữ liệu lớp `faint` bản v3 (`generate_faint.py`)

Sinh mới 500 mẫu `faint` (70% tô mờ đều `light_erased` + 30% vệt tẩy loang `soft_smudge`) kèm ảnh lưới so sánh:

```powershell
.\venv\Scripts\python.exe generate_faint.py `
    --input-dir "F:\HUST-o-F\VHDL-2026.1\Project cuoi ky\data\bubble_16x16_aligned\empty" `
    --output-dir "F:\HUST-o-F\VHDL-2026.1\Project cuoi ky\data\faint_demo" `
    --num-samples 500 `
    --save-png `
    --preview "F:\HUST-o-F\VHDL-2026.1\Project cuoi ky\data\faint_preview_demo.png" `
    --filled-ref-dir "F:\HUST-o-F\VHDL-2026.1\Project cuoi ky\data\bubble_16x16_aligned\filled"
```

## 4. Demo huấn luyện lại & đo Float32 vs Fixed-Point INT8 (`train_real_dataset.py`)

Xuất kết quả vào thư mục `weights_demo` (giữ nguyên `weights/` chính):

```powershell
.\venv\Scripts\python.exe train_real_dataset.py `
    --data-dir "F:\HUST-o-F\VHDL-2026.1\Project cuoi ky\data\bubble_16x16_aligned" `
    --out-dir "weights_demo" `
    --epochs 80
```

Kiểm chứng lại 4 mẫu golden từ bản vừa train:

```powershell
.\venv\Scripts\python.exe golden_fixed_point.py --mem-dir weights_demo
```

### Mốc kết quả chuẩn đã chốt (`weights/`, `seed=42`, Held-Out Test 15% = 329 mẫu)

| Chỉ số | Kết quả đã xác nhận |
| :--- | :--- |
| Float32 PyTorch Accuracy | **97.87%** (322/329) |
| Fixed-Point Q1.6 INT8 Accuracy | **97.87%** (322/329) |
| Chênh lệch lượng tử hóa (Delta) | **+0.00%** |
| Kiểm tra tràn bit phần cứng | **PASS** (`ReLU max = 360/4095`, `\|Logit\| max = 197,798 / 33,554,431`) |
| F1 từng lớp (`filled` / `empty` / `crossed` / `faint`) | **96.70%** / **98.10%** / **98.54%** / **97.37%** |

## 5. Xuất danh sách 329 ảnh tập Test ra file CSV (mở bằng Excel)

```powershell
@'
import csv
from pathlib import Path
from train_real_dataset import load_dataset, stratified_split
from golden_fixed_point import CLASS_NAMES, load_mem_weights, infer_fixed_point

data_dir = Path(r"F:\HUST-o-F\VHDL-2026.1\Project cuoi ky\data\bubble_16x16_aligned")
images, labels, paths = load_dataset(data_dir)
_, _, test_idx = stratified_split(labels, seed=42)
weights = load_mem_weights(Path("weights"))

out_csv = Path("weights/test_results.csv")
with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["stt", "filename", "gt_class", "pred_class", "correct", "logit_filled", "logit_empty", "logit_crossed", "logit_faint", "full_path"])
    for i, idx in enumerate(test_idx, 1):
        pred, logits, _ = infer_fixed_point(images[idx], weights)
        gt = int(labels[idx])
        w.writerow([i, paths[idx].name, CLASS_NAMES[gt], CLASS_NAMES[pred], int(pred == gt), *logits.tolist(), str(paths[idx])])

print(f"Da xuat {len(test_idx)} anh Test ra: {out_csv.resolve()}")
'@ | .\venv\Scripts\python.exe -
```

## 6. Dọn thư mục demo tạm sau khi báo cáo xong

```powershell
Remove-Item -Recurse -Force weights_demo -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force "F:\HUST-o-F\VHDL-2026.1\Project cuoi ky\data\bubble_16x16_aligned_demo", "F:\HUST-o-F\VHDL-2026.1\Project cuoi ky\data\faint_demo", "F:\HUST-o-F\VHDL-2026.1\Project cuoi ky\data\faint_preview_demo.png" -ErrorAction SilentlyContinue
```

## 7. Đồng bộ mã nguồn lên GitHub

```powershell
git status
git add .
git commit -m "Mo ta thay doi"
git push origin master
```

## 8. Bảng tra cứu nhanh thông số kiến trúc FPGA (trả lời vấn đáp)

| Thành phần | Đặc tả phần cứng (`EP4CE6E22C8N`) |
| :--- | :--- |
| Kiến trúc mạng | `Conv2D(1→4, 3×3)` → `ReLU` → `MaxPool(2×2, s=2)` → `Flatten(196, NCHW)` → `FC(196→4)` → `ArgMax` (**828 tham số**) |
| Mã hóa 4 lớp đầu ra (`unsigned [1:0]`) | `2'b00` (`filled`), `2'b01` (`empty`), `2'b10` (`crossed`), `2'b11` (`faint`) |
| Ảnh đầu vào `pixel_in` | `1×16×16` Inverted Grayscale `unsigned [7:0]` (`0x00` = giấy trắng, giá trị lớn = mực đậm) |
| Trọng số & Bias (`W_1, b_1, W_2, b_2`) | Fixed-Point **Q1.6** (`SCALE_FACTOR = 64`), `signed [7:0]` bù 2, lưu 2 ký tự hex/dòng trong `weights/*.mem` |
| Conv2D MAC (`Acc_1`) / Conv+Bias (`Sum_1`) | `signed [19:0]` (scale $2^{14}$) / `Acc_1 + (bias_1 <<< 8)` → `signed [20:0]` |
| ReLU + Requant / MaxPool | `max(0, (Sum_1 + 128) >>> 8)` → `unsigned [11:0]` (`0..4095`, scale $2^6$) |
| FC Logits (`Logit_c`) | `sum(f_j * W_2) + (bias_2 <<< 6)` → `signed [25:0]` (scale $2^{12}$) |
