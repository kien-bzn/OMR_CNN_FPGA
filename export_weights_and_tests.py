import torch
import numpy as np
from train_baseline import OMR_CNN_Baseline, SyntheticOMRDataset

def to_hex_2s_complement(val, bits=8):
    """Chuyển đổi số nguyên có dấu sang mã Hex bù 2."""
    val = int(round(val))
    val = max(- (1 << (bits - 1)), min(val, (1 << (bits - 1)) - 1))
    if val < 0:
        val = (1 << bits) + val
    return f"{val:0{bits // 4}X}"

def export_model_to_mem():
    # 1. Nạp mô hình đã train
    model = OMR_CNN_Baseline()
    model.load_state_dict(torch.load("model_baseline.pth", map_location="cpu"))
    model.eval()

    state = model.state_dict()
    
    # Scale factor để ép trọng số float sang int8 (chống tràn và bảo toàn độ chính xác)
    SCALE_FACTOR = 64.0 

    # 2. Xuất trọng số và bias tầng Conv2D (3x3, 4 bộ lọc)
    # conv1.weight: [4, 1, 3, 3] -> 36 phần tử
    # conv1.bias: [4] -> 4 phần tử
    conv_w = (state['conv1.weight'].numpy() * SCALE_FACTOR).flatten()
    conv_b = (state['conv1.bias'].numpy() * SCALE_FACTOR).flatten()

    with open("conv_weights.mem", "w") as f:
        for w in conv_w:
            f.write(to_hex_2s_complement(w, 8) + "\n")
            
    with open("conv_bias.mem", "w") as f:
        for b in conv_b:
            f.write(to_hex_2s_complement(b, 8) + "\n")
            
    print(f"--> Da xuat {len(conv_w)} trong so Conv vao 'conv_weights.mem'")
    print(f"--> Da xuat {len(conv_b)} bias Conv vao 'conv_bias.mem'")

    # 3. Xuất trọng số và bias tầng Fully Connected (196 x 4)
    # fc1.weight: [4, 196] -> 784 phần tử
    # fc1.bias: [4] -> 4 phần tử
    fc_w = (state['fc1.weight'].numpy() * SCALE_FACTOR).flatten()
    fc_b = (state['fc1.bias'].numpy() * SCALE_FACTOR).flatten()

    with open("fc_weights.mem", "w") as f:
        for w in fc_w:
            f.write(to_hex_2s_complement(w, 8) + "\n")
            
    with open("fc_bias.mem", "w") as f:
        for b in fc_b:
            f.write(to_hex_2s_complement(b, 8) + "\n")

    print(f"--> Da xuat {len(fc_w)} trong so FC vao 'fc_weights.mem'")
    print(f"--> Da xuat {len(fc_b)} bias FC vao 'fc_bias.mem'")

    # 4. Xuất 4 ảnh mẫu đại diện cho 4 lớp làm Test Vector cho Verilog testbench
    # Ảnh gồm 256 pixel dạng unsigned 8-bit (0x00 đến 0xFF)
    dataset = SyntheticOMRDataset(num_samples=100)
    samples_found = {}
    
    for img, lbl in dataset:
        c = lbl.item()
        if c not in samples_found:
            samples_found[c] = img.squeeze().numpy()
        if len(samples_found) == 4:
            break

    for cls_id, img_mat in samples_found.items():
        # Đưa ảnh về 0-255 (unsigned 8-bit)
        img_uint8 = (img_mat * 255.0).astype(np.uint8)
        filename = f"test_sample_class_{cls_id}.mem"
        with open(filename, "w") as f:
            for pixel in img_uint8.flatten():
                f.write(f"{pixel:02X}\n")
        print(f"--> Da xuat file anh test lop {cls_id} vao '{filename}' (256 pixel hex)")

if __name__ == "__main__":
    export_model_to_mem()