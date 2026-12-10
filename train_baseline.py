import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np

# 1. Định nghĩa cấu trúc mạng CNN baseline
class OMR_CNN_Baseline(nn.Module):
    def __init__(self):
        super(OMR_CNN_Baseline, self).__init__()
        # Input: 16x16x1 -> Conv2D (3x3, 4 bộ lọc, valid) -> Ra: 14x14x4
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=4, kernel_size=3, stride=1, padding=0)
        # MaxPool 2x2, stride 2 -> Ra: 7x7x4 = 196
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        # Fully Connected: 196 -> 4 logits
        self.fc1 = nn.Linear(7 * 7 * 4, 4)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool(x)
        x = x.view(-1, 7 * 7 * 4)
        x = self.fc1(x)
        return x

# 2. Sinh dữ liệu giả lập 4 lớp để test pipeline
class SyntheticOMRDataset(Dataset):
    def __init__(self, num_samples=1000):
        self.data = []
        self.labels = []
        for _ in range(num_samples):
            cls = np.random.randint(0, 4)
            img = np.zeros((16, 16), dtype=np.float32)
            
            if cls == 0:    # Lớp 0: Tô đạt chuẩn (vùng giữa đậm)
                img[4:12, 4:12] = 1.0 + np.random.normal(0, 0.1, (8, 8))
            elif cls == 1:  # Lớp 1: Để trống
                img += np.random.normal(0, 0.05, (16, 16))
            elif cls == 2:  # Lớp 2: Gạch chéo (đường chéo)
                for i in range(2, 14):
                    img[i, i] = 1.0
                    img[i, 15 - i] = 1.0
            elif cls == 3:  # Lớp 3: Tô mờ (giá trị xám thấp)
                img[5:11, 5:11] = 0.35 + np.random.normal(0, 0.05, (6, 6))

            img = np.clip(img, 0.0, 1.0)
            self.data.append(img)
            self.labels.append(cls)

        self.data = torch.tensor(np.array(self.data)).unsqueeze(1) # [N, 1, 16, 16]
        self.labels = torch.tensor(self.labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# 3. Vòng lặp huấn luyện baseline
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--> Dang chay tren thiet bi: {device}")

    train_set = SyntheticOMRDataset(num_samples=1200)
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)

    model = OMR_CNN_Baseline().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    print("--> Bat dau huan luyen baseline...")
    for epoch in range(1, 11):
        model.train()
        total_loss, correct = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()

        acc = (correct / len(train_set)) * 100
        print(f"Epoch [{epoch}/10] - Loss: {total_loss/len(train_set):.4f} - Accuracy: {acc:.2f}%")

    torch.save(model.state_dict(), "model_baseline.pth")
    print("--> Da luu trong so vao file 'model_baseline.pth'!")

if __name__ == "__main__":
    train()