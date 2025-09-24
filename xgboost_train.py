import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, models
from datasets import load_dataset
from PIL import Image

# Загрузка датасета
dataset = load_dataset("D:/music-definer-bot/dataset", cache_dir="D:/music-definer-bot/cache")

# Трансформации для изображений ===
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])  # нормализация
])

# === 3. Обертка для датасета ===
class SpectrogramDataset(torch.utils.data.Dataset):
    def __init__(self, hf_dataset, transform=None, label_key="fst_level_label"):
        self.dataset = hf_dataset
        self.transform = transform
        self.label_key = label_key

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        mel = self.transform(item["mel"])
        cqt = self.transform(item["cqt"])
        chroma = self.transform(item["chroma"])
        img = torch.cat([mel, cqt, chroma], dim=0)
        label = item[self.label_key]
        return img, label

train_data = dataset["train"]
val_data   = dataset["validation"]
test_data  = dataset["test"]
train_loader = DataLoader(SpectrogramDataset(train_data, transform=transform), batch_size=32, shuffle=True)
val_loader   = DataLoader(SpectrogramDataset(val_data, transform=transform), batch_size=32, shuffle=False)
test_loader  = DataLoader(SpectrogramDataset(test_data, transform=transform), batch_size=32, shuffle=False)

# === 4. Модель ResNet ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(pretrained=True)
model.conv1 = nn.Conv2d(9, 64, kernel_size=7, stride=2, padding=3, bias=False)
model.fc = nn.Linear(model.fc.in_features, 16)
model = model.to(device)

# === 5. Оптимизатор и loss ===
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# === 6. Тренировка ===
num_epochs = 3
best_val_loss = float("inf")
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # Лог раз в 50 батчей
        if (batch_idx + 1) % 50 == 0:
            print(f"[Эпоха {epoch+1}/{num_epochs}] Батч {batch_idx+1}/{len(train_loader)}, Текущий loss: {loss.item():.4f}")

    epoch_loss = running_loss / len(train_loader)
    print(f"=== Эпоха {epoch+1} завершена. Средний loss: {epoch_loss:.4f} ===")

    # === Валидация ===
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_loss /= len(val_loader)
    val_acc = correct / total
    print(f"Валидация: Loss = {val_loss:.4f}, Accuracy = {val_acc:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "resnet_music_genre_best_val.pth")
        print(f"Сохранена лучшая модель по валидации (loss={best_val_loss:.4f})")

# === 7. Сохраняем модель ===
print("Обучение завершено. Лучшая модель сохранена в resnet_music_genre_best_val.pth")