import librosa
import numpy as np
import torch
from torchvision import models
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

# Функция для создания тензора из спектрограмм
def audio_to_tensor(path, sr=22050, transform=None):
    y, sr = librosa.load(path, sr=sr)

    # Mel
    S_mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_mel_dB = librosa.power_to_db(S_mel, ref=np.max)

    # CQT
    C = np.abs(librosa.cqt(y, sr=sr))
    C_dB = librosa.amplitude_to_db(C, ref=np.max)

    # Chroma
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)

    # Преобразуем в тензор (C, H, W)
    mel_tensor = torch.tensor(S_mel_dB).unsqueeze(0)
    cqt_tensor = torch.tensor(C_dB).unsqueeze(0)
    chroma_tensor = torch.tensor(chroma).unsqueeze(0)

    # Объединяем по каналу
    tensor = torch.cat([mel_tensor, cqt_tensor, chroma_tensor], dim=0).unsqueeze(0)  # batch 1
    tensor = tensor.float()

    # Если нужно, применяем normalize/resize
    if transform:
        tensor = transform(tensor)

    return tensor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

num_classes = 16
model = models.resnet18(pretrained=False)
model.conv1 = nn.Conv2d(9, 64, kernel_size=7, stride=2, padding=3, bias=False)  # для mel+cqt+chroma
model.fc = nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(torch.load("resnet_music_genre_best_val.pth", map_location=device))
model = model.to(device)
model.eval()

def predict_genre(audio_path):
    tensor = audio_to_tensor(audio_path).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        predicted_class = torch.argmax(outputs, dim=1).item()
    return predicted_class

model_name = "tiiuae/falcon-7b-instruct"

# Загружаем токенизатор
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Загружаем модель
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",   # автоматически распределяет на GPU/CPU
    torch_dtype=torch.float16  # FP16 экономит память
)

def generate_recommendation(prompt, max_new_tokens=200):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,  # разнообразие генерации
            top_p=0.9
        )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text


if __name__ == "__main__":
    audio_path = input("Введите путь к аудио-файлу (mp3): ").strip()

    try:
        genre_id = predict_genre(audio_path)
        genre_dict = {
            3: "Симфония",
            4: "Опера",
            5: "Соло",
            6: "Камерная музыка",
            12: "Поп вокальная баллада",
            13: "Современная музыка для взрослых",
            14: "Подростковый поп",
            15: "Современная танцевальная поп-музыка",
            16: "Танцевальная поп-музыка",
            17: "Классический инди-поп",
            18: "Хамбер-кабаре и арт-поп",
            10: "Душевное или RnB",
            19: "Взрослый альтернативный рок",
            20: "Воодушевляющий гимновый рок",
            21: "Мягкий рок",
            22: "Акустический поп"
        }
        genre_name = genre_dict.get(genre_id, f"Жанр {genre_id}")
        print(f"\nОпределён жанр: {genre_name}")

        prompt = f"""
        Ты музыкальный эксперт.
        Жанр: {genre_name}
        Дай 5 рекомендаций песен в этом жанре и 3 совета для новичка, который хочет изучать этот жанр.
        """
        recommendations = generate_recommendation(prompt)
        print("\nРекомендации и советы:")
        print(recommendations)

    except Exception as e:
        print(f"Ошибка при обработке аудио: {e}")