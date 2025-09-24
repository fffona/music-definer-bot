import librosa
import numpy as np
import torch
from torchvision import models
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForCausalLM, AutoTokenizer
import soundfile as sf

def safe_load_audio(path, target_sr=22050):
    try:
        y, sr = sf.read(path)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
        return y, sr
    except Exception:
        # fallback librosa
        return librosa.load(path, sr=target_sr, mono=True)

# Функция для создания тензора из спектрограмм
def audio_to_tensor(path, sr=22050):
    y, sr = safe_load_audio(path, target_sr=sr)

    # Mel
    S_mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_mel_dB = librosa.power_to_db(S_mel, ref=np.max)

    # CQT
    C = np.abs(librosa.cqt(y, sr=sr))
    C_dB = librosa.amplitude_to_db(C, ref=np.max)

    # Chroma
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)

    def to_image(array):
        array = array.astype(np.float32)
        array = 255 * (array - array.min()) / (array.max() - array.min() + 1e-6)
        array = np.uint8(array)
        return Image.fromarray(array)

    mel_img = to_image(S_mel_dB).convert("RGB")
    cqt_img = to_image(C_dB).convert("RGB")
    chroma_img = to_image(chroma).convert("RGB")

    # Трансформации для всех картинок
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    mel_tensor = transform(mel_img)
    cqt_tensor = transform(cqt_img)
    chroma_tensor = transform(chroma_img)

    # Объединяем как 3 канала (mel, cqt, chroma)
    tensor = torch.cat([mel_tensor, cqt_tensor, chroma_tensor], dim=0)

    # Добавляем batch dimension → (1,3,224,224)
    return tensor.unsqueeze(0).float()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

num_classes = 16
genre_model = models.resnet18(pretrained=False)
genre_model.conv1 = nn.Conv2d(9, 64, kernel_size=7, stride=2, padding=3, bias=False)
genre_model.fc = nn.Linear(genre_model.fc.in_features, num_classes)
genre_model.load_state_dict(torch.load("resnet_music_genre_best_val.pth", map_location=device))
genre_model = genre_model.to(device)
genre_model.eval()

def predict_genre(audio_path):
    tensor = audio_to_tensor(audio_path).to(device)
    with torch.no_grad():
        outputs = genre_model(tensor)
        predicted_class = torch.argmax(outputs, dim=1).item()
    return predicted_class

model_name = "D:\music-definer-bot\models"

# Загружаем токенизатор
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Загружаем модель
# Языковая модель
lm_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True,
    offload_folder="D:/models/offload"
)

def generate_recommendation(prompt, max_new_tokens=200):
    if not prompt or len(prompt.strip()) == 0:
        raise ValueError("Пустой промпт для LLM — не о чем генерировать текст")
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = lm_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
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

        genre_prompts = {
            3: "Предложи 2-3 группы в жанре музыки симфонии",
            4: "Порекомендуй популярных исполнителей в жанре музыки опера",
            5: "Расскажи интересный факт про жанр музыки соло",
            6: "Посоветуй плейлист в стиле камерной музыки",
            12: "Какие самые популярные песни в стиле поп вокальная баллада",
            13: "Посоветуй фестивали с современной музыкой для взрослых",
            14: "Предложи плейлист в стиле подросткового попа на вечер",
            15: "Посоветуй концерты с современной танцевальной музыкой",
            16: "Кто самый популярный исполнитель в жанре танцевальной поп-музыки",
            17: "Предложи 2-3 песни в стиле классический инди-поп",
            18: "Расскажи кратко об истории жанра хамбер-кабаре и арт-поп",
            10: "Посоветуй хороший альбом в жанре душевного или RnB",
            19: "Кто самый прослушиваемый исполнитель в жанре взрослого альтернативного рока",
            20: "Назови 10 фактов про воодушевляющий гимновый рок",
            21: "Какие люди по характеру чаще слушают мягкий рок?",
            22: "Кто самый первый исполнитель в жанре акустического попа?",
        }
        prompt = genre_prompts.get(genre_id, f"Расскажи что-нибудь интересное про жанр {genre_name}")
        recommendations = generate_recommendation(prompt)
        print("\nВаша рекомендация: ")
        print(recommendations)

    except Exception as e:
        print(f"Ошибка при обработке аудио: {e}")