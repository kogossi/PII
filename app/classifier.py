# classifier.py
# Классификатор: получает вырезанный кусок кадра с одним знаком и говорит, какой это знак.
# Модель ../models/classifier.pth сохраняет training/train_classifier.ipynb.

import torch
from torch import nn
from torchvision import models, transforms

MODEL_PATH = "../models/classifier.pth"
IMG_SIZE = 96                         # должен совпадать с IMG_SIZE в train_classifier.ipynb
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# читаем файл, внутри словарь {"model": веса, "classes": названия}
checkpoint = torch.load(MODEL_PATH)
class_names = checkpoint["classes"]           # список из 43 названий знаков

model = models.resnet18()                     # пустая resnet18 без весов
model.fc = nn.Linear(model.fc.in_features, len(class_names))   # последний слой на 43 класса, как при обучении
model.load_state_dict(checkpoint["model"])    # заливаем наши обученные веса
model.eval()                                  # режим проверки, а не обучения

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),  # сжать до 96x96
    transforms.ToTensor(),                    # картинка -> тензор
    transforms.Normalize(MEAN, STD),          # нормализация, как при обучении
])


def classify(crop):
    """
    crop: картинка PIL в RGB, на которой один знак.
    Возвращает (название знака, вероятность от 0 до 1).
    """
    x = transform(crop).unsqueeze(0)            # картинка -> тензор, делаем пачку из 1 картинки
    with torch.no_grad():                       # не считаем градиенты, мы не учим
        scores = model(x)                     # 43 оценки
        probabilities = torch.softmax(scores, dim=1)   # оценки -> вероятности
    number = probabilities.argmax(dim=1).item() # номер самого вероятного знака
    probability = probabilities[0, number].item()   # его вероятность
    return class_names[number], probability
