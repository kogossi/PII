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

# TODO 1: загрузить модель.
#   checkpoint = torch.load(MODEL_PATH)       внутри словарь {"model": веса, "classes": названия}
#   создать пустую resnet18, заменить model.fc на nn.Linear(..., len(class_names)),
#   загрузить веса через load_state_dict, перевести в режим model.eval()
class_names = None
model = None

# TODO 2: преобразование, точно такое же, как test_transform при обучении
#   (Resize, ToTensor, Normalize)
transform = None


def classify(crop):
    """
    crop: картинка PIL в RGB, на которой один знак.
    Возвращает (название знака, вероятность от 0 до 1).
    """
    # TODO 3:
    #   x = transform(crop).unsqueeze(0)          добавить размер пачки: (3, H, W) -> (1, 3, H, W)
    #   внутри torch.no_grad(): прогнать через model, применить torch.softmax(..., dim=1)
    #   найти номер класса с наибольшей вероятностью (argmax)
    #   вернуть class_names[номер] и вероятность как обычное число (.item())
    raise NotImplementedError
