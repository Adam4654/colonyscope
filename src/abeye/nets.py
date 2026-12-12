"""Classifier network definition and image preprocessing.

It lives here rather than in train/ because training, evaluation, export and inference must all use the same definition:
if the architecture or preprocessing differs anywhere, results quietly get worse.
"""
import torch.nn as nn
from torchvision import models, transforms

# ImageNet mean and std. With ImageNet-pretrained weights, inputs must be normalized the same way
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_classifier(arch, num_classes, pretrained=True):
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    elif arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
    else:
        raise ValueError(f"Unsupported arch: {arch}")
    # The pretrained last layer outputs 1000 classes (ImageNet); replace it with our number of species
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def train_transform(size):
    """Training augmentation: colonies have no fixed orientation, so flips and rotations are valid; slight color jitter simulates lighting differences."""
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform(size):
    """No randomness for evaluation and inference: only resize + normalize."""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
