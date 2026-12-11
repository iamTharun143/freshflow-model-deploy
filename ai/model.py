"""Model and preprocessing shared by training and inference."""
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision import models, transforms as T


BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT),
    "efficientnet_b2": (models.efficientnet_b2, models.EfficientNet_B2_Weights.DEFAULT),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.DEFAULT),
}
CONDITIONS = ("fresh", "rotten")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def preprocessing(size, training=False):
    steps = [T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR)]
    if training:
        steps.extend([T.RandomHorizontalFlip(), T.RandomAffine(8, translate=(0.04, 0.04)),
                      T.ColorJitter(0.12, 0.12, 0.08, 0.015)])
    return T.Compose(steps + [T.ToTensor(), T.Normalize(MEAN, STD)])


def load_image(file):
    with Image.open(file) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class ConditionModel(nn.Module):
    def __init__(self, architecture, produce_count, multitask=False, pretrained=False):
        super().__init__()
        if architecture == "cnn":
            layers = []
            for channels_in, channels_out in zip((3, 24, 48, 96), (24, 48, 96, 128)):
                layers.extend([nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False),
                               nn.BatchNorm2d(channels_out), nn.ReLU(), nn.MaxPool2d(2)])
            self.backbone = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten())
            width = 512
        else:
            constructor, weights = BACKBONES[architecture]
            self.backbone = constructor(weights=weights if pretrained else None)
            if architecture.startswith("resnet"):
                width = self.backbone.fc.in_features
                self.backbone.fc = nn.Identity()
            else:
                width = self.backbone.classifier[-1].in_features
                self.backbone.classifier[-1] = nn.Identity()
        self.produce_count = produce_count
        self.condition = nn.Sequential(nn.Linear(width + produce_count, 128), nn.ReLU(),
                                       nn.Dropout(0.15), nn.Linear(128, 2))
        self.produce = nn.Linear(width, produce_count) if multitask else None

    def forward(self, image, selected_produce):
        features = self.backbone(image)
        selected = nn.functional.one_hot(selected_produce, self.produce_count).to(features.dtype)
        condition = self.condition(torch.cat((features, selected), dim=1))
        return condition, self.produce(features) if self.produce is not None else None
