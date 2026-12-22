from torch import nn
from torchvision import models

def mobilenet_v2_model(pretrained=False):

    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None

    model = models.mobilenet_v2(weights=weights)

    model.classifier[1] = nn.Linear(1280, 6)

    return model

def efficientnet_b0_model(pretrained=False):

    weights = (
        models.EfficientNet_B0_Weights.DEFAULT
        if pretrained else None
    )

    model = models.efficientnet_b0(weights=weights)

    model.classifier[1] = nn.Linear(
        in_features=model.classifier[1].in_features,
        out_features=6
    )

    return model

def efficientnet_b7_model(pretrained=False):

    weights = (
        models.EfficientNet_B7_Weights.DEFAULT
        if pretrained else None
    )

    model = models.efficientnet_b7(weights=weights)

    model.classifier[1] = nn.Linear(
        in_features=model.classifier[1].in_features,
        out_features=6
    )

    return model

def vit_b16_model(pretrained=False):

    weights = (
        models.ViT_B_16_Weights.DEFAULT
        if pretrained else None
    )

    model = models.vit_b_16(weights=weights)

    model.heads.head = nn.Linear(
        model.heads.head.in_features, 6
    )

    return model