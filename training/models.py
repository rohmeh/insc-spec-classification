# training/models.py
import torch
import torch.nn as nn
import torchvision.models as models

# ─── Model builders ───────────────────────────────────────────────────────────

def build_resnet101(num_classes, head_dropout, device):
    m    = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V2)
    in_f = m.fc.in_features
    m.fc = nn.Sequential(nn.Dropout(p=head_dropout), nn.Linear(in_f, num_classes))
    bb   = [p for n, p in m.named_parameters() if not n.startswith("fc")]
    hd   = list(m.fc.parameters())
    return m.to(device), "ResNet-101", bb, hd


def build_convnext_tiny(num_classes, head_dropout, device):
    m    = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    in_f = m.classifier[2].in_features
    m.classifier[2] = nn.Sequential(nn.Dropout(p=head_dropout), nn.Linear(in_f, num_classes))
    bb   = [p for n, p in m.named_parameters() if not n.startswith("classifier.2")]
    hd   = list(m.classifier[2].parameters())
    return m.to(device), "ConvNeXt-Tiny", bb, hd


def build_efficientnetv2_s(num_classes, head_dropout, device):
    m    = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
    in_f = m.classifier[1].in_features
    m.classifier = nn.Sequential(nn.Dropout(p=head_dropout), nn.Linear(in_f, num_classes))
    bb   = [p for n, p in m.named_parameters() if not n.startswith("classifier")]
    hd   = list(m.classifier.parameters())
    return m.to(device), "EfficientNetV2-S", bb, hd


def build_swin_tiny(num_classes, head_dropout, device):
    m    = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1)
    in_f = m.head.in_features
    m.head = nn.Sequential(nn.Dropout(p=head_dropout), nn.Linear(in_f, num_classes))
    bb   = [p for n, p in m.named_parameters() if not n.startswith("head")]
    hd   = list(m.head.parameters())
    return m.to(device), "Swin-Tiny", bb, hd


def build_dinov2_lora(num_classes, head_dropout, device):
    from peft import LoraConfig, get_peft_model
    backbone  = torch.hub.load(
        "facebookresearch/dinov2", "dinov2_vitl14", pretrained=True, verbose=False
    )
    embed_dim = backbone.embed_dim
    for p in backbone.parameters():
        p.requires_grad = False
    lora_cfg  = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.1,
                           target_modules=["qkv", "proj"], bias="none")
    backbone  = get_peft_model(backbone, lora_cfg)
    head      = nn.Sequential(nn.Dropout(p=head_dropout), nn.Linear(embed_dim, num_classes))

    class DINOv2LoRA(nn.Module):
        def __init__(self, backbone, head):
            super().__init__()
            self.backbone = backbone
            self.head     = head
        def forward(self, x):
            return self.head(self.backbone(x))

    model = DINOv2LoRA(backbone, head).to(device)
    bb    = [p for p in model.backbone.parameters() if p.requires_grad]
    hd    = list(model.head.parameters())
    return model, "DINOv2-LoRA", bb, hd


MODEL_BUILD_FNS = {
    "ResNet-101":       build_resnet101,
    "ConvNeXt-Tiny":    build_convnext_tiny,
    "EfficientNetV2-S": build_efficientnetv2_s,
    "Swin-Tiny":        build_swin_tiny,
    "DINOv2-LoRA":      build_dinov2_lora,
}

LR_CONFIG = {
    "ResNet-101":       (5e-5, 1e-3),
    "ConvNeXt-Tiny":    (2e-5, 5e-4),
    "EfficientNetV2-S": (5e-5, 1e-3),
    "Swin-Tiny":        (3e-5, 1e-3),
    "DINOv2-LoRA":      (1e-4, 1e-3),
}