"""
UNet (Pretrained Encoder) - şerit segmentasyonu için.

ResNet34 encoder ImageNet ağırlıklarıyla başlatılır.
Decoder sıfırdan eğitilir.

Avantaj:
- 10-15 epoch'ta yakınsar (sıfırdan 30 epoch yerine)
- Final IoU ~0.85-0.90 (sıfırdan ~0.75-0.80)
- Az veriyle daha iyi genelleme
"""
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


def build_unet(encoder_name="resnet34", pretrained=True, in_channels=3, classes=1):
    """
    smp.Unet wrapper.

    Args:
        encoder_name: "resnet34", "resnet18", "efficientnet-b0" vb.
        pretrained: True → ImageNet ağırlıkları yükle, False → sıfırdan.
        in_channels: giriş kanal sayısı (RGB için 3).
        classes: çıkış kanal sayısı (binary için 1).

    Returns:
        nn.Module - logits döndürür (sigmoid eğitimde uygulanır).
    """
    weights = "imagenet" if pretrained else None
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=weights,
        in_channels=in_channels,
        classes=classes,
        activation=None,  # logits döndür
    )
    return model


# ---- Encoder için ImageNet normalize değerleri ----
# Pretrained encoder bu değerlere göre eğitildi, MUTLAKA kullan
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_preprocessing_params(encoder_name="resnet34"):
    """smp encoder için doğru normalize parametrelerini döndürür"""
    return smp.encoders.get_preprocessing_fn(encoder_name, "imagenet")


if __name__ == "__main__":
    # Sanity check
    model = build_unet("resnet34", pretrained=True)
    x = torch.randn(2, 3, 256, 256)
    y = model(x)
    print(f"Giriş: {x.shape}")
    print(f"Çıkış: {y.shape}")

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Toplam parametre  : {total:,}")
    print(f"Eğitilebilir       : {trainable:,}")
    print(f"Encoder pretrained : ImageNet (ResNet34)")
