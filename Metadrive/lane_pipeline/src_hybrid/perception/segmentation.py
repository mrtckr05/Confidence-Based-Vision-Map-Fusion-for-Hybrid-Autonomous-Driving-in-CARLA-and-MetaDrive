"""
UNet (Pretrained Encoder) — şerit segmentasyonu (3-sınıflı).

lane_pipeline/models/unet_smp.py'de eğitilen model burada inference için
yüklenir. Encoder ResNet34 + ImageNet pretrained, decoder sıfırdan.

CARLA hibrit yaklaşımıyla birebir uyumlu: 3-sınıflı (background/road/lane)
UNet kullanır.
"""
import segmentation_models_pytorch as smp


def build_unet(encoder_name: str = "resnet34",
               pretrained: bool = False,
               in_channels: int = 3,
               classes: int = 3):
    """
    smp.Unet wrapper.
    Inference için pretrained=False yeterli (checkpoint zaten yüklenecek).
    """
    weights = "imagenet" if pretrained else None
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=weights,
        in_channels=in_channels,
        classes=classes,
        activation=None,    # logits
    )

