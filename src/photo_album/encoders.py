"""Pretrained encoders. Each image encoder is (module, transform); heavy imports are lazy."""
import torch
from torch import nn

CNN_NAMES = ["mobilenet_v2", "inception_v3", "resnet101", "efficientnet_b5", "efficientnet_b7"]
CLIP_NAME = "ViT-B/32"
SBERT_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ClipImage(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.visual = clip_model.visual

    def forward(self, x):
        return self.visual(x.type(self.visual.conv1.weight.dtype))


def clip_image():
    import clip

    model, preprocess = clip.load(CLIP_NAME, device=device())
    return ClipImage(model).eval(), preprocess


def cnn(name):
    """ImageNet backbone without its classification layer (global average pooled)."""
    import torchvision.models as models

    if name not in CNN_NAMES:
        raise ValueError(f"Unknown CNN {name!r}; choose from {CNN_NAMES}")
    weights = models.get_model_weights(name).IMAGENET1K_V1
    model = models.get_model(name, weights=weights)
    if hasattr(model, "fc"):
        model.fc = nn.Identity()
        if name == "inception_v3":
            model.AuxLogits = None  # training-only branch
    else:
        model.classifier = nn.Identity()
    return model.to(device()).eval(), weights.transforms()


def image_encoder(name):
    return clip_image() if name == "clip" else cnn(name)


def ram_tagger(weights_path):
    """RAM Swin-L. The fork in requirements.txt also returns each tag's confidence."""
    from ram.models import ram
    from torchvision import transforms as T

    model = ram(pretrained=str(weights_path), image_size=384, vit="swin_l")
    transform = T.Compose([
        T.Lambda(lambda img: img.convert("RGB")),
        T.Resize((384, 384)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return model.to(device()).eval(), transform


def ram_tags(model, images):
    """Tags above RAM's own thresholds, as [(tag, confidence)] sorted by confidence."""
    _, _, scores = model.generate_tag(images)
    return [
        sorted(((str(t), round(float(s), 5)) for t, s in row.items()), key=lambda x: -x[1])
        for row in scores
    ]


def text_encoder(name):
    """Returns f(list of str) -> float tensor on CPU. `c` is CLIP, `s` is SBERT."""
    if name == "c":
        import clip

        model, _ = clip.load(CLIP_NAME, device=device())
        model.eval()

        def encode(texts):
            tokens = clip.tokenize(texts, truncate=True).to(device())
            return model.encode_text(tokens).float().cpu()
    elif name == "s":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(SBERT_NAME, device=str(device()))

        def encode(texts):
            return model.encode(texts, batch_size=len(texts), convert_to_tensor=True,
                                show_progress_bar=False).float().cpu()
    else:
        raise ValueError(f"Unknown text encoder {name!r}")
    return torch.no_grad()(encode)
