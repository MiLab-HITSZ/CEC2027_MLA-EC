"""Configuration helpers for Query2Label model construction."""
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Optional


DEFAULT_BACKBONE = "resnet101"

# Channel counts exposed by the legacy Q2L backbone implementations. When
# keep_input_proj=False, the decoder hidden dimension must match this value.
BACKBONE_CHANNELS = {
    "resnet18": 512,
    "resnet34": 512,
    "resnet50": 2048,
    "resnet101": 2048,
    "CvT_w24": 1024,
    "swin_B_224_22k": 1024,
    "swin_B_384_22k": 1024,
    "swin_L_224_22k": 1536,
    "swin_L_384_22k": 1536,
    "tresnetl": 2432,
    "tresnetxl": 2656,
    "tresnetl_v2": 2048,
}


@dataclass(frozen=True)
class Q2LModelConfig:
    """Architecture settings, independent of dataset and training recipe."""

    backbone: str = DEFAULT_BACKBONE
    image_size: int = 448
    hidden_dim: Optional[int] = None
    dropout: float = 0.1
    nheads: int = 4
    dim_feedforward: Optional[int] = None
    enc_layers: int = 1
    dec_layers: int = 2
    position_embedding: str = "sine"
    pre_norm: bool = False
    keep_other_self_attn_dec: bool = False
    keep_first_self_attn_dec: bool = False
    keep_input_proj: bool = False
    backbone_pretrained_path: Optional[str] = None

    def resolved_hidden_dim(self):
        if self.hidden_dim is not None:
            return self.hidden_dim
        try:
            return BACKBONE_CHANNELS[self.backbone]
        except KeyError as error:
            raise ValueError(
                "Unknown Q2L backbone {!r}; add its output channels to "
                "BACKBONE_CHANNELS before using it.".format(self.backbone)
            ) from error

    def to_runtime_args(self, num_classes, pretrained=False):
        if num_classes < 1:
            raise ValueError("Q2L num_classes must be positive")
        if self.image_size < 1:
            raise ValueError("Q2L image_size must be positive")
        hidden_dim = self.resolved_hidden_dim()
        if self.nheads < 1 or hidden_dim % self.nheads:
            raise ValueError("Q2L hidden_dim must be divisible by nheads")
        if not self.keep_input_proj and hidden_dim != BACKBONE_CHANNELS.get(self.backbone):
            raise ValueError(
                "Q2L hidden_dim must match the backbone channels when "
                "keep_input_proj=False"
            )
        dim_feedforward = (
            self.dim_feedforward if self.dim_feedforward is not None else hidden_dim * 4
        )
        if dim_feedforward < 1:
            raise ValueError("Q2L dim_feedforward must be positive")
        return SimpleNamespace(
            num_class=num_classes,
            pretrained=pretrained,
            backbone=self.backbone,
            backbone_pretrained_path=self.backbone_pretrained_path,
            img_size=self.image_size,
            position_embedding=self.position_embedding,
            hidden_dim=hidden_dim,
            dropout=self.dropout,
            nheads=self.nheads,
            dim_feedforward=dim_feedforward,
            enc_layers=self.enc_layers,
            dec_layers=self.dec_layers,
            pre_norm=self.pre_norm,
            keep_other_self_attn_dec=self.keep_other_self_attn_dec,
            keep_first_self_attn_dec=self.keep_first_self_attn_dec,
            keep_input_proj=self.keep_input_proj,
        )

    def to_dict(self):
        values = asdict(self)
        values["hidden_dim"] = self.resolved_hidden_dim()
        values["dim_feedforward"] = (
            self.dim_feedforward
            if self.dim_feedforward is not None
            else values["hidden_dim"] * 4
        )
        return values
