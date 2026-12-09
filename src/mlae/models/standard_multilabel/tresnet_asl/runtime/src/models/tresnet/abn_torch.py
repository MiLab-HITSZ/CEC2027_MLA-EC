"""Pure PyTorch fallback for mapillary inplace_abn v1.0.12.

Keeps the original ABN state_dict keys (weight, bias, running_mean,
running_var) and InPlaceABN's positive-scale parameterization.  Unlike
the fused CUDA implementation, this does *not* modify tensors in place,
and uses extra activation memory during training.

Use this module with the original TResNet structure and pretrained keys;
it is not a replacement for the original fused kernel's performance.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ABN(nn.Module):
    """Activated BatchNorm with the same checkpoint layout as inplace_abn.ABN."""

    def __init__(self, num_features, eps=1e-5, momentum=0.1,
                 affine=True, activation="leaky_relu", activation_param=0.01):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.activation = activation
        self.activation_param = activation_param
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def _effective_weight(self):
        return self.weight

    def forward(self, x):
        y = F.batch_norm(
            x, self.running_mean, self.running_var,
            self._effective_weight(), self.bias,
            training=self.training, momentum=self.momentum, eps=self.eps,
        )
        if self.activation == "identity":
            return y
        if self.activation == "relu":
            return F.relu(y, inplace=False)
        if self.activation == "leaky_relu":
            return F.leaky_relu(y, negative_slope=self.activation_param, inplace=False)
        if self.activation == "elu":
            return F.elu(y, alpha=self.activation_param, inplace=False)
        raise ValueError("Unsupported ABN activation: " + str(self.activation))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata,
                              strict, missing_keys, unexpected_keys, error_msgs):
        # Standard torch BatchNorm snapshots may include this extra buffer;
        # original inplace_abn v1.0.12 intentionally did not register it.
        state_dict.pop(prefix + "num_batches_tracked", None)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs
        )

    def extra_repr(self):
        return (f"{self.num_features}, eps={self.eps}, momentum={self.momentum}, "
                f"affine={self.affine}, activation={self.activation}"
                f"[{self.activation_param}]")


class InPlaceABN(ABN):
    """Original InPlaceABN weight convention without fused CUDA operations.

    The fused kernel uses positive BN scale (abs(weight)+eps).
    torch.where ensures derivative at weight=0 is +1, mirroring the
    original fused backward rather than the zero subgradient of abs().
    """

    def _effective_weight(self):
        if self.weight is None:
            return None
        w = self.weight
        return torch.where(w < 0, -w, w) + self.eps
