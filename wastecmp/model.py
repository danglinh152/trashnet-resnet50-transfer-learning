"""ResNet-50 and the five methods compared.

    scratch  ResNet-50 with random weights, every parameter trained (no pretraining)
    lp       Linear probing / feature extraction: ImageNet backbone frozen, only a new linear head
             (solved by logistic regression on the frozen features)
    partial  Partial fine-tuning: ImageNet backbone, layer4 + new head trained, the rest frozen
    full     Full fine-tuning: ImageNet backbone, every parameter trained
    lora     LoRA (Hu et al., 2022): ImageNet backbone frozen; a trainable low-rank update is added to
             every convolution of layer1-layer4, plus a new head

BatchNorm rule: a BN layer uses batch statistics in training (and so re-estimates its running
statistics) only if it belongs to a part the method trains. LoRA trains no BN layer.
Learning rates by kind of parameter (same in every method): pretrained weights that are
updated -> lr_pretrained; newly initialised parameters (head, LoRA matrices, every parameter of
the scratch model) -> lr_new.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

METHODS = ("scratch", "lp", "partial", "full", "lora")
PRETRAINED = ("lp", "partial", "full", "lora")          # the four transfer methods (H1, H2)
LABELS = {"scratch": "Train từ đầu", "lp": "Linear probing", "partial": "Partial FT (layer4)",
          "full": "Full fine-tuning", "lora": "LoRA"}
SHORT = {"scratch": "Scratch", "lp": "LP", "partial": "Partial FT", "full": "Full FT", "lora": "LoRA"}
FEATURE_DIM = 2048
_BN = nn.modules.batchnorm._BatchNorm


class LoRAConv2d(nn.Module):
    """y = conv(x) + (alpha / r) · B(A(x)), with conv frozen. A has the conv's kernel, stride and
    padding and r output channels; B is a 1×1 conv back to the output channels and starts at
    zero, so the wrapped layer starts exactly equal to the pretrained one."""

    def __init__(self, base: nn.Conv2d, r: int = 8, alpha: float = 16.0):
        super().__init__()
        if base.groups != 1:
            raise ValueError("LoRAConv2d supports groups = 1 only")
        self.base = base
        self.lora_A = nn.Conv2d(base.in_channels, r, base.kernel_size, base.stride, base.padding, base.dilation,
                                bias=False)
        self.lora_B = nn.Conv2d(r, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.scale = float(alpha) / float(r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_B(self.lora_A(x)) * self.scale


def add_lora(model: nn.Module, r: int, alpha: float) -> int:
    """Wrap every Conv2d inside layer1-layer4 (including downsample convs). Returns how many."""
    n = 0
    for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
        for parent in list(stage.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Conv2d):
                    setattr(parent, name, LoRAConv2d(child, r, alpha))
                    n += 1
    return n


@torch.no_grad()
def merge_lora(model: nn.Module) -> int:
    """Fold every LoRA update into its convolution, in place: W' = W0 + (alpha / r) · B ∘ A.

    Exact (up to float rounding): A has the convolution's kernel, stride, padding and dilation, and
    B is a 1×1 convolution with stride 1, so B(A(x)) is a convolution whose kernel is
    sum_r B[o, r] · A[r, i, :, :]. After merging the network is a plain ResNet-50, so prediction
    costs the same as for the other methods. Returns how many layers were merged."""
    n = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRAConv2d):
                base = child.base
                delta = torch.einsum("or,rikl->oikl", child.lora_B.weight[:, :, 0, 0], child.lora_A.weight)
                base.weight.add_(delta * child.scale)
                setattr(parent, name, base)
                n += 1
    return n


def build_model(method: str, num_classes: int, weights: Optional[str] = "IMAGENET1K_V2",
                lora_r: int = 8, lora_alpha: float = 16.0) -> nn.Module:
    """ResNet-50 with a new ``Linear(2048, num_classes)`` head. ``scratch`` ignores ``weights``."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    if method == "scratch" or weights is None or str(weights).lower() == "none":
        if method == "scratch":
            model = resnet50(weights=None)
        else:
            with torch.random.fork_rng(devices=[]):    # tests only: the same random "pretrained" backbone
                torch.manual_seed(0)
                model = resnet50(weights=None)
    else:
        model = resnet50(weights=getattr(ResNet50_Weights, str(weights)))
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    if method == "lora":
        add_lora(model, lora_r, lora_alpha)
    return model


def forward_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
    return torch.flatten(model.avgpool(x), 1)


def is_new(name: str, method: str) -> bool:
    """Newly initialised parameter (not loaded from ImageNet)."""
    return method == "scratch" or name.startswith("fc.") or ".lora_" in name


def trainable(name: str, method: str) -> bool:
    if method in ("scratch", "full"):
        return True
    if method == "lp":
        return name.startswith("fc.")
    if method == "partial":
        return name.startswith("layer4.") or name.startswith("fc.")
    if method == "lora":
        return name.startswith("fc.") or ".lora_" in name
    raise ValueError(f"Unknown method {method!r}")


def bn_trains(module_name: str, method: str) -> bool:
    if method in ("scratch", "full"):
        return True
    if method == "partial":
        return module_name.startswith("layer4.")
    return False


def configure(model: nn.Module, method: str) -> None:
    for name, p in model.named_parameters():
        p.requires_grad = trainable(name, method)


def set_train_mode(model: nn.Module, method: str) -> None:
    """Eval mode everywhere except BN layers in a trained part (ResNet-50 has no dropout)."""
    model.eval()
    for name, m in model.named_modules():
        if isinstance(m, _BN) and bn_trains(name, method):
            m.train()


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def param_groups(model: nn.Module, method: str, lr_pretrained: float, lr_new: float,
                 weight_decay: float) -> List[Dict]:
    pre, new = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (new if is_new(name, method) else pre).append(p)
    groups = []
    if pre:
        groups.append({"params": pre, "lr": lr_pretrained, "weight_decay": weight_decay, "name": "pretrained"})
    if new:
        groups.append({"params": new, "lr": lr_new, "weight_decay": weight_decay, "name": "new"})
    return groups


@torch.no_grad()
def frozen_checks(model: nn.Module, reference_state: Dict[str, torch.Tensor], method: str) -> Dict:
    """Did the parameters the method may not train, and the statistics of BN layers it does not
    train, stay exactly as in ``reference_state``?"""
    state = model.state_dict()
    max_param, max_stat, n_param, n_stat = 0.0, 0.0, 0, 0
    for k, v in state.items():
        if k.endswith("num_batches_tracked"):
            continue
        module = k.rsplit(".", 1)[0]
        if "running_" in k:
            if bn_trains(module, method):
                continue
            n_stat += 1
            max_stat = max(max_stat, (v.float().cpu() - reference_state[k].float().cpu()).abs().max().item())
        elif not trainable(k, method):
            n_param += 1
            max_param = max(max_param, (v.float().cpu() - reference_state[k].float().cpu()).abs().max().item())
    out = {}
    if n_param:
        out.update({"frozen_params_max_diff": max_param, "frozen_params_unchanged": max_param == 0.0})
    if n_stat:
        out.update({"frozen_bn_stats_max_diff": max_stat, "frozen_bn_stats_unchanged": max_stat == 0.0})
    return out


def describe(methods: Iterable[str] = METHODS, lora_r: int = 8, lora_alpha: float = 16.0) -> Dict[str, Dict]:
    """Trainable parameters of each method (no weights needed)."""
    out = {}
    for m in methods:
        model = build_model(m, 6, weights="none", lora_r=lora_r, lora_alpha=lora_alpha)
        configure(model, m)
        out[m] = {"trainable": count_trainable(model), "total": count_total(model)}
    return out
