import torch.nn as nn
from torchvision import models


class ConvNeXtWBC(nn.Module):
    """ConvNeXt-Tiny avec double tête : groupe morphologique + classe fine."""

    def __init__(self, num_groups, num_classes):
        super().__init__()
        self.base = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        in_feats = self.base.classifier[2].in_features
        self.base.classifier[2] = nn.Identity()
        self.head_group = nn.Linear(in_feats, num_groups)
        self.head_fine  = nn.Linear(in_feats, num_classes)

    def forward(self, x):
        f = self.base(x)
        return self.head_group(f), self.head_fine(f)