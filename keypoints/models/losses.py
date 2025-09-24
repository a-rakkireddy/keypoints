import torch
import torchvision as tv
from torch import nn as nn
from torch.nn import functional as F

""" loss functions """


class PerceptualLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        vgg = tv.models.vgg19(pretrained=True).features.to(device).eval()
        for param in vgg.parameters():
            param.requires_grad = False
        # Select a sequence of layers to compute features progressively
        # Using indices aligned with VGG19 features children
        selected_indices = [3, 8, 17, 26, 35]
        self.slices = nn.ModuleList()
        start = 0
        for idx in selected_indices:
            self.slices.append(nn.Sequential(*[vgg[i] for i in range(start, idx + 1)]).to(device))
            start = idx + 1
        self.loss = nn.MSELoss()
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device))
        # Debug buffers for external inspection
        self.last_recon_feats = None
        self.last_target_feats = None

    def _extract_features(self, x):
        x = (x - self.mean) / self.std
        feats = []
        current = x
        for block in self.slices:
            current = block(current)
            feats.append(current)
        return feats

    def forward(self, reconstructed_x, target_x):
        recon_feats = self._extract_features(reconstructed_x)
        target_feats = self._extract_features(target_x)
        # Store for debugging
        self.last_recon_feats = [f.detach() for f in recon_feats]
        self.last_target_feats = [f.detach() for f in target_feats]
        total = 0.0
        for rf, tf in zip(recon_feats, target_feats):
            total = total + self.loss(rf, tf)
        return total


class FlowfieldDiscountedLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, source, target, flowfield):
        loss = F.mse_loss(source, target, reduction='none')
        bad_bits = flowfield ** 2
        bad_bits[bad_bits <= 1.0] = 1.0
        bad_bits[bad_bits > 1.0] = 0
        mask = torch.prod(bad_bits, 3).expand(1, -1, -1, -1).permute(1, 0, 2, 3)
        loss = loss * mask
        return torch.sum(loss)


class DiscountBlackLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, source, target):
        """

        Ignores pixels with all channels set to zero
        Probably Not suitable for greyscale images

        :param source: image from network
        :param target: ground truth
        :return: the loss
        """
        loss = F.mse_loss(source, target, reduction='none')
        mask = torch.sum(target, dim=1, keepdim=True)
        mask[mask > 0.0] = 1.0
        mask[mask == 0.0] = 1e-6
        loss = loss * mask
        return torch.mean(loss), loss, mask