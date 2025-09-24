import torch
import torchvision as tv
from torch import nn as nn
from torch.nn import functional as F

""" loss functions """

class PerceptualLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        
        # Load the VGG19 model pre-trained on ImageNet
        vgg = tv.models.vgg19(pretrained=True).features.to(device).eval()
        
        # We don't want to train the VGG model, so we freeze its parameters
        for param in vgg.parameters():
            param.requires_grad = False
            
        # Define the layers to use for the perceptual loss.
        # We will capture the output *after* these layers.
        self.feature_layers_indices = {'3', '8', '17', '26', '35'}
        
        # Create a new sequential model that contains all VGG layers up to the last one we need
        self.vgg_features = nn.Sequential()
        for i, layer in enumerate(vgg.children()):
            self.vgg_features.add_module(str(i), layer)
            if str(i) in self.feature_layers_indices:
                # We stop adding layers after the last one we need
                if i == 35:
                    break

        self.loss = nn.MSELoss()
        
        # Normalization values for ImageNet
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device))

    def _get_features(self, x):
        # Normalize the input image
        x = (x - self.mean) / self.std
        
        features = {}
        # Pass the input through the VGG layers and capture the output at our desired indices
        for name, layer in self.vgg_features.named_children():
            x = layer(x)
            if name in self.feature_layers_indices:
                features[name] = x
        return features

    def forward(self, reconstructed_x, target_x):
        recon_features = self._get_features(reconstructed_x)
        target_features = self._get_features(target_x)

        total_loss = 0.0
        for name in recon_features.keys():
            total_loss += self.loss(recon_features[name], target_features[name])
            
        return total_loss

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