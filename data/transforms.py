import torch


class TwoViewTransform:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image):
        return torch.stack((self.transform(image), self.transform(image)), dim=0)
