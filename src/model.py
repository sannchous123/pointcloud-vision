import numpy as np
from torch import nn


def build_model():
    return nn.Sequential(
        nn.Linear(3, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )


def object_features(heights):
    magnitude = np.abs(heights)
    return [heights.mean(), magnitude.mean(), magnitude.max()]