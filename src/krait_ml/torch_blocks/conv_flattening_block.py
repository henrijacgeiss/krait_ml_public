import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

import numpy as np

from krait_ml.torch_blocks.model_block import TorchModelBlock, get_activation_function


class ConvFlatteningBlock(TorchModelBlock):

    def __init__(self, in_shape: tuple) -> None:
        assert len(in_shape) == 3, "Input shape must be C, H, W"
        super().__init__(in_shape, (np.prod(in_shape),))

    def forward(self, input):
        return input.flatten(start_dim=1)


class ConvGAPBlock(TorchModelBlock):

    def __init__(self, in_shape: tuple):
        assert len(in_shape) == 3, "Input shape must be C, H, W"
        super().__init__(in_shape, (in_shape[0],))

    def forward(self, input):
        return input.mean(dim=(2, 3))
