import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

import numpy as np

from krait_ml.torch_blocks.model_block import TorchModelBlock, get_activation_function


class ConvBlock(TorchModelBlock):
    def __init__(self, in_shape, out_shape, kernel_size, activation, params):
        # in_shape = (C, H, W)
        # out_shape = (C)
        assert len(in_shape) == 3, 'Input shape must be (C, H, W)'
        assert isinstance(kernel_size, int), 'Kernel size must be an integer'

        if 'pool_size' in params.keys():
            assert isinstance(params['pool_size'], int), 'Pool size must be an integer'

        self.expected_height_in = in_shape[1]
        self.expected_width_in = in_shape[2]

        self.expected_height_out = self.calculate_output_size_after_pooling(
            self.expected_height_in,
            kernel_size=kernel_size,
            params=params,
        )
        self.expected_width_out = self.calculate_output_size_after_pooling(
            self.expected_width_in,
            kernel_size=kernel_size,
            params=params,
        )

        super().__init__(in_shape, (out_shape[0], self.expected_height_out, self.expected_width_out))

        self.conv = nn.Conv2d(
            in_channels=in_shape[0],
            out_channels=out_shape[0],
            kernel_size=kernel_size,
            stride=params.get('stride', 1),
            padding=params.get('padding', 0),
            dilation=params.get('dilation', 1),
            groups=params.get('groups', 1),
            bias=not params.get('batch_norm', False)
        )

        self.batch_norm = nn.BatchNorm2d(out_shape[0]) if params.get('batch_norm', False) else None

        self.activation = get_activation_function(activation)

        self.max_pool = nn.MaxPool2d(params['pool_size']) if params.get('pool_size', None) is not None else None # TODO: Check if this is correct

        #self._initialize_weights()

    def calculate_output_size_after_pooling(self, expected_img_size, kernel_size, params):

        size_before_pool = self.calculate_output_size(
            expected_img_size,
            kernel_size=kernel_size,
            stride=params.get('stride', 1),
            padding=params.get('padding', 0),
            dilation=params.get('dilation', 1)
        )

        if params.get('pool_size', None) is not None:
            # Defualt stride is equal to pool_size
            size_after_pool = self.calculate_output_size(
                size_before_pool,
                kernel_size=params['pool_size'],
                stride=params['pool_size'],
                padding=0,
                dilation=1
            )
            return size_after_pool
        else:
            return size_before_pool

    def calculate_output_size(self, input_size, kernel_size, stride, padding, dilation):
        # https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
        return np.floor(((input_size+2*padding-dilation*(kernel_size-1)-1)/stride)+1) # TODO: Validate

    def forward(self, x):
        x = self.conv(x)
        if self.batch_norm is not None:
            x = self.batch_norm(x)

        x = self.activation(x)

        if self.max_pool is not None:
            x = self.max_pool(x)
        return x

    def _initialize_weights(self):
        # Kaiming (He) initialization for Conv2d weights
        if hasattr(self, 'conv') and self.conv is not None:
            init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
            if self.conv.bias is not None:
                nn.init.constant_(self.conv.bias, 0)

        # BatchNorm2d: weights to 1, biases to 0
        if self.batch_norm is not None:
            nn.init.constant_(self.batch_norm.weight, 1)
            nn.init.constant_(self.batch_norm.bias, 0)
