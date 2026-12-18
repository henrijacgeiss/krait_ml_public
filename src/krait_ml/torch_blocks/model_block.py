
import torch
import torch.nn as nn
import numpy as np


class TorchModelBlock(nn.Module):

    def __init__(self, in_shape: tuple, out_shape: tuple, **kwargs) -> None:
        assert isinstance(in_shape, tuple), "in_shape must be a tuple"
        assert isinstance(out_shape, tuple), "out_shape must be a tuple"

        super().__init__(**kwargs)

        self.in_shape = in_shape
        self.out_shape = out_shape


class ModelBlockSequence(TorchModelBlock):

    def __init__(self, block_sequence: list) -> None:
        super().__init__(block_sequence[0].in_shape, block_sequence[-1].out_shape)
        validate_block_sequence(block_sequence)
        self.block_sequence = nn.Sequential(*block_sequence)

    def forward(self, x):
        return self.block_sequence(x)

    @staticmethod
    def build(block_desc_tuples):
        res = []
        last_out_shape = []
        for block_desc in block_desc_tuples:
            if not isinstance(block_desc, tuple):
                raise Exception("block_desc must be a tuple")

            in_shape = block_desc[1]['in_shape']
            in_shape_inferred = [-1] * len(in_shape)

            for i, in_entry in enumerate(in_shape):
                if in_entry == 'infer':
                    in_shape_inferred[i] = int(last_out_shape[i])
                else:
                    in_shape_inferred[i] = int(in_entry)

            print(in_shape_inferred)
            block_desc[1]['in_shape'] = tuple(in_shape_inferred)
            block = block_desc[0](**block_desc[1])
            last_out_shape = block.out_shape
            res.append(block)
        return ModelBlockSequence(res)


def get_activation_function(name):
    if name == 'relu':
        return nn.ReLU()
    elif name == 'leaky_relu':
        return nn.LeakyReLU()
    elif name == 'tanh':
        return nn.Tanh()
    elif name == 'sigmoid':
        return nn.Sigmoid()
    elif name == "identity":
        return nn.Identity()
    elif name == "softmax":
        return nn.Softmax(dim=1)
    else:
        raise Exception(f"Activation function not recognized: {name}")


def validate_block_sequence(block_sequence):
    for block in block_sequence:
        if not isinstance(block, TorchModelBlock):
            raise Exception("block_sequence must be a list of TorchModelBlock instances")

    for i, block in enumerate(block_sequence):
        if i < len(block_sequence) - 1:
            assert block.out_shape == block_sequence[i + 1].in_shape, "Block sequence shapes do not match"
