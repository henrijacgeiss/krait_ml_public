import torch

import torch.nn as nn
import numpy as np

import json
import os

from os import listdir
from os.path import isfile, join


class Standardizer(nn.Module):

    def __init__(self, use_cuda=False):
        # call base constructor
        super(Standardizer, self).__init__()

        self._sum = 0.0
        self._sumsq = 0.0
        self._count = 0
        self._use_cuda = use_cuda

        self.mean = 0.0
        self.std = 1.0

        self.frozen = False

    def forward(self, inputs):
        if not self.frozen:
            self.update_mean_std(inputs.detach().cpu().numpy())
        mean = torch.tensor(self.mean).cuda() if self._use_cuda else torch.tensor(self.mean)
        std = torch.tensor(self.std).cuda() if self._use_cuda else torch.tensor(self.std)
        return (inputs - mean) / std

    def freeze(self):
        self.frozen = True

    def unfreeze(self):
        self.frozen = False

    def update_mean_std(self, x):
        self._sum += x.sum(axis=0).ravel()
        self._sumsq += np.square(x).sum(axis=0).ravel()
        self._count += np.array([len(x)])
        self.mean = self._sum / self._count
        self.std = np.sqrt(np.maximum((self._sumsq / self._count) - np.square(self.mean), 1e-3))


class FlattenedStandardizer(nn.Module):

    def __init__(self, device, array_mask):
        # call base constructor
        super().__init__()

        self._sum = 0.0
        self._sumsq = 0.0
        self._count = 0

        self.mean = 0.0
        self.std = 1.0

        self.device = device
        self.array_mask = array_mask

        self.frozen = False

    def forward(self, inputs, entry_mask=None): # TODO: Validate this with demo data
        og_shape = inputs.shape
        inputs_flat = inputs.flatten(end_dim=-2)

        if not self.frozen:
            self.update_mean_std(inputs_flat.detach().cpu().numpy(), entry_mask=entry_mask)

        mean = torch.tensor(self.mean).to(self.device)
        std = torch.tensor(self.std).to(self.device)

        standardized_flat = (inputs - mean) / std
        return standardized_flat.reshape(og_shape)

    def inverse(self, inputs):
        og_shape = inputs.shape
        inputs_flat = inputs.flatten(end_dim=-2)
        mean = torch.tensor(self.mean).to(self.device)
        std = torch.tensor(self.std).to(self.device)
        standardized_flat = inputs_flat * std + mean
        return standardized_flat.reshape(og_shape)

    def freeze(self):
        self.frozen = True

    def unfreeze(self):
        self.frozen = False

    def update_mean_std(self, x_flat, entry_mask=None):
        x_type_masked = x_flat * self.array_mask
        self._sum += x_type_masked.sum(axis=0).ravel()
        self._sumsq += np.square(x_type_masked).sum(axis=0).ravel()
        self._count += np.array([len(x_type_masked)]) if entry_mask is None else entry_mask.sum().detach().cpu().numpy()
        self.mean = self._sum / self._count
        self.std = np.sqrt(np.maximum((self._sumsq / self._count) - np.square(self.mean), 1e-3))
        self.std[np.invert(self.array_mask)] = 1.0


def find_file_by_type_and_filter(path, file_type, name_filter):
    found_files = [f for f in listdir(path) if isfile(join(path, f))
                    and f.endswith(file_type)
                    and name_filter in f]

    file = None
    if len(found_files) == 0:
        raise ValueError('No models found in the specified path')
    elif len(found_files) == 1:
        file = os.path.join(path, found_files[0])
    else:
        raise ValueError('Multiple matching files found in the specified path. Please narrow down the name filter!')

    return file


def load_torch_model_from_weights(
    model_factory,
    experiment_path,
    seed,
    model_name_filter='model',
    load_standardizer=False,
    standardizer_name_filter='standardizer',
    return_hparams=False,
    override_params=None,
):
    with open(os.path.join(experiment_path, 'EXPERIMENT_INFO.json')) as f:
        hparams = json.load(f)

    models_path = os.path.join(experiment_path, 'models', str(seed))
    model_weights_file = find_file_by_type_and_filter(models_path, '.pth', model_name_filter)
    weights = torch.load(model_weights_file, weights_only=True, map_location=torch.device('cpu'))

    pytorch_total_params = sum(p.numel() for p in weights.values())
    print('Total number of loaded parameters: ', pytorch_total_params)

    if override_params is not None:
        for key, value in override_params.items():
            if key in hparams:
                hparams[key] = value
            else:
                raise ValueError(f"Key {key} not found in hyperparameters.")

    torch_model = model_factory(hparams)
    torch_model.load_state_dict(weights)

    if load_standardizer:
        standardizer_file = find_file_by_type_and_filter(models_path, '.json', standardizer_name_filter)
        with open(standardizer_file) as f:
            stand_params = json.load(f)

        model_standardizer = FlattenedStandardizer(device='cpu',
                array_mask=torch.tensor(stand_params['array_mask']))

        model_standardizer.mean = torch.tensor(stand_params['mean'])
        model_standardizer.std = torch.tensor(stand_params['std'])
        model_standardizer.freeze()

        if return_hparams:
            return torch_model, model_standardizer, hparams
        return torch_model, model_standardizer
    else:
        if return_hparams:
            return torch_model, hparams
        return torch_model


def naive_torch_device_self_assignment(process_seed):
    if not torch.cuda.is_available():
        return 'cpu'
    elif torch.cuda.device_count() > 1:
        return f'cuda:{process_seed % torch.cuda.device_count()}'
    else:
        return 'cuda'
