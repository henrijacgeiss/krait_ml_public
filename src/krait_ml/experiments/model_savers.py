from abc import ABC, abstractmethod
import torch
import os
import json
import numpy as np

class AbstractModelSaver(ABC):

    AVAILABLE_MODES = ['BEST', 'ALWAYS']

    def __init__(self, save_path: str):
        self.save_path = save_path
        self.mode = None

    @abstractmethod
    def saving_callback(self, base_name, model, epoch, context):
        pass

    def _get_saving_base_name(self, context):
        if 'base_name' in context:
            return context['base_name']
        else:
            return 'model'

    def save_model(self, model, epoch, context={}):
        if self.mode is None:
            if 'model_saving_mode' in context.keys():
                self.mode = context['model_saving_mode']
            else:
                self.mode = 'ALWAYS'

            if self.mode == 'BEST':
                self.best_score = -float('inf')
        else:
            assert self.mode == context['model_saving_mode'], 'No mode switching supported for now!'

        if self.mode == 'BEST':
            score = context['score']
            if score > self.best_score:
                self.best_score = score
                self.last_saved_epoch = epoch
                self.saving_callback(self._get_saving_base_name(context), model, epoch, context)
        elif self.mode == 'ALWAYS':
            self.saving_callback(self._get_saving_base_name(context), model, epoch, context)
        else:
            raise NotImplementedError(f"Mode {self.mode} not implemented for model saving!")


class NoOpModelSaver(AbstractModelSaver):

    def __init__(self):
        super().__init__('')

    def saving_callback(self, base_name, model, epoch, context={}):
        pass


class JsonDictSaver(AbstractModelSaver):

    def saving_callback(self, base_name, model, epoch, context={}):
        info_json = {}
        for attribute, value in model.__dict__.items():
            if type(value) in [int, float, str, bool]:  # TODO: Add nesting support
                info_json[attribute] = value
            if type(value) == np.ndarray:
                info_json[attribute] = value.tolist()

        with open(os.path.join(self.save_path, f'{str(base_name)}_epoch_{str(epoch)}.json'), 'w') as f:
            json.dump(info_json, f)


class TorchModelSaver(AbstractModelSaver):

    def saving_callback(self, base_name, model, epoch, context={}):
        torch.save(model.state_dict(), os.path.join(self.save_path, f'{str(base_name)}_epoch_{str(epoch)}.pth'))


class SB3ModelSaver(AbstractModelSaver):

    def saving_callback(self, base_name, model, epoch, context={}):
        model.save(os.path.join(self.save_path, f'{str(base_name)}_epoch_{str(epoch)}'))


class MushroomAgentSaver(AbstractModelSaver):

    def saving_callback(self, base_name, model, epoch, context={}):
        model.save(os.path.join(self.save_path, f'{str(base_name)}_epoch_{str(epoch)}.agent'), full_save=True)
