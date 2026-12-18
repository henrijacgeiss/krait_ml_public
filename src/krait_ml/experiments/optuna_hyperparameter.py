import optuna
from abc import ABC, abstractmethod


class OptunaHyperparameter(ABC):

    def __init__(self, name):
        self.name = name

    @abstractmethod
    def suggestion_for(self, trial):
        pass


class IntegerOptunaHyperparameter(OptunaHyperparameter):

    def __init__(self, name, low, high):
        super().__init__(name)
        self.low = low
        self.high = high

    def suggestion_for(self, trial):
        return trial.suggest_int(self.name, self.low, self.high)


class FloatOptunaHyperparameter(OptunaHyperparameter):

    def __init__(self, name, low, high, log_mode=False):
        super().__init__(name)
        self.low = low
        self.high = high
        self.log_mode = log_mode

    def suggestion_for(self, trial):
        return trial.suggest_float(self.name, self.low, self.high, log=self.log_mode)


class CategoricalOptunaHyperparameter(OptunaHyperparameter):

    def __init__(self, name, choices):
        super().__init__(name)
        self.choices = choices

    def suggestion_for(self, trial):
        return trial.suggest_categorical(self.name, self.choices)
