from abc import abstractmethod
import numpy as np

class ExperimentHyperparameter:

    def __init__(self, init_val):
        self.val = init_val
        self.at = -1

    def __call__(self):
        return self.val

    @abstractmethod
    def update(self):
        pass


class ConstantExperimentHyperparameter(ExperimentHyperparameter):

    def update(self):
        self.at += 1


class LearningCurriculumHyperparameter(ExperimentHyperparameter):

    def __init__(
        self,
        param_val,
        starts_at,
        ends_at=-1,
        init_val=0.0
    ):
        super().__init__(init_val=init_val)
        self.param_val = param_val
        self.starts_at = starts_at
        self.ends_at = ends_at
        self.init_val = init_val

    def update(self):
        self.at += 1
        if self.at >= self.starts_at:
            self.val = self.param_val
        if self.ends_at != -1 and self.at > self.ends_at:
            self.val = self.init_val


class AnnealedExperimentHyperparameter(ExperimentHyperparameter):

    def __init__(
        self,
        init_val,
        end_val,
        annealed_until,
    ):
        super().__init__(init_val=init_val)
        self.end_val = end_val
        self.annealed_until = annealed_until

    def update(self):
        self.at += 1
        if self.at >= self.annealed_until:
            self.val = self.end_val
        else:
            delta = (self.end_val - self.val) / (self.annealed_until - self.at)
            self.val += delta


class ExponentialAnnealedHyperparameter(ExperimentHyperparameter):
    def __init__(
        self,
        init_val,
        end_val,
        annealed_until,
    ):
        super().__init__(init_val=init_val)
        self.init_val = init_val
        self.end_val = end_val
        self.annealed_until = annealed_until

        self.rate = np.log(end_val/init_val) / (annealed_until-1)


    def update(self):
        self.at += 1

        if self.at >= self.annealed_until:
            self.val = self.end_val
        else:
            # Multiply by the constant factor each step
            self.val = self.init_val * np.exp(self.rate * self.at)
