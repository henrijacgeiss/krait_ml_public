from abc import ABC, abstractmethod

import numpy as np


class AbstractMetricLogger(ABC):
    def __init__(self, log_path: str):
        self.log_path = log_path

    @abstractmethod
    def set_logging_interval(self, logging_interval):
        pass

    @abstractmethod
    def log_metric(self, metric_name, metric_value, step, context=None):
        pass

    @abstractmethod
    def log_all_hyperparameters(self, param_dict):
        pass

    @abstractmethod
    def finalize(self):
        pass


class MultiMetricLogger(AbstractMetricLogger):
    def __init__(self, metric_loggers):
        super().__init__("")
        self.metric_loggers = metric_loggers

    def set_logging_interval(self, logging_interval):
        for metric_logger in self.metric_loggers:
            metric_logger.set_logging_interval(logging_interval)

    def log_metric(self, metric_name, metric_value, step, context=None):
        for metric_logger in self.metric_loggers:
            metric_logger.log_metric(metric_name, metric_value, step, context=context)

    def log_all_hyperparameters(self, param_dict):
        for metric_logger in self.metric_loggers:
            metric_logger.log_all_hyperparameters(param_dict)

    def finalize(self):
        for metric_logger in self.metric_loggers:
            metric_logger.finalize()


class NoOpMetricLogger(AbstractMetricLogger):
    def __init__(self):
        super().__init__("")

    def set_logging_interval(self, logging_interval):
        pass

    def log_metric(self, metric_name, metric_value, step, context=None):
        pass

    def log_all_hyperparameters(self, param_dict):
        pass

    def finalize(self):
        pass


class NpyFileMetricLogger(AbstractMetricLogger):
    def __init__(self, log_every_n_steps=1, **kwargs):
        super().__init__(**kwargs)

        self.logged_metrics = {}
        self.steps = {}

        self.log_every_n_steps = log_every_n_steps

    def set_logging_interval(self, logging_interval):
        self.log_every_n_steps = logging_interval

    def _write_to_file(self, metric_name, metric_values, steps):
        data = np.array([steps, metric_values])
        metric_file_name = metric_name.replace(" ", "_")
        np.save(f"{self.log_path}/{metric_file_name}.npy", data)

    def log_metric(self, metric_name, metric_value, step, context=None):
        if step % self.log_every_n_steps == 0:
            if metric_name in self.logged_metrics:
                self.logged_metrics[metric_name].append(metric_value)
                self.steps[metric_name].append(step)
            else:
                self.logged_metrics[metric_name] = [metric_value]
                self.steps[metric_name] = [step]
            self._write_to_file(
                metric_name, self.logged_metrics[metric_name], self.steps[metric_name]
            )

    def log_all_hyperparameters(self, param_dict):
        pass

    def finalize(self):
        pass


class AimMetricLogger(AbstractMetricLogger):
    def __init__(self, experiment_name, log_every_n_steps=1, **kwargs):
        super().__init__(**kwargs)

        try:
            from aim import Run
        except ModuleNotFoundError as exc:
            if exc.name == "aim":
                raise ImportError(
                    "Aim logging requires the optional dependency. "
                    "Install it with: pip install 'krait_ml[aim]'"
                ) from exc
            raise

        print(f"Starting aim run at: {self.log_path}")
        self.run = Run(
            repo=self.log_path,
            experiment=experiment_name,
            log_system_params=False,
            system_tracking_interval=None,
        )

        if self.log_path.startswith("aim:"):
            self.log_every_n_steps = 5
        else:
            self.log_every_n_steps = log_every_n_steps

    def set_logging_interval(self, logging_interval):
        self.log_every_n_steps = logging_interval

    def log_metric(self, metric_name, metric_value, step, context=None):
        if step % self.log_every_n_steps == 0:
            self.run.track(metric_value, step=step, name=metric_name, context=context)

    def is_primitive(self, obj):
        return type(obj) in [int, float, str, bool]

    def log_all_hyperparameters(self, param_dict):
        hp_dict = {}
        for attribute, value in param_dict.items():
            if attribute == "completed":
                continue
            if self.is_primitive(value):
                hp_dict[attribute] = value
        hp_dict["log_every_n_steps"] = self.log_every_n_steps
        self.run["hparams"] = hp_dict

    def finalize(self):
        self.run.finalize()


class WandBMetricLogger(AbstractMetricLogger):
    def __init__(self, experiment_name, log_every_n_steps=1, **kwargs):
        super().__init__(**kwargs)

        try:
            import wandb
        except ModuleNotFoundError as exc:
            if exc.name == "wandb":
                raise ImportError(
                    "W&B logging requires the optional dependency. "
                    "Install it with: pip install 'krait_ml[wandb]'"
                ) from exc
            raise

        self.run = wandb.init(name=experiment_name)
        self.log_every_n_steps = log_every_n_steps

    def set_logging_interval(self, logging_interval):
        self.log_every_n_steps = logging_interval

    def log_metric(self, metric_name, metric_value, step, context=None):
        if step % self.log_every_n_steps == 0:
            self.run.log({metric_name: metric_value})

    def is_primitive(self, obj):
        return type(obj) in [int, float, str, bool]

    def log_all_hyperparameters(self, param_dict):
        hp_dict = {}
        for attribute, value in param_dict.items():
            if attribute == "completed":
                continue
            if self.is_primitive(value):
                hp_dict[attribute] = value
        hp_dict["log_every_n_steps"] = self.log_every_n_steps
        self.run.config.update(hp_dict)

    def finalize(self):
        self.run.finish()
