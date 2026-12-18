import json
import logging
import os
from abc import ABC, abstractmethod
from datetime import datetime

import numpy as np

from krait_ml.experiments.experiment_hyperparameter import (
    ExperimentHyperparameter,
    LearningCurriculumHyperparameter,
)
from krait_ml.experiments.metric_loggers import (
    AbstractMetricLogger,
    AimMetricLogger,
    MultiMetricLogger,
    NoOpMetricLogger,
    NpyFileMetricLogger,
    WandBMetricLogger,
)
from krait_ml.experiments.model_savers import (
    MushroomAgentSaver,
    NoOpModelSaver,
    SB3ModelSaver,
    TorchModelSaver,
)
from krait_ml.utils.git_utils import get_git_hash
from krait_ml.utils.cpu_core_util import get_safe_physical_cores


class AbstractExperiment(ABC):
    LOGGING_FORMAT = (
        "%(asctime)s.%(msecs)03d %(levelname)s %(module)s - %(funcName)s: %(message)s"
    )
    LOGGING_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
    EXPERIMENT_START_SERIALIZATION_DATE_FORMAT = "%Y%m%d_%H%M%S"

    LOGGING_DIR_NAME = "logs/"
    MODEL_SAVING_DIR_NAME = "models/"
    METRICS_DIR_NAME = "metrics/"

    EXPERIMENT_INFO_FILE_NAME = "EXPERIMENT_INFO.json"

    MESSAGE_LOGGING_MODES = ["LOG_FILE", "CONSOLE", "CUSTOM"]

    METRIC_LOGGING_MODES = ["NONE", "AIM", "NPY_FILE", "WANDB", "CUSTOM"]

    DATA_WRITING_MODES = ["NONE", "CUSTOM"]

    MODEL_SAVING_MODES = ["NONE", "TORCH_WEIGHTS", "SB3", "CUSTOM", "MUSHROOM"]

    def __init__(
        self,
        name: str,
        seed: int,
        experiment_start_time: datetime,
        out_path: str = "out/",
        message_logging_to: str = "LOG_FILE",
        metric_logging_to: str = "NONE",
        data_writing_to: str = "NONE",
        model_saving_to: str = "NONE",
        parent_study_name=None,
        is_optuna_trial=False,
        aim_repo_path=None,
        pin_to_core=False,
        core_pinning_id: int = -1,
    ):
        assert message_logging_to in AbstractExperiment.MESSAGE_LOGGING_MODES, (
            f"Message logging mode {message_logging_to} not supported!"
        )

        metric_logger_types = metric_logging_to.split("+")
        for metric_logger_type in metric_logger_types:
            assert metric_logger_type in AbstractExperiment.METRIC_LOGGING_MODES, (
                f"Metric logging mode {metric_logger_type} not supported!"
            )

        assert data_writing_to in AbstractExperiment.DATA_WRITING_MODES, (
            f"Data writing mode {data_writing_to} not supported!"
        )
        assert model_saving_to in AbstractExperiment.MODEL_SAVING_MODES, (
            f"Model saving mode {model_saving_to} not supported!"
        )

        self.name = name
        self.seed = seed

        if core_pinning_id >= 0:
            self.core_pinning_id = core_pinning_id
        else:
            self.core_pinning_id = seed

        # Base path for the output of this run, here the aim repository will be expected
        self.out_path = out_path

        # Subfolder of out_path where logging etc. will be done
        self._run_write_path = ""

        # All kinds of loggers and savers
        self.message_logging_to = message_logging_to
        self.metric_logging_to = metric_logging_to
        self.data_writing_to = data_writing_to
        self.model_saving_to = model_saving_to
        self.message_logger = None
        self.metric_logger = None
        self.data_writer = None
        self.model_saver = None

        # Not the start time of this specific seed, but of the overall experiment!
        # Should only be used for reference purposes like naming log files/folders
        self.experiment_start_time = experiment_start_time
        self.serialized_experiment_start_time = self.experiment_start_time.strftime(
            AbstractExperiment.EXPERIMENT_START_SERIALIZATION_DATE_FORMAT
        )

        self.parent_study_name = parent_study_name

        self.git_hash = get_git_hash()

        self.is_optuna_trial = is_optuna_trial

        self.aim_repo_path = aim_repo_path

        self.pin_to_core = pin_to_core

        # Flag that ensures that the experiment is only executed once
        self.completed = False

        self.old_cores = None

    def _pin_to_core(self):
        self.old_cores = os.sched_getaffinity(0)
        physical_cores = get_safe_physical_cores()
        core_to_pin = physical_cores[self.core_pinning_id % len(physical_cores)]
        print(physical_cores)
        self.message_logger.info(f"Pinning to core: {str(core_to_pin)}")
        try:
            os.sched_setaffinity(0, {core_to_pin})
            print(f"Pinned process to core {core_to_pin}.")

            os.environ["OMP_NUM_THREADS"] = "1"
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            os.environ["MKL_NUM_THREADS"] = "1"
            os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
            os.environ["NUMEXPR_NUM_THREADS"] = "1"
        except AttributeError as e:
            raise RuntimeError("Core pinning not supported on this OS!")

    def _unpin_from_core(self):
        try:
            if self.old_cores is not None:
                os.sched_setaffinity(0, self.old_cores)

            os.environ["OMP_NUM_THREADS"] = "2"
            os.environ["OPENBLAS_NUM_THREADS"] = "2"
            os.environ["MKL_NUM_THREADS"] = "2"
            os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
            os.environ["NUMEXPR_NUM_THREADS"] = "2"
        except AttributeError as e:
            raise RuntimeError("Core pinning not supported on this OS!")


    def _common_internal_setup_routine(self):
        if self.pin_to_core:
            self._pin_to_core()

        self._init_run_write_path()
        self._init_message_logging()
        self._init_metric_logging()
        self._init_data_writing()
        self._init_model_saving()

        assert self.message_logger is not None, "Logger not initialized!"
        self.message_logger.info("Setting up experiment...")
        self.seeding()
        self.setup_experiment()
        self._write_run_info_file()

        assert isinstance(self.metric_logger, AbstractMetricLogger)
        self.metric_logger.log_all_hyperparameters(self.get_hparam_dict())

    def _common_internal_finalization_routine(self):
        self.message_logger.info("Finalizing Experiment...")
        self.finalize_experiment()

        self.message_logger.info("Experiment completed!")
        self.metric_logger.finalize()
        self.completed = True

    def _write_run_info_file(self):
        run_info_file = os.path.join(
            self._run_write_path, AbstractExperiment.EXPERIMENT_INFO_FILE_NAME
        )

        if os.path.isfile(run_info_file):
            return

        with open(run_info_file, "w") as f:
            json.dump(self.get_hparam_dict(), f, indent=4)

    def _init_run_write_path(self):
        write_path = self.out_path

        if self.parent_study_name is not None:
            write_path = os.path.join(write_path, self.parent_study_name)

        write_path = os.path.join(write_path, self.name)
        write_path = os.path.join(write_path, self.serialized_experiment_start_time)
        self._run_write_path = write_path

        os.makedirs(self._run_write_path, exist_ok=True)

    def _init_message_logging(self, exists_ok=False):
        if self.message_logging_to == "LOG_FILE":
            self.message_logger = logging.getLogger()
            if self.message_logger.hasHandlers():
                self.message_logger.handlers.clear()

            log_file = os.path.join(
                self._run_write_path, AbstractExperiment.LOGGING_DIR_NAME
            )
            log_file = os.path.join(log_file, str(self.seed))
            os.makedirs(log_file, exist_ok=exists_ok)
            log_file = os.path.join(log_file, "level_info.log")

            handler = logging.FileHandler(log_file, encoding="utf-8")
            formatter = logging.Formatter(
                AbstractExperiment.LOGGING_FORMAT,
                AbstractExperiment.LOGGING_DATE_FORMAT,
            )
            self.message_logger.setLevel(logging.INFO)
            handler.setFormatter(formatter)
            self.message_logger.addHandler(handler)
        elif self.message_logging_to == "CONSOLE":
            self.message_logger = logging.getLogger()
            if self.message_logger.hasHandlers():
                self.message_logger.handlers.clear()

            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                AbstractExperiment.LOGGING_FORMAT,
                AbstractExperiment.LOGGING_DATE_FORMAT,
            )
            self.message_logger.setLevel(logging.INFO)
            handler.setFormatter(formatter)
            self.message_logger.addHandler(handler)
        elif self.message_logging_to == "CUSTOM":
            self.message_logger = self.build_custom_message_logger()
        else:
            raise NotImplementedError(
                f"Strategy {self.message_logging_to} not implemented for message logging!"
            )

    def _init_metric_logging(self, exists_ok=False):
        if "+" in self.metric_logging_to:
            metric_logger_types = self.metric_logging_to.split("+")
            self.metric_logger = MultiMetricLogger(
                [
                    self._build_metric_logger_of_type(
                        metric_logger_type, exists_ok=exists_ok
                    )
                    for metric_logger_type in metric_logger_types
                ]
            )
        else:
            self.metric_logger = self._build_metric_logger_of_type(
                self.metric_logging_to, exists_ok=exists_ok
            )

    def _build_metric_logger_of_type(self, metric_logger_type, exists_ok=False):
        if metric_logger_type == "NONE":
            return NoOpMetricLogger()
        elif metric_logger_type == "NPY_FILE":
            metrics_dir = os.path.join(
                self._run_write_path, AbstractExperiment.METRICS_DIR_NAME
            )
            metrics_dir = os.path.join(metrics_dir, str(self.seed))
            os.makedirs(metrics_dir, exist_ok=exists_ok)
            return NpyFileMetricLogger(log_path=metrics_dir)
        elif metric_logger_type == "AIM":
            aim_exp_name = self.parent_study_name if self.is_optuna_trial else self.name
            return AimMetricLogger(
                experiment_name=aim_exp_name,
                log_path=(
                    self.aim_repo_path
                    if self.aim_repo_path is not None
                    else self.out_path
                ),
            )
        elif metric_logger_type == "WANDB":
            wandb_exp_name = (
                self.parent_study_name if self.is_optuna_trial else self.name
            )
            return WandBMetricLogger(
                experiment_name=wandb_exp_name, log_path=self.out_path
            )
        elif self.metric_logging_to == "CUSTOM":
            return self.build_custom_metric_logger()
        else:
            raise NotImplementedError(
                f"Strategy {self.metric_logging_to} not implemented for metric logging!"
            )

    def _init_data_writing(self):
        if self.data_writing_to == "NONE":
            self.data_writer = None
        elif self.data_writing_to == "CUSTOM":
            self.data_writer = self.build_custom_data_writer()
        else:
            raise NotImplementedError(
                f"Strategy {self.data_writing_to} not implemented for data writing!"
            )

    def _init_model_saving(self):
        if self.model_saving_to == "NONE":
            self.model_saver = NoOpModelSaver()
        elif self.model_saving_to == "TORCH_WEIGHTS":
            torch_model_path = os.path.join(
                self._run_write_path, AbstractExperiment.MODEL_SAVING_DIR_NAME
            )
            torch_model_path = os.path.join(torch_model_path, str(self.seed))
            os.makedirs(torch_model_path, exist_ok=False)  # This should never fail
            self.model_saver = TorchModelSaver(save_path=torch_model_path)
        elif self.model_saving_to == "SB3":
            model_path = os.path.join(
                self._run_write_path, AbstractExperiment.MODEL_SAVING_DIR_NAME
            )
            model_path = os.path.join(model_path, str(self.seed))
            os.makedirs(model_path, exist_ok=False)  # This should never fail
            self.model_saver = SB3ModelSaver(save_path=model_path)
        elif self.model_saving_to == "MUSHROOM":
            model_path = os.path.join(
                self._run_write_path, AbstractExperiment.MODEL_SAVING_DIR_NAME
            )
            model_path = os.path.join(model_path, str(self.seed))
            os.makedirs(model_path, exist_ok=False)  # This should never fail
            self.model_saver = MushroomAgentSaver(save_path=model_path)
        elif self.model_saving_to == "CUSTOM":
            self.model_saver = self.build_custom_model_saver()
        else:
            raise NotImplementedError(
                f"Strategy {self.model_saving_to} not implemented for model saving!"
            )

    def get_hparam_dict(self):
        info_json = {}

        for attribute, value in self.__dict__.items():
            if attribute in ["completed", "seed"]:
                continue
            elif type(value) in [int, float, str, bool]:  # TODO: Add nesting support
                info_json[attribute] = value
            elif type(value) == np.ndarray:
                info_json[attribute] = value.tolist()
            elif isinstance(value, ExperimentHyperparameter):
                info_json[attribute] = value()
                if isinstance(value, LearningCurriculumHyperparameter):
                    info_json[attribute + "_starts_at"] = value.starts_at
                    info_json[attribute + "_param_val"] = value.param_val

        return info_json

    def build_custom_message_logger(self):
        pass

    def build_custom_metric_logger(self):
        pass

    def build_custom_data_writer(self):
        pass

    def build_custom_model_saver(self):
        pass

    @abstractmethod
    def setup_experiment(self):
        pass

    @abstractmethod
    def finalize_experiment(self):
        pass

    @abstractmethod
    def seeding(self):
        pass

    def sequential_post_experiment_routine(self):
        pass


class NonPrunableExperiment(AbstractExperiment):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def __call__(self):
        self._start_experiment_orchestration()

    def _start_experiment_orchestration(self):
        assert not self.completed, "Experiment already completed!"

        self._common_internal_setup_routine()
        self.message_logger.info("Starting Experiment...")
        self.execute_experiment()
        self._common_internal_finalization_routine()

    @abstractmethod
    def execute_experiment(self):
        pass


class PrunableExperiment(AbstractExperiment):
    def __init__(self, n_pruning_epochs, **kwargs):
        super().__init__(**kwargs)
        self.n_pruning_epochs = n_pruning_epochs
        self.pruning_epoch = 0

    def __call__(self):
        while not self.completed:
            self.run_one_pruning_epoch()

    def run_one_pruning_epoch(self):
        assert not self.completed, "Experiment already completed!"

        # In first epoch, initialize everything
        if self.pruning_epoch == 0:
            self._common_internal_setup_routine()

        self.message_logger.info(f"Starting pruning epoch {self.pruning_epoch}...")

        # Do experimentation
        self.execute_experiment_for_one_pruning_epoch()

        # Advance pruning epoch
        self.pruning_epoch += 1
        if self.pruning_epoch == self.n_pruning_epochs:
            self._common_internal_finalization_routine()

    @abstractmethod
    def execute_experiment_for_one_pruning_epoch(self):
        pass
