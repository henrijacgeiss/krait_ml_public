import os
import logging
import joblib
import multiprocessing as mp
from krait_ml.experiments.experiment_multiprocessing import OptunaMultiprocessingExperimentHandler

import optuna
from optuna.pruners import MedianPruner, NopPruner

from datetime import datetime

from krait_ml.utils.cli_arg_parse_utils import parse_cls_name_with_flags


class KraitExperimentScheduler(object):

    def __init__(self, experiment_impl, mp_thread_limit=-1):
        self.experiment_impl = experiment_impl
        self.mp_thread_limit = mp_thread_limit

    def schedule(
        self,
        seed=-1,
        n_seeds=-1,
        seed_offset=0,
        n_jobs=-1,
        parent_study_name=None,
        optuna_worker=False,
        optuna_db=None,
        n_optuna_trials=100,
        n_optuna_startup_trials=10,
        optuna_sampler = 'TPESampler',
        use_median_pruner = False,
        **kwargs
    ):
        assert seed >= -1, "Seed must be a non-negative integer or -1!"
        assert n_seeds >= -1, "Number of seeds must be a non-negative integer or -1!"
        assert n_jobs >= -1, "Number of jobs must be a non-negative integer or -1!"
        assert seed >= 0 or n_seeds >= 0 or optuna_worker, "Please provide a seed or a number of seeds for the experiment!"

        if seed >= 0:
            assert not (n_seeds >= 0 or optuna_worker), "Invalid config!"
            self.single_seed_mode(
                seed=seed,
                seed_offset=seed_offset,
                parent_study_name=parent_study_name,
                **kwargs
            )
        elif n_seeds >= 0 and not optuna_worker:
            self.joblib_seeds_mode(
                n_seeds=n_seeds,
                seed_offset=seed_offset,
                n_jobs=n_jobs,
                parent_study_name=parent_study_name,
                **kwargs
            )
        elif optuna_worker:
            assert n_seeds >= 0, "Invalid config!"
            assert parent_study_name is not None, "Optuna study name must be provided!"
            assert optuna_db is not None, "Optuna db must be provided!"
            self.optuna_worker_mode(
                n_seeds=n_seeds,
                n_jobs=n_jobs,
                optuna_db=optuna_db,
                optuna_study_name=parent_study_name,
                n_optuna_trials=n_optuna_trials,
                n_optuna_startup_trials=n_optuna_startup_trials,
                optuna_sampler=optuna_sampler,
                use_median_pruner=use_median_pruner,
                **kwargs
            )
        else:
            raise NotImplementedError("Invalid config!")

    def single_seed_mode(
        self,
        seed,
        seed_offset,
        parent_study_name,
        **kwargs
    ):
        logging.info(f"Running experiment with seed {seed}...")
        experiment_start_time = datetime.now()

        exp_inst = self.experiment_impl(
            seed=seed_offset+seed,
            experiment_start_time=experiment_start_time,
            parent_study_name=parent_study_name,
            core_pinning_id=seed,
            **kwargs
        )

        exp_inst()
        exp_inst.sequential_post_experiment_routine()

    def joblib_seeds_mode(
        self,
        n_seeds,
        seed_offset,
        n_jobs,
        parent_study_name,
        **kwargs
    ):
        logging.info(f"Running {n_seeds} experiments in parallel with {n_jobs} jobs...")

        if 'use_default_date' in kwargs.keys() and kwargs['use_default_date']:
            experiment_start_time = datetime(2000, 1, 1)
            del kwargs['use_default_date']
        else:
            experiment_start_time = datetime.now()

        experiment_seed_instances = [
            self.experiment_impl(
                seed=seed_offset+seed_i,
                experiment_start_time=experiment_start_time,
                parent_study_name=parent_study_name,
                core_pinning_id=seed_i,
                **kwargs
            ) for seed_i in range(n_seeds)
        ]

        joblib.Parallel(n_jobs=n_jobs, verbose=10,)(
            joblib.delayed(
                exp_inst
            )() for exp_inst in experiment_seed_instances
        )

        # Edge case where a sequential operation on the experiment instances is needed
        # Think very carefully about the STATE of the experiment that this thread sees
        for exp_inst in experiment_seed_instances:
            exp_inst.sequential_post_experiment_routine()

    def optuna_worker_mode(
        self,
        n_seeds,
        n_jobs,
        optuna_db,
        optuna_study_name,
        n_optuna_trials,
        n_optuna_startup_trials,
        optuna_sampler,
        use_median_pruner,
        **kwargs
    ):
        self._limit_multiprocessing_threading()

        # Needs to be set to 'spawn' when using cuda.
        # For other use cases, 'fork' is probably the faster option.
        logging.info("Setting multiprocessing start method to 'spawn'...")
        mp.set_start_method('spawn')

        if 'name' in kwargs.keys():
            del kwargs['name']

        def optuna_trial_func(trial):
            trial_start_time = datetime.now()

            # Suggest hyperparameters
            suggested_hyperparameters = {}
            for hparam_inst in self.experiment_impl.OPTUNA_HYPERPARAMETERS:
                suggested_hyperparameters[hparam_inst.name] = hparam_inst.suggestion_for(trial)

            # Build Experiment Instances (Seeds)
            experiment_seed_instances = [
                self.experiment_impl(
                    name=self._optuna_trial_name(optuna_study_name, suggested_hyperparameters, trial.number),
                    parent_study_name=optuna_study_name,
                    is_optuna_trial=True,
                    seed=seed_i,
                    experiment_start_time=trial_start_time,
                    **suggested_hyperparameters,
                    **kwargs) for seed_i in range(n_seeds)
            ]

            # Init and Start Multiprocessing
            multiprocessing_handler = OptunaMultiprocessingExperimentHandler(
                experiment_instances=experiment_seed_instances,
                optuna_trial=trial,
            )
            multiprocessing_handler()
            return multiprocessing_handler.final_optuna_kpi

        assert optuna_study_name is not None, "Optuna study name must be provided!"
        assert optuna_db is not None, "Optuna db must be provided!"

        optuna_sampler = self.build_optuna_sampler(optuna_sampler, n_startup_trials=n_optuna_startup_trials)
        optuna_pruner = MedianPruner(n_startup_trials=n_optuna_startup_trials) if use_median_pruner else NopPruner()

        logging.info(f"Running Optuna worker with db {optuna_db} and study {optuna_study_name}...")

        study = optuna.create_study(
            study_name=optuna_study_name,
            storage=optuna_db,
            load_if_exists=True,
            sampler=optuna_sampler,
            pruner=optuna_pruner,
        )
        study.optimize(optuna_trial_func, n_trials=n_optuna_trials)

    def build_optuna_sampler(self, optuna_sampler_ref, n_startup_trials):
        cls_ref, flags = parse_cls_name_with_flags(optuna_sampler_ref)

        optuna_sampler_cls = getattr(optuna.samplers, cls_ref)
        logging.info(f'Building Optuna sampler {optuna_sampler_cls} with flags {flags}...')

        if cls_ref in ['TPESampler', 'CmaEsSampler', 'GPSampler']:
            logging.info(f'Settting n_optuna_startup_trials to {n_startup_trials}...')
            return optuna_sampler_cls(n_startup_trials=n_startup_trials, **flags)
        else:
            return optuna_sampler_cls(**flags)

    @staticmethod
    def _optuna_trial_name(base_name, hparams, trial_number):
        res = base_name
        res += f"_trial_{trial_number}"
        #for name, val in hparams.items():
        #    res += f"_{name}_{str(val)[:8]}"
        return res

    def _limit_multiprocessing_threading(self):
        if self.mp_thread_limit > 0:
            os.environ["OMP_NUM_THREADS"] = str(self.mp_thread_limit)
            os.environ["OPENBLAS_NUM_THREADS"] = str(self.mp_thread_limit)
            os.environ["MKL_NUM_THREADS"] = str(self.mp_thread_limit)
            os.environ["VECLIB_MAXIMUM_THREADS"] = str(self.mp_thread_limit)
            os.environ["NUMEXPR_NUM_THREADS"] = str(self.mp_thread_limit)
