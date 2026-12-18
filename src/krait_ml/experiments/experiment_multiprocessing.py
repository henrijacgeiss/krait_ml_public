from torch.multiprocessing import Process, Queue, Pipe
import numpy as np
from krait_ml.experiments.abstract_experiment import PrunableExperiment
import optuna
import logging


class PruningEpochResultQueueMessage(object):

    def __init__(self, seed, epoch, payload):
        self.seed = seed
        self.epoch = epoch
        self.payload = payload

    def to_str(self):
        return f'epoch_result_{self.seed}_{self.epoch}_{self.payload}'


class ExperimentPruningPipe(object):

    def __init__(self):
        self.receiver_endpoint, self.sender_endpoint = Pipe(duplex=False)

    def send_resume_experiment(self):
        self.sender_endpoint.send(True)

    def send_prune_experiment(self):
        self.sender_endpoint.send(False)

    def await_decision(self):
        return self.receiver_endpoint.recv()


class MultiprocessingExperimentWrapper(Process):

    EXCEPTION_IN_PROCESS_MESSAGE = 'EXCEPTION_IN_PROCESS'

    def __init__(self,
                 exp_inst,
                 pruning_epoch_results_queue,
                 pruning_decision_pipe):
        self.exp_inst = exp_inst
        self.exp_seed = self.exp_inst.seed
        self.pruning_epoch_results_queue = pruning_epoch_results_queue
        self.pruning_decision_pipe = pruning_decision_pipe

        super().__init__()
        self.daemon = True

    def run(self):
        self.run_full_exp_and_queue_results()

    def run_full_exp_and_queue_results(self):
        while not self.exp_inst.completed:
            pruning_epoch = self.exp_inst.pruning_epoch if isinstance(self.exp_inst, PrunableExperiment) else 0
            try:
                if isinstance(self.exp_inst, PrunableExperiment):
                    self.exp_inst.run_one_pruning_epoch()
                else:
                    self.exp_inst()
                intermediate_result = getattr(self.exp_inst, self.exp_inst.OPTUNA_KPI)
            except Exception as e:
                self.exp_inst.message_logger.error(f'Exception occured in experiment process: {e}')
                self.exp_inst.message_logger.info(f'Queueing Error Message after Exception: {self.exp_seed} - {pruning_epoch}')
                self.pruning_epoch_results_queue.put(
                    PruningEpochResultQueueMessage(self.exp_seed, pruning_epoch,
                        MultiprocessingExperimentWrapper.EXCEPTION_IN_PROCESS_MESSAGE)
                )
                return

            self.exp_inst.message_logger.info(f'Queueing Result: {self.exp_seed} - {pruning_epoch} - {intermediate_result}')
            self.pruning_epoch_results_queue.put(
                PruningEpochResultQueueMessage(self.exp_seed, pruning_epoch, intermediate_result)
            )
            if not self.pruning_decision_pipe.await_decision():
                return


class OptunaMultiprocessingExperimentHandler():

    def __init__(
        self,
        experiment_instances,
        optuna_trial,
        score_reduction_callback=np.mean,
    ):

        self.experiment_instances = experiment_instances
        self.n_exps = len(experiment_instances)
        self.n_pruning_epochs = experiment_instances[0].n_pruning_epochs \
                                    if isinstance(experiment_instances[0], PrunableExperiment) else 1

        self.optuna_trial = optuna_trial

        self.score_reduction_callback = score_reduction_callback

        self.exp_procs = []
        self.final_optuna_kpi = None

    def __call__(self):
        self.pruning_decision_pipes = [ExperimentPruningPipe() for _ in range(self.n_exps)]
        self.pruning_result_message_queue = Queue()

        self.exp_procs = [MultiprocessingExperimentWrapper(
            self.experiment_instances[i],
            self.pruning_result_message_queue,
            self.pruning_decision_pipes[i]
        ) for i in range(self.n_exps)]

        logging.info('Starting Experiment Processses...')
        for exp_proc in self.exp_procs:
            exp_proc.start()

        logging.info('Awaiting result messages in main process...')
        self._orchestrate_until_done_or_pruned()
        self._await_and_close_all_processes()

    def _await_and_close_all_processes(self):
        logging.info('Joining Processes...')
        for exp_proc in self.exp_procs:
            exp_proc.join()
            exp_proc.close()

    def _orchestrate_until_done_or_pruned(self):
        epoch_counter = 0
        epoch_results = []
        while True:
            message = self.pruning_result_message_queue.get()
            assert message.epoch == epoch_counter
            logging.info(f'Got message from results queue: {message.to_str()}')

            if message.payload == MultiprocessingExperimentWrapper.EXCEPTION_IN_PROCESS_MESSAGE:
                logging.info('Exception occured in one of the experiment processes. Treating as pruned trial...')
                for pipe in self.pruning_decision_pipes:
                    pipe.send_prune_experiment()
                self._await_and_close_all_processes()
                # TODO: Maybe raise something else
                raise optuna.TrialPruned()

            epoch_results.append(message.payload)

            if len(epoch_results) == self.n_exps:  # All seeds completed this pruning epoch
                logging.info('Pruning Epoch Completed...')
                pruning_epoch_score = self.score_reduction_callback(epoch_results)
                logging.info(f'Intermediate Score: {pruning_epoch_score}')

                if not (epoch_counter + 1) == self.n_pruning_epochs:
                    logging.info('Checking for possible pruning...')
                    self._handle_optuna_pruning(pruning_epoch_score, epoch_counter)
                else:
                    logging.info('Final pruning epoch so pruning is skipped!')

                logging.info('Resuming trial...')
                for pipe in self.pruning_decision_pipes:
                    pipe.send_resume_experiment()

                epoch_counter += 1
                epoch_results = []
                if epoch_counter == self.n_pruning_epochs:
                    self.final_optuna_kpi = pruning_epoch_score
                    return

    def _handle_optuna_pruning(self, epoch_score, epoch_counter):
        self.optuna_trial.report(epoch_score, epoch_counter)
        if self.optuna_trial.should_prune():
            logging.info('Initiating trial prune...')
            for pipe in self.pruning_decision_pipes:
                pipe.send_prune_experiment()
            self._await_and_close_all_processes()
            raise optuna.TrialPruned()
