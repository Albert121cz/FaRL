# Portions of EarlyStoppingTrainer.__call__ are adapted from
# blueprint.ml.Trainer.__call__ (py-blueprint 0.0.1.post3), which is distributed
# under the following license:
#
# MIT License

# Copyright (c) 2021 Hao Yang (yanghao.alexis@foxmail.com)

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import os
from typing import List, Mapping, Optional, Union

import torch
import torch.distributed as dist
from torch import nn

from blueprint.context import Context
from blueprint.ml import DataProcessor, EMAConfig, Logger, Scorer, Task, Trainer
from blueprint.ml.stats import StatSummary
from blueprint.ml.task import ForwardFlags
from blueprint.ml.util import barrier

from ..network.farl.model import ResidualAttentionBlock


class EarlyStoppingTrainer(Trainer):
    """``blueprint.ml.Trainer`` with validation-based model selection.

    Every ``eval_interval`` epochs the model is scored on
    ``val_dataprocessor`` only. The weights of the best epoch according to
    ``val_metric`` are stored in ``<states_dir>/_best.pth``. Training stops
    after ``early_stopping_patience`` validations without an improvement
    larger than ``early_stopping_min_delta`` (or at ``max_epoches``). The best
    weights are then loaded and scored once on every ``eval_dataprocessors``
    entry (the test sets).

    Files starting with ``_`` are ignored by blueprint's state loading, so
    resuming still uses the regular periodic states.
    """

    BEST_STATES_FILE = "_best.pth"
    EARLY_STOPPING_FILE = "_early_stopping.pth"

    # The explicit signature is required: blueprint's builder only injects
    # `_ctx` when it is a named argument of `__init__`.
    def __init__(
        self,
        states_dir: str,
        outputs_dir: str,
        train_dataprocessor: DataProcessor,
        val_dataprocessor: DataProcessor,
        eval_dataprocessors: Mapping[str, DataProcessor],
        networks: Mapping[str, Union[nn.Module, EMAConfig]],
        task_module: Task,
        scorer: Scorer,
        optimizer_cfg: dict,
        logger: Logger,
        val_metric: str,
        val_metric_mode: str,
        early_stopping_patience: int,
        early_stopping_min_delta: float = 0.0,
        cont_opti: bool = True,
        num_states_kept: Optional[int] = None,
        max_epoches: Optional[int] = None,
        enable_amp: bool = False,
        compile_blocks: bool = False,
        states_save_interval: int = 1,
        eval_interval: int = 1,
        states_save_extra_steps: List[int] = [],
        _ctx: Optional[Context] = None,
    ):
        super().__init__(
            states_dir=states_dir,
            outputs_dir=outputs_dir,
            train_dataprocessor=train_dataprocessor,
            eval_dataprocessors=eval_dataprocessors,
            networks=networks,
            task_module=task_module,
            scorer=scorer,
            optimizer_cfg=optimizer_cfg,
            logger=logger,
            cont_opti=cont_opti,
            num_states_kept=num_states_kept,
            max_epoches=max_epoches,
            enable_amp=enable_amp,
            states_save_interval=states_save_interval,
            eval_interval=eval_interval,
            states_save_extra_steps=states_save_extra_steps,
            _ctx=_ctx,
        )

        if val_metric_mode not in {"min", "max"}:
            raise ValueError(
                f'val_metric_mode must be "min" or "max", got {val_metric_mode!r}'
            )
        if early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be at least 1")
        if max_epoches is None:
            raise ValueError("max_epoches is required as a hard cap")

        self.compile_blocks = compile_blocks
        self.val_dataprocessor = val_dataprocessor
        self.val_metric = val_metric
        self.val_metric_mode = val_metric_mode
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta

        self.best_score: Optional[float] = None
        self.best_epoch: Optional[int] = None
        self.num_bad_validations = 0
        self.stopped = False

    def __call__(self):
        if not dist.is_initialized():
            raise RuntimeError("Requires torch.distributed package to be initialized")
        self.rank = dist.get_rank()
        assert self.rank is not None
        self.world_size = dist.get_world_size()
        assert self.world_size is not None

        if self.rank == 0:
            os.makedirs(self.outputs_dir, exist_ok=True)
            os.makedirs(self.states_dir, exist_ok=True)

        self.epoch = 0
        self.global_step = 0

        self._load_train_states()
        self._load_early_stopping_state()

        self.task_module.setup_networks(self.networks)
        if self.compile_blocks:
            for net in self.networks.values():
                for module in net.modules():
                    if isinstance(module, ResidualAttentionBlock):
                        module.compile()
        task_module = nn.parallel.DistributedDataParallel(
            self.task_module.float().cuda(),
            device_ids=[torch.cuda.current_device()],
            find_unused_parameters=True,
        )

        # Same as blueprint.ml.Trainer.__call__, except for the evaluation part.
        while not self.stopped and self.epoch < self.max_epoches:
            barrier()

            task_module.train()
            loss_summary_this_epoch = StatSummary()

            self.optimizer_cfg.optimizer.zero_grad()
            num_steps = self.train_dataprocessor.num_steps_of_epoch(self.epoch)
            self.logger.log_info(
                f"There will be {num_steps} training steps in this epoch."
            )

            for step, data in enumerate(
                self.train_dataprocessor.iterate_input(self.epoch)
            ):
                time_to_save_outputs = step == num_steps - 1 or self.global_step == 0
                if step >= num_steps:
                    break

                if self.global_step in self.states_save_extra_steps:
                    self._save_train_states(losses=None)

                # forward
                with self._train_scope():
                    loss, named_losses, _, images = task_module(
                        data,
                        ForwardFlags(
                            with_losses=True,
                            with_outputs=False,
                            with_images=time_to_save_outputs,
                        ),
                    )

                    if self.debug_loss:
                        print(f"loss={loss.item()}")

                # backward
                self.optimizer_cfg.optimizer.zero_grad()
                # self.amp_scaler.
                self._backward(loss)

                # update
                self._optimizer_step()
                self.optimizer_cfg.scheduler_step(self.global_step)

                # accumulate loss values
                loss_summary_this_epoch.update(named_losses)

                # save output images at the end of each training epoch
                if time_to_save_outputs:
                    self.logger.log_numbers(
                        loss_summary_this_epoch.get_averages(),
                        global_step=self.global_step,
                        epoch=self.epoch,
                        tag="train",
                    )
                    self.logger.log_batched_images(
                        images,
                        global_step=self.global_step,
                        epoch=self.epoch,
                        tag="train",
                    )

                self.global_step += 1

            self.optimizer_cfg.scheduler_epoch(self.epoch)

            self.epoch += 1

            barrier()

            if self.epoch % self.eval_interval == 0:
                task_module.eval()
                self._validate()

            # Saved after validation, so a resumed run continues with the
            # early-stopping state that matches the loaded weights.
            if self.epoch % self.states_save_interval == 0:
                self._save_train_states(losses=None)
                self._save_early_stopping_state()

        # Training is over (early stopped or max_epoches reached); a rerun only
        # repeats the final test.
        self.stopped = True
        self._save_early_stopping_state()
        barrier()

        self._test_best()

    def _evaluate(self, dataprocessor: DataProcessor) -> Mapping[str, float]:
        self.scorer.init_evaluation()
        for result_data in dataprocessor.iterate_final_result(self.task_module):
            self.scorer.evaluate(result_data)
        return self.scorer.finalize_evaluation()

    def _validate(self):
        self.logger.log_info(
            f"validating on {self.val_dataprocessor.num_steps_of_epoch(0)} batches ..."
        )
        scores = self._evaluate(self.val_dataprocessor)
        self.logger.log_numbers(
            scores, global_step=self.global_step, epoch=self.epoch, tag="val"
        )

        # The scorers all-reduce their statistics, but take rank 0's value so
        # every rank makes exactly the same decision.
        score = torch.tensor(
            float(scores[self.val_metric]), dtype=torch.float64, device="cuda"
        )
        dist.broadcast(score, src=0)
        score = score.item()

        if self.best_score is None:
            improved = True
        elif self.val_metric_mode == "min":
            improved = score < self.best_score - self.early_stopping_min_delta
        else:
            improved = score > self.best_score + self.early_stopping_min_delta

        if improved:
            self.best_score = score
            self.best_epoch = self.epoch
            self.num_bad_validations = 0
            self._save_best_states()
        else:
            self.num_bad_validations += 1

        self.logger.log_info(
            f"val {self.val_metric}={score:.6f}, best={self.best_score:.6f} "
            f"at epoch {self.best_epoch}, {self.num_bad_validations}/"
            f"{self.early_stopping_patience} validations without improvement"
        )

        if self.num_bad_validations >= self.early_stopping_patience:
            self.stopped = True
            self.logger.log_info(
                f"early stopping at epoch {self.epoch}, "
                f"best epoch {self.best_epoch}"
            )
        barrier()

    def _save_best_states(self):
        if self.rank == 0:
            states = {
                "epoch": self.epoch,
                "global_step": self.global_step,
                "val_metric": self.val_metric,
                "val_score": self.best_score,
                "networks": {
                    name: net.state_dict() for name, net in self.networks.items()
                },
            }
            path = os.path.join(self.states_dir, self.BEST_STATES_FILE)
            torch.save(states, path + ".tmp")
            os.replace(path + ".tmp", path)
            self.logger.log_info(f"best states saved to {path}")

    def _early_stopping_state(self) -> dict:
        return {
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "num_bad_validations": self.num_bad_validations,
            "stopped": self.stopped,
            "epoch": self.epoch,
        }

    def _save_early_stopping_state(self):
        if self.rank == 0:
            path = os.path.join(self.states_dir, self.EARLY_STOPPING_FILE)
            torch.save(self._early_stopping_state(), path + ".tmp")
            os.replace(path + ".tmp", path)

    def _load_early_stopping_state(self):
        """Restores the early stopping state when resuming.

        The best score is always taken from `_best.pth` itself. It may come
        from epochs after the last periodic save that are now trained again,
        but it is still a validation-selected model. The patience counter is
        only restored when it was saved together with the loaded states.
        """
        best_path = os.path.join(self.states_dir, self.BEST_STATES_FILE)
        if not os.path.exists(best_path):
            return
        best = torch.load(best_path, map_location="cpu", mmap=True)
        self.best_score, self.best_epoch = best["val_score"], best["epoch"]
        del best

        path = os.path.join(self.states_dir, self.EARLY_STOPPING_FILE)
        state = torch.load(path) if os.path.exists(path) else None
        if state is not None and state["stopped"]:
            # Training finished before; only the final test is left.
            self.stopped = True
        elif (
            state is not None
            and state["epoch"] == self.epoch
            and state["best_epoch"] == self.best_epoch
        ):
            self.num_bad_validations = state["num_bad_validations"]
        self.logger.log_info(
            f"loaded early stopping state: {self._early_stopping_state()}"
        )

    def _test_best(self):
        path = os.path.join(self.states_dir, self.BEST_STATES_FILE)
        if not os.path.exists(path):
            raise RuntimeError(f"no best states found at {path}")
        states = torch.load(path, map_location=f"cuda:{torch.cuda.current_device()}")
        for net_name, net in self.networks.items():
            net.load_state_dict(states["networks"][net_name])
        best_epoch, best_step = states["epoch"], states["global_step"]
        self.logger.log_info(
            f"testing the best states from epoch {best_epoch} "
            f'({states["val_metric"]}={states["val_score"]})'
        )
        del states

        self.task_module.eval()
        for eval_name, eval_dataprocessor in self.eval_dataprocessors.items():
            self.logger.log_info(
                f"evaluating {eval_dataprocessor.num_steps_of_epoch(0)} "
                f"batches from {eval_name} ..."
            )
            scores = self._evaluate(eval_dataprocessor)
            self.logger.log_numbers(
                scores, global_step=best_step, epoch=best_epoch, tag=f"test.{eval_name}"
            )
        barrier()
