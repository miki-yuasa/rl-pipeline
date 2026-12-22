from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest import mock

from absl.testing import absltest, parameterized
from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

from rl_pipeline.gymnasium import WrapperConfig
from rl_pipeline.sb3 import (
    SB3OptunaConfig,
    SB3OptunaParamConfig,
    SB3Pipeline,
    SB3PipelineConfig,
)
from rl_pipeline.sb3 import loader as sb3_loader
from rl_pipeline.sb3 import pipeline as sb3_pipeline


class _CustomEnvLoader(sb3_loader.SB3EnvLoader):
    """A custom environment loader subclass for Optuna preservation checks."""


def _call_base_vec_env(
    loader: sb3_loader.SB3EnvLoader,
    monitor_dir: Any = sb3_loader._DEFAULT_MONITOR_DIR,
) -> VecEnv:
    return sb3_loader.SB3EnvLoader.vec_env(loader, monitor_dir=monitor_dir)


class SB3PipelineTest(parameterized.TestCase):
    def setUp(self) -> None:
        super().setUp()
        self.temp_dir = Path(self.create_tempdir().full_path)
        self.config: SB3PipelineConfig = SB3PipelineConfig.from_yaml(
            "tests/sb3/assets/configs/cartpole_pipeline_config.yaml"
        )
        self.config.save_config.models_dir = str(self.temp_dir / "models")
        self.config.save_config.model_save_path = str(
            self.temp_dir / "models" / "final.zip"
        )
        self.config.save_config.best_model_save_path = str(
            self.temp_dir / "models" / "best.zip"
        )
        self.config.save_config.eval_save_dir = str(self.temp_dir / "eval")
        self.config.save_config.animation_save_path = str(
            self.temp_dir / "anim.gif"
        )
        self.config.experiment_manager_config = None

    def test_pipeline_train_orchestrates_lifecycle(self) -> None:
        pipeline = SB3Pipeline(config=self.config, verbose=False)

        mock_env = mock.create_autospec(VecEnv, instance=True, spec_set=True)
        mock_model = mock.create_autospec(
            BaseAlgorithm, instance=True, spec_set=True
        )

        self.enter_context(
            mock.patch.object(
                pipeline.env_loader,
                "vec_env",
                return_value=mock_env,
                autospec=True,
                spec_set=True,
            )
        )
        self.enter_context(
            mock.patch.object(
                pipeline.model_loader,
                "model",
                return_value=mock_model,
                autospec=True,
                spec_set=True,
            )
        )

        trained_model = pipeline.train()

        self.assertIs(trained_model, mock_model)
        mock_model.learn.assert_called_once()
        mock_env.close.assert_called_once()

    @parameterized.parameters((None,), (999,))
    def test_init_callback_passes_eval_seed(
        self, eval_seed: int | None
    ) -> None:
        if self.config.vec_config is None:
            raise ValueError("vec_config must be present.")
        self.config.vec_config.seed = 42
        self.config.vec_config.eval_seed = eval_seed
        pipeline = SB3Pipeline(config=self.config, verbose=False)
        mock_env = mock.create_autospec(VecEnv, instance=True, spec_set=True)
        mock_eval_vec_env = self.enter_context(
            mock.patch.object(
                pipeline.env_loader,
                "eval_vec_env",
                return_value=mock_env,
                autospec=True,
                spec_set=True,
            )
        )
        self.enter_context(
            mock.patch.object(
                sb3_pipeline,
                "init_callback",
                return_value=[],
                autospec=True,
                spec_set=True,
            )
        )

        pipeline._init_callback()

        self.assertEqual(mock_eval_vec_env.call_args.kwargs["seed"], eval_seed)

    def test_evaluate_vec_env_uses_eval_seed_override(self) -> None:
        if self.config.vec_config is None:
            raise ValueError("vec_config must be present.")
        self.config.vec_config.seed = 42
        self.config.vec_config.eval_seed = None
        pipeline = SB3Pipeline(config=self.config, verbose=False)
        mock_env = mock.create_autospec(VecEnv, instance=True, spec_set=True)
        mock_model = mock.create_autospec(
            BaseAlgorithm, instance=True, spec_set=True
        )
        mock_eval_vec_env = self.enter_context(
            mock.patch.object(
                pipeline.env_loader,
                "eval_vec_env",
                return_value=mock_env,
                autospec=True,
                spec_set=True,
            )
        )
        self.enter_context(
            mock.patch.object(
                sb3_pipeline,
                "evaluate_policy",
                return_value=([1.0], [10]),
                autospec=True,
                spec_set=True,
            )
        )

        pipeline.evaluate(
            n_eval_episodes=1,
            save_to_file=False,
            checkpoint=mock_model,
            env="vec",
        )

        mock_eval_vec_env.assert_called_once_with(monitor_dir=None, seed=None)

    def test_env_loader_eval_vec_env_isolates_train_seed(self) -> None:
        if self.config.vec_config is None:
            raise ValueError("vec_config must be present.")
        self.config.vec_config.seed = 42
        pipeline = SB3Pipeline(config=self.config, verbose=False)
        mock_env = mock.create_autospec(VecEnv, instance=True, spec_set=True)
        mock_make = self.enter_context(
            mock.patch.object(
                sb3_loader,
                "make_vec_env",
                return_value=mock_env,
                autospec=True,
                spec_set=True,
            )
        )

        pipeline.env_loader.vec_env()
        pipeline.env_loader.eval_vec_env(seed=None)
        pipeline.env_loader.eval_vec_env(seed=123)

        seeds = [call.kwargs["seed"] for call in mock_make.call_args_list]
        self.assertEqual(seeds, [42, None, 123])
        self.assertEqual(pipeline.env_loader.vec_config.seed, 42)

    def test_optimize_preserves_custom_env_loader_for_wrapper_tuning(
        self,
    ) -> None:
        if self.config.vec_config is None or self.config.algo_config is None:
            raise ValueError("vec_config and algo_config must be present.")
        self.config.device = "cpu"
        self.config.vec_config.n_envs = 1
        self.config.vec_config.vec_env_cls = DummyVecEnv
        self.config.vec_config.vec_env_kwargs = {}
        self.config.algo_config.algo_kwargs.update(
            n_steps=2, batch_size=2, n_epochs=1
        )
        self.config.wrapper_config = WrapperConfig(
            wrapper_class=TimeLimit,
            wrapper_kwargs={"max_episode_steps": 10},
        )
        pipeline = SB3Pipeline(config=self.config, verbose=False)
        pipeline.env_loader = _CustomEnvLoader(
            pipeline.env_loader.env_config,
            self.config.wrapper_config,
            self.config.vec_config,
        )
        mock_vec_env = self.enter_context(
            mock.patch.object(
                _CustomEnvLoader,
                "vec_env",
                autospec=True,
                spec_set=True,
                side_effect=_call_base_vec_env,
            )
        )
        optuna_config = SB3OptunaConfig(
            study_name="custom_loader_test",
            storage_url=f"sqlite:///{self.temp_dir / 'study.db'}",
            n_trials=1,
            n_startup_trials=1,
            n_evaluations=1,
            n_eval_episodes=1,
            total_timesteps=2,
            tune_params=[
                SB3OptunaParamConfig(
                    name="max_episode_steps",
                    target="wrapper_kwargs.max_episode_steps",
                    suggest_type="categorical",
                    choices=[17],
                )
            ],
        )

        pipeline.optimize(optuna_config=optuna_config)

        trial_loader = mock_vec_env.call_args.args[0]
        self.assertIsInstance(trial_loader, _CustomEnvLoader)
        self.assertEqual(
            trial_loader.wrapper_config.wrapper_kwargs["max_episode_steps"],
            17,
        )

    @parameterized.named_parameters(
        ("defaults_to_false", None, None, False),
        ("inherits_callback_true", True, None, True),
        ("optuna_override_false", True, False, False),
    )
    def test_resolve_eval_deterministic(
        self,
        callback_det: bool | None,
        optuna_det: bool | None,
        expected: bool,
    ) -> None:
        if callback_det is None:
            self.config.callback_config = None
        elif self.config.callback_config is not None:
            self.config.callback_config.eval_callback_config.deterministic = (
                callback_det
            )
        tune_cfg = SB3OptunaConfig(deterministic_eval=optuna_det)
        self.assertEqual(
            sb3_pipeline._resolve_eval_deterministic(self.config, tune_cfg),
            expected,
        )


if __name__ == "__main__":
    absltest.main()
