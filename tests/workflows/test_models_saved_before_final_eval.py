"""Both trained models are on disk before the final evaluation starts (#1745).

After training, run_train evaluates the stage-one and the stage-two model on
every train, valid and test set and plots them. On a large training set that
takes hours, and it used to run between the two saves: the stage-one model was
written, then evaluated, and only then was the stage-two model written. A job
killed during that evaluation lost the stage-two model, which is usually the
one the run was for.

The evaluation is made to fail here instead of waiting for a scheduler to kill
it: whatever the evaluation does, both models must already be written.
"""

import ase.io
import pytest

import mace.cli.run_train as run_train_module
from mace.tools import build_default_arg_parser
from tests.helpers import base_mace_params, make_fitting_configs


class EvaluationKilled(RuntimeError):
    pass


def parse(params: dict):
    argv = []
    for k, v in params.items():
        argv.append(f"--{k}" if v is None else f"--{k}={v}")
    return build_default_arg_parser().parse_args(argv)


@pytest.mark.timeout(600)
def test_both_models_are_written_before_the_final_evaluation(tmp_path, monkeypatch):
    ase.io.write(tmp_path / "fit.xyz", make_fitting_configs())
    params = base_mace_params()
    params.update(
        {
            "name": "early",
            "hidden_irreps": "16x0e",
            "train_file": str(tmp_path / "fit.xyz"),
            "checkpoints_dir": str(tmp_path / "checkpoints"),
            "model_dir": str(tmp_path),
            "results_dir": str(tmp_path / "results"),
            "log_dir": str(tmp_path / "logs"),
            "max_num_epochs": 4,
            "start_swa": 2,
            "plot": False,
        }
    )

    evaluated = []

    def killed_evaluation(*args, **kwargs):
        evaluated.append(kwargs.get("all_data_loaders"))
        raise EvaluationKilled("evaluation did not finish")

    monkeypatch.setattr(run_train_module, "create_error_table", killed_evaluation)

    with pytest.raises(EvaluationKilled):
        run_train_module.run(parse(params))

    assert len(evaluated) == 1, "the evaluation should have been reached once"
    assert (tmp_path / "early.model").is_file()
    assert (tmp_path / "early_stagetwo.model").is_file(), (
        "the stage-two model was not written before the stage-one evaluation"
    )
