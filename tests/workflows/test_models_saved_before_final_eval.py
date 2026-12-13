"""Both trained models are saved before the final evaluation, which can outlast the job (#1745)."""

import ase.io
import pytest

from mace.cli import run_train as run_train_module
from mace.tools import build_default_arg_parser
from tests.helpers import base_mace_params, make_fitting_configs


@pytest.mark.timeout(600)
def test_both_models_are_written_before_the_final_evaluation(tmp_path, monkeypatch):
    """A job killed while evaluating the stage-one model has already written the stage-two model."""
    ase.io.write(tmp_path / "fit.xyz", make_fitting_configs())
    params = {
        **base_mace_params(),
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

    def evaluation_killed(**_):
        raise RuntimeError("evaluation killed")

    monkeypatch.setattr(run_train_module, "create_error_table", evaluation_killed)
    argv = [f"--{key}" if value is None else f"--{key}={value}" for key, value in params.items()]
    with pytest.raises(RuntimeError, match="evaluation killed"):
        run_train_module.run(build_default_arg_parser().parse_args(argv))
    assert (tmp_path / "early.model").is_file()
    assert (tmp_path / "early_stagetwo.model").is_file()
