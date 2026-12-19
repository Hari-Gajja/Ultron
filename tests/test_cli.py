from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from benchmarks.models import model_from_checkpoint
from training import TrainingConfig, WarmupCosineScheduler, build_optimizer, save_checkpoint
from ultron import ULTRONCDFN, UltronConfig
from ultron.tokenizer import CharTokenizer

import main as main_cli
import run_all
import setup_project


def test_all_cli_subcommands_registered():
    parser = main_cli.build_parser()
    for cmd in (
        "download", "prepare", "setup", "validate", "train", "eval", "generate",
        "compare", "matrix", "ablate", "efficiency", "analyze", "visualize", "report", "all",
    ):
        # Parsing --help per subcommand exits cleanly with status 0.
        with pytest.raises(SystemExit) as exc:
            parser.parse_args([cmd, "--help"])
        assert exc.value.code == 0


def test_top_level_help_runs_as_subprocess():
    import subprocess
    import sys

    root = Path(__file__).resolve().parent.parent
    for script, expected in (
        ("main.py", "ULTRON-CDFN"),
        ("run_all.py", "profile"),
        ("setup_project.py", "setup"),
    ):
        proc = subprocess.run(
            [sys.executable, script, "--help"], cwd=str(root), capture_output=True, text=True, timeout=60
        )
        assert proc.returncode == 0, (script, proc.stderr)
        assert expected.lower() in (proc.stdout + proc.stderr).lower(), script
    # run_all stages list exposes every stage in its parser.
    text = run_all.build_parser().format_help()
    for stage in ("matrix", "research", "ablations", "efficiency", "stats", "charts", "report"):
        assert stage in text


def _tiny_checkpoint(tmp_path: Path) -> tuple[Path, CharTokenizer, ULTRONCDFN]:
    tok = CharTokenizer(list("abcdefghij"))
    torch.manual_seed(0)
    cfg = UltronConfig(
        vocab_size=tok.vocab_size,
        context_length=16,
        embedding_dimension=8,
        attention_heads=2,
        head_dimension=4,
        primary_ffn_hidden=12,
        secondary_ffn_hidden=8,
        refinement_hidden=6,
        correction_hidden=4,
        target_parameters=1000,
        parameter_tolerance=0.5,
    )
    model = ULTRONCDFN(cfg)
    opt = build_optimizer(model, lr=1e-3)
    sched = WarmupCosineScheduler(1e-3, 1e-4, 1, 2)
    tcfg = TrainingConfig(run_id="unit_cli", dataset="unit", model_name="ultron", context_length=16)
    path = tmp_path / "unit_cli_best.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=opt,
        scheduler=sched,
        step=4,
        model_name="ultron",
        model_config=cfg,
        training_config=tcfg,
        tokenizer_dict=tok.to_dict(),
        rng=None,
        best_val_loss=2.0,
        extra={"run_id": "unit_cli", "dataset": "unit", "seed": 1},
    )
    return path, tok, model


def test_generate_cli_prints_text_and_json(tmp_path, capsys):
    ckpt, tok, model = _tiny_checkpoint(tmp_path)
    rc = main_cli.main(
        ["generate", "--checkpoint", str(ckpt), "--prompt", "ab", "--max-new-tokens", "4", "--greedy", "--device", "cpu"]
    )
    assert rc == 0
    text = capsys.readouterr().out.strip()
    assert text.startswith("ab")

    rc = main_cli.main(
        ["generate", "--checkpoint", str(ckpt), "--prompt", "ab", "--max-new-tokens", "4", "--greedy", "--device", "cpu", "--json"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["model_name"] == "ultron"
    assert payload["prompt"] == "ab"
    assert payload["checkpoint_step"] == 4
    assert payload["trainable_parameters"] == model.num_trainable_parameters()
    assert len(payload["generated_ids"]) <= 4
    restored, _, _ = model_from_checkpoint(str(ckpt))
    assert restored.num_trainable_parameters() == model.num_trainable_parameters()


def test_setup_project_verification_reports_default_parameter_count():
    out = setup_project.verify_project()
    assert out["default_ultron_trainable_parameters"] == 10015
    assert out["parameter_target_ok"] is True
    assert out["required_paths"]["configs/ultron_10k.yaml"] is True
    assert out["required_paths"]["external/nanoGPT/model.py"] is True
    assert out["required_paths"]["external/nanoGPT/LICENSE"] is True


def test_run_all_pipeline_plan_rejects_unknown_stage():
    out = run_all._profile_plan("quick", None)
    assert out == {"profile": "quick", "run_profile": "quick", "research_base": "quick"}
    out2 = run_all._profile_plan("research", None)
    assert out2 == {"profile": "research", "run_profile": "quick", "research_base": "quick"}
    out3 = run_all._profile_plan("research", "standard")
    assert out3["run_profile"] == "standard" and out3["research_base"] == "standard"
    with pytest.raises(SystemExit):
        run_all.run_pipeline(profile="quick", stages=["not_a_stage"], skip_setup=True, verbose=False)


def test_validate_cli_passes_on_prepared_data(capsys):
    rc = main_cli.main(["validate"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["all_ok"] is True
    assert len(payload["datasets"]) == 7
    assert all(d["ok"] for d in payload["datasets"])
