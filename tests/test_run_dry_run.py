"""Tests for the request-count-only `openbench run --dry-run` mode."""

from __future__ import annotations

from pathlib import Path

from openbench.cli import main

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "datasets" / "reasoning" / "sample.jsonl"


def test_dry_run_prints_request_count_without_provider_or_writes(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    def unexpected_provider_setup(**_kwargs):
        raise AssertionError("a dry run must not instantiate the provider")

    monkeypatch.setattr("openbench.cli._instantiate_provider_from_args_or_profile", unexpected_provider_setup)
    cache_dir = tmp_path / "cache"
    experiments_dir = tmp_path / "experiments"
    output_dir = tmp_path / "output"

    result = main(
        [
            "run",
            "--dataset", str(SAMPLE),
            "--provider", "mock",
            "--model", "mock-model",
            "--repetitions", "3",
            "--dry-run",
            "--cache-dir", str(cache_dir),
            "--experiments-dir", str(experiments_dir),
            "--output", str(output_dir),
        ]
    )

    assert result == 0
    item_count = sum(1 for line in SAMPLE.read_text(encoding="utf-8").splitlines() if line.strip())
    out = capsys.readouterr().out
    assert "Provider: mock" in out
    assert "Model: mock-model" in out
    assert f"Dataset: {SAMPLE}" in out
    assert f"Items: {item_count}" in out
    assert "Repetitions: 3" in out
    assert f"Total requests: {item_count * 3}" in out
    assert "Cached answers are not looked up" in out
    assert not cache_dir.exists()
    assert not experiments_dir.exists()
    assert not output_dir.exists()


def test_normal_run_still_writes_an_experiment(tmp_path: Path) -> None:
    experiments_dir = tmp_path / "experiments"

    result = main(
        [
            "run",
            "--dataset", str(SAMPLE),
            "--provider", "mock",
            "--model", "mock-model",
            "--repetitions", "1",
            "--no-cache",
            "--experiments-dir", str(experiments_dir),
        ]
    )

    assert result == 0
    assert experiments_dir.is_dir()
