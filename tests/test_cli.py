"""CLI run, status, and tool listing stay offline."""

import json

from agentic_runtime.cli import main


def test_cli_lists_tools(tmp_path) -> None:
    code = main(["--database", str(tmp_path / "tools.db"), "tools"])
    assert code == 0


def test_cli_run_pauses_then_approve_finishes(tmp_path, capsys) -> None:
    database = str(tmp_path / "cli.db")
    paused = main(
        [
            "--database",
            database,
            "run",
            "--workflow",
            "research-and-draft",
            "--provider",
            "mock",
            "--json",
        ]
    )
    assert paused == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "waiting_approval"
    run_id = payload["run_id"]
    step_id = payload["pending_approvals"][0]["step_id"]

    finished = main(
        [
            "--database",
            database,
            "approve",
            run_id,
            "--step",
            step_id,
            "--comment",
            "looks good",
            "--json",
        ]
    )
    assert finished == 0
    done = json.loads(capsys.readouterr().out)
    assert done["status"] == "succeeded"
    assert done["run_id"] == run_id


def test_cli_auto_approve_incident(tmp_path, capsys) -> None:
    code = main(
        [
            "--database",
            str(tmp_path / "auto.db"),
            "run",
            "--goal",
            "Triage the checkout API incident",
            "--provider",
            "mock",
            "--auto-approve",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "succeeded"
    assert any(step["id"] == "draft_ticket" and step["status"] == "succeeded" for step in payload["steps"])
