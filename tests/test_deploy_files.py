"""Static checks on the deployment files. No Docker needed."""

import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _runtime_stage(dockerfile: str) -> str:
    stages = re.split(r"(?im)^FROM\s", dockerfile)
    return next(stage for stage in stages if stage.lower().startswith("python:3.12-slim as runtime"))


def _command(service: dict) -> list[str]:
    command = service["command"]
    return shlex.split(command) if isinstance(command, str) else list(command)


def test_compose_trader_service():
    yaml = pytest.importorskip("yaml")
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text())
    trader = compose["services"]["trader"]
    command = _command(trader)
    assert command[:3] == ["trade", "--strategy", "rebalance"]
    assert "--dry-run" in command
    assert "--i-understand-live" not in command
    assert trader["env_file"] in (".env", [".env"])
    assert trader["restart"] == "unless-stopped"
    assert "ports" not in trader
    assert trader["environment"]["INVESTIQ_DATA_DIR"] == "/app/data"
    assert "./models:/app/models:ro" in trader["volumes"]
    assert "./data:/app/data" in trader["volumes"]
    assert trader["logging"]["driver"] == "json-file"
    assert trader["logging"]["options"] == {"max-size": "10m", "max-file": "5"}


def test_compose_tools_profile_and_no_ports():
    yaml = pytest.importorskip("yaml")
    services = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]
    assert all("ports" not in service for service in services.values())
    tools = {name: s for name, s in services.items() if name != "trader"}
    assert {" ".join(_command(s)[:2]) for s in tools.values()} == {"data download", "features build"}
    assert all(s["profiles"] == ["tools"] for s in tools.values())


def test_dockerignore_excludes_secrets_and_data():
    lines = {line.strip() for line in (ROOT / ".dockerignore").read_text().splitlines()}
    assert {".env", "data", "models", ".kiro", ".git", ".venv"} <= lines


def test_dockerfile_runs_as_non_root_without_copying_the_context():
    dockerfile = (ROOT / "Dockerfile").read_text()
    runtime = _runtime_stage(dockerfile)
    user = re.findall(r"(?m)^USER\s+(\S+)", runtime)
    assert user and user[-1] not in ("root", "0")
    assert "--uid 10001" in runtime
    assert not re.search(r"(?m)^COPY\s+(--\S+\s+)*\.\s+\S+", runtime)
    assert not re.search(r"(?m)^COPY\s+(--\S+\s+)*\.\s+\.", dockerfile)
    assert 'ENTRYPOINT ["investiq"]' in runtime
    assert 'CMD ["live", "status"]' in runtime
    assert "check-heartbeat" in runtime and "HEALTHCHECK" in runtime
    assert "--no-dev" in dockerfile and "--frozen" in dockerfile
    assert "--extra" not in dockerfile and "research" not in dockerfile


def test_crontab_has_no_inline_comments_on_command_lines():
    for line in (ROOT / "deploy" / "crontab.example").read_text().splitlines():
        if line.strip() and not line.startswith(("#", "SHELL=", "PATH=", "INVESTIQ_DIR=")):
            assert " #" not in line, line
