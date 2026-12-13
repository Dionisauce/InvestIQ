import json

from investiq.cloud import handlers
from investiq.experiments.templates import TEMPLATES


def test_health_reports_versions_and_templates_without_config(monkeypatch):
    for name in ("INVESTIQ_BUCKET", "INVESTIQ_STATE_MACHINE_ARN", "INVESTIQ_WEB_EVENTS_URL"):
        monkeypatch.delenv(name, raising=False)
    out = handlers.health({}, None)
    assert out["templates"] == sorted(TEMPLATES) and len(out["templates"]) == 3
    for key in ("engine_version", "python", "torch", "sklearn", "pandas"):
        assert isinstance(out[key], str) and out[key]
    json.dumps(out)  # a Lambda reply must be JSON-serializable
