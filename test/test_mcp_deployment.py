import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SIMPLEMCP_REVISION = "0901b907ffe0d3c130ead7819a64dba89879ca15"


def _prepare_sources_module():
    path = ROOT / "scripts/deploy/prepare_sources.py"
    spec = importlib.util.spec_from_file_location("prepare_sources", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_simplemcp_build_input_is_pinned_to_structured_web_revision():
    module = _prepare_sources_module()

    assert module.SOURCES["simplemcp"][1] == EXPECTED_SIMPLEMCP_REVISION


def test_mcp_image_runs_the_canonical_vendored_server():
    dockerfile = (ROOT / "deploy/mcp/Dockerfile").read_text()

    assert "COPY deploy/vendor/simplemcp /srv/mcp" in dockerfile
    assert "WORKDIR /srv/mcp" in dockerfile
    assert (
        'CMD ["python", "main.py", "--host", "0.0.0.0", "--port", "58000"]'
        in dockerfile
    )
    assert "deploy/mcp/fetch.py" not in dockerfile
    assert "deploy/mcp/server.py" not in dockerfile


def test_no_production_fetch_overlay_remains():
    assert not (ROOT / "deploy/mcp/fetch.py").exists()
    assert not (ROOT / "deploy/mcp/server.py").exists()


def test_mcp_requirements_drop_legacy_web_search_dependencies():
    req_in = (ROOT / "deploy/mcp/requirements.in").read_text()
    req_lock = (ROOT / "deploy/mcp/requirements.lock").read_text()

    assert "aiohttp==3.13.3" in req_in
    assert "mcp==1.27.0" in req_in
    for removed in ("ddgs", "beautifulsoup4", "requests"):
        assert removed not in req_in
        assert f"{removed}==" not in req_lock
