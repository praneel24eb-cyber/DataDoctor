from pathlib import Path

from benchmarks.runner.cache import resolve_embedding_cache_dir


def test_embedding_cache_resolution_environment_and_legacy_fallback(tmp_path: Path, monkeypatch):
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    legacy = output_dir / ".embedding_cache"
    legacy.mkdir()

    monkeypatch.delenv("DATADOCTOR_CACHE_DIR", raising=False)
    assert resolve_embedding_cache_dir(output_dir) == legacy.resolve()

    env_cache = tmp_path / "env_cache"
    monkeypatch.setenv("DATADOCTOR_CACHE_DIR", str(env_cache))
    assert resolve_embedding_cache_dir(output_dir) == env_cache.resolve()

    explicit = tmp_path / "explicit"
    assert resolve_embedding_cache_dir(output_dir, explicit) == explicit.resolve()

