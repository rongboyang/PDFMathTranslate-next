from __future__ import annotations

from pathlib import Path

import pytest
from pdf2zh_next import high_level
from pdf2zh_next.config.model import PDFSettings
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.model import TranslationSettings
from pdf2zh_next.config.translate_engine_model import OpenAICompatibleSettings


class FakeBabelDOCConfig:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.__dict__.update(kwargs)

    @staticmethod
    def create_max_pages_per_part_split_strategy(max_pages_per_part: int):
        return ("split", max_pages_per_part)


class FakeBabelDOCConfigWithoutBatch:
    def __init__(self, **kwargs) -> None:
        unexpected = {
            "llm_batch_max_source_tokens",
            "llm_batch_max_paragraphs",
            "llm_max_concurrent_requests",
            "llm_batch_scope",
            "llm_fallback_mode",
            "llm_short_text_fallback_max_input_tokens",
            "llm_skip_table_like_fallback_lines",
            "llm_accept_unchanged_finance_fragments",
            "llm_checkpoint_resume_enabled",
            "llm_checkpoint_dir",
            "llm_dense_report_batch_max_paragraphs",
            "llm_dense_report_min_table_like_fallback_lines",
            "llm_dense_report_min_table_like_ratio",
        } & set(kwargs)
        if unexpected:
            raise AssertionError(f"unexpected LLM kwargs: {unexpected}")
        self.kwargs = kwargs
        self.__dict__.update(kwargs)

    @staticmethod
    def create_max_pages_per_part_split_strategy(max_pages_per_part: int):
        return ("split", max_pages_per_part)


class FakeBabelDOCConfigWithoutDense:
    def __init__(self, **kwargs) -> None:
        unexpected = {
            "llm_dense_report_batch_max_paragraphs",
            "llm_dense_report_min_table_like_fallback_lines",
            "llm_dense_report_min_table_like_ratio",
        } & set(kwargs)
        if unexpected:
            raise AssertionError(f"unexpected dense LLM kwargs: {unexpected}")
        self.kwargs = kwargs
        self.__dict__.update(kwargs)

    @staticmethod
    def create_max_pages_per_part_split_strategy(max_pages_per_part: int):
        return ("split", max_pages_per_part)


def _settings(
    tmp_path: Path,
    *,
    llm_batch_max_source_tokens: int = 200,
    llm_batch_max_paragraphs: int = 5,
    llm_max_concurrent_requests: int | None = None,
    llm_batch_scope: str = "page",
    llm_fallback_mode: str = "single",
    llm_short_text_fallback_max_input_tokens: int = 0,
    llm_skip_table_like_fallback_lines: bool = True,
    llm_accept_unchanged_finance_fragments: bool = True,
    llm_checkpoint_resume_enabled: bool = True,
    llm_checkpoint_dir: str | None = None,
    llm_dense_report_batch_max_paragraphs: int | None = None,
    llm_dense_report_min_table_like_fallback_lines: int = 50,
    llm_dense_report_min_table_like_ratio: float = 0.25,
) -> SettingsModel:
    engine_settings = OpenAICompatibleSettings(
        openai_compatible_model="local-codex-multimodal",
        openai_compatible_base_url="http://127.0.0.1:43110/v1",
        openai_compatible_api_key="not-needed",
    )
    return SettingsModel(
        translation=TranslationSettings(
            output=str(tmp_path),
            qps=1,
            pool_max_workers=1,
            term_qps=1,
            term_pool_max_workers=1,
            no_auto_extract_glossary=True,
            llm_batch_max_source_tokens=llm_batch_max_source_tokens,
            llm_batch_max_paragraphs=llm_batch_max_paragraphs,
            llm_max_concurrent_requests=llm_max_concurrent_requests,
            llm_batch_scope=llm_batch_scope,
            llm_fallback_mode=llm_fallback_mode,
            llm_short_text_fallback_max_input_tokens=(
                llm_short_text_fallback_max_input_tokens
            ),
            llm_skip_table_like_fallback_lines=llm_skip_table_like_fallback_lines,
            llm_accept_unchanged_finance_fragments=(
                llm_accept_unchanged_finance_fragments
            ),
            llm_checkpoint_resume_enabled=llm_checkpoint_resume_enabled,
            llm_checkpoint_dir=llm_checkpoint_dir,
            llm_dense_report_batch_max_paragraphs=(
                llm_dense_report_batch_max_paragraphs
            ),
            llm_dense_report_min_table_like_fallback_lines=(
                llm_dense_report_min_table_like_fallback_lines
            ),
            llm_dense_report_min_table_like_ratio=(
                llm_dense_report_min_table_like_ratio
            ),
        ),
        pdf=PDFSettings(translate_table_text=False),
        translate_engine_settings=engine_settings,
        term_extraction_engine_settings=engine_settings,
    )


def _install_fake_translators(monkeypatch) -> None:
    translator = object()
    monkeypatch.setattr(high_level, "get_translator", lambda _settings: translator)
    monkeypatch.setattr(
        high_level, "get_term_translator", lambda _settings: translator
    )


def test_create_babeldoc_config_forwards_llm_batch_limits(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _settings(
        tmp_path,
        llm_batch_max_source_tokens=4000,
        llm_batch_max_paragraphs=20,
    )
    _install_fake_translators(monkeypatch)
    monkeypatch.setattr(high_level, "BabelDOCConfig", FakeBabelDOCConfig)

    config = high_level.create_babeldoc_config(settings, tmp_path / "source.pdf")

    assert config.llm_batch_max_source_tokens == 4000
    assert config.llm_batch_max_paragraphs == 20


def test_create_babeldoc_config_forwards_llm_concurrency_limit(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _settings(tmp_path, llm_max_concurrent_requests=1)
    _install_fake_translators(monkeypatch)
    monkeypatch.setattr(high_level, "BabelDOCConfig", FakeBabelDOCConfig)

    config = high_level.create_babeldoc_config(settings, tmp_path / "source.pdf")

    assert config.llm_max_concurrent_requests == 1


def test_create_babeldoc_config_uses_configured_rpc_doclayout(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _settings(tmp_path)
    settings.translation.rpc_doclayout = "http://127.0.0.1:8797"
    rpc_model = object()
    _install_fake_translators(monkeypatch)
    monkeypatch.setattr(high_level, "BabelDOCConfig", FakeBabelDOCConfig)
    monkeypatch.setattr(
        high_level,
        "_create_rpc_doc_layout_model",
        lambda host: rpc_model if host == "http://127.0.0.1:8797" else None,
    )

    config = high_level.create_babeldoc_config(settings, tmp_path / "source.pdf")

    assert config.doc_layout_model is rpc_model


def test_create_babeldoc_config_forwards_llm_batch_options(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _settings(
        tmp_path,
        llm_batch_scope="document",
        llm_fallback_mode="batch_retry",
        llm_short_text_fallback_max_input_tokens=2,
    )
    _install_fake_translators(monkeypatch)
    monkeypatch.setattr(high_level, "BabelDOCConfig", FakeBabelDOCConfig)

    config = high_level.create_babeldoc_config(settings, tmp_path / "source.pdf")

    assert config.llm_batch_scope == "document"
    assert config.llm_fallback_mode == "batch_retry"
    assert config.llm_short_text_fallback_max_input_tokens == 2


def test_create_babeldoc_config_forwards_table_skip_and_checkpoint_options(
    tmp_path: Path, monkeypatch
) -> None:
    checkpoint_dir = tmp_path / "checkpoints"
    settings = _settings(
        tmp_path,
        llm_skip_table_like_fallback_lines=False,
        llm_accept_unchanged_finance_fragments=False,
        llm_checkpoint_resume_enabled=False,
        llm_checkpoint_dir=str(checkpoint_dir),
        llm_dense_report_batch_max_paragraphs=12,
        llm_dense_report_min_table_like_fallback_lines=10,
        llm_dense_report_min_table_like_ratio=0.5,
    )
    _install_fake_translators(monkeypatch)
    monkeypatch.setattr(high_level, "BabelDOCConfig", FakeBabelDOCConfig)

    config = high_level.create_babeldoc_config(settings, tmp_path / "source.pdf")

    assert config.llm_skip_table_like_fallback_lines is False
    assert config.llm_accept_unchanged_finance_fragments is False
    assert config.llm_checkpoint_resume_enabled is False
    assert config.llm_checkpoint_dir == str(checkpoint_dir)
    assert config.llm_dense_report_batch_max_paragraphs == 12
    assert config.llm_dense_report_min_table_like_fallback_lines == 10
    assert config.llm_dense_report_min_table_like_ratio == 0.5


def test_create_babeldoc_config_forwards_table_resume_when_dense_unsupported_at_defaults(
    tmp_path: Path, monkeypatch
) -> None:
    checkpoint_dir = tmp_path / "checkpoints"
    settings = _settings(
        tmp_path,
        llm_checkpoint_dir=str(checkpoint_dir),
    )
    _install_fake_translators(monkeypatch)
    monkeypatch.setattr(high_level, "BabelDOCConfig", FakeBabelDOCConfigWithoutDense)
    monkeypatch.setattr(
        high_level, "_babeldoc_config_supports_dense_report_options", lambda: False
    )

    config = high_level.create_babeldoc_config(settings, tmp_path / "source.pdf")

    assert config.llm_checkpoint_dir == str(checkpoint_dir)
    assert "llm_dense_report_batch_max_paragraphs" not in config.kwargs
    assert "llm_dense_report_min_table_like_fallback_lines" not in config.kwargs
    assert "llm_dense_report_min_table_like_ratio" not in config.kwargs


def test_create_babeldoc_config_omits_default_batch_limits_when_babeldoc_lacks_support(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _settings(tmp_path)
    _install_fake_translators(monkeypatch)
    monkeypatch.setattr(high_level, "BabelDOCConfig", FakeBabelDOCConfigWithoutBatch)
    monkeypatch.setattr(
        high_level, "_babeldoc_config_supports_llm_batch_limits", lambda: False
    )
    monkeypatch.setattr(
        high_level, "_babeldoc_config_supports_llm_batch_options", lambda: False
    )
    monkeypatch.setattr(
        high_level, "_babeldoc_config_supports_llm_concurrency_limit", lambda: False
    )
    monkeypatch.setattr(
        high_level, "_babeldoc_config_supports_table_resume_options", lambda: False
    )
    monkeypatch.setattr(
        high_level, "_babeldoc_config_supports_dense_report_options", lambda: False
    )

    config = high_level.create_babeldoc_config(settings, tmp_path / "source.pdf")

    assert "llm_batch_max_source_tokens" not in config.kwargs
    assert "llm_batch_max_paragraphs" not in config.kwargs
    assert "llm_max_concurrent_requests" not in config.kwargs
    assert "llm_batch_scope" not in config.kwargs
    assert "llm_fallback_mode" not in config.kwargs
    assert "llm_short_text_fallback_max_input_tokens" not in config.kwargs
    assert "llm_skip_table_like_fallback_lines" not in config.kwargs
    assert "llm_accept_unchanged_finance_fragments" not in config.kwargs
    assert "llm_checkpoint_resume_enabled" not in config.kwargs
    assert "llm_checkpoint_dir" not in config.kwargs
    assert "llm_dense_report_batch_max_paragraphs" not in config.kwargs
    assert "llm_dense_report_min_table_like_fallback_lines" not in config.kwargs
    assert "llm_dense_report_min_table_like_ratio" not in config.kwargs


def test_create_babeldoc_config_rejects_custom_batch_limits_without_babeldoc_support(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _settings(
        tmp_path,
        llm_batch_max_source_tokens=4000,
        llm_batch_max_paragraphs=20,
    )
    _install_fake_translators(monkeypatch)
    monkeypatch.setattr(high_level, "BabelDOCConfig", FakeBabelDOCConfigWithoutBatch)
    monkeypatch.setattr(
        high_level, "_babeldoc_config_supports_llm_batch_limits", lambda: False
    )

    with pytest.raises(ValueError, match="does not support LLM batch sizing"):
        high_level.create_babeldoc_config(settings, tmp_path / "source.pdf")


def test_create_babeldoc_config_rejects_custom_batch_options_without_babeldoc_support(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _settings(
        tmp_path,
        llm_batch_scope="document",
        llm_fallback_mode="batch_retry",
        llm_short_text_fallback_max_input_tokens=2,
    )
    _install_fake_translators(monkeypatch)
    monkeypatch.setattr(high_level, "BabelDOCConfig", FakeBabelDOCConfigWithoutBatch)
    monkeypatch.setattr(
        high_level, "_babeldoc_config_supports_llm_batch_options", lambda: False
    )

    with pytest.raises(ValueError, match="does not support LLM batch scope/fallback"):
        high_level.create_babeldoc_config(settings, tmp_path / "source.pdf")


def test_create_babeldoc_config_rejects_concurrency_limit_without_babeldoc_support(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _settings(tmp_path, llm_max_concurrent_requests=1)
    _install_fake_translators(monkeypatch)
    monkeypatch.setattr(high_level, "BabelDOCConfig", FakeBabelDOCConfigWithoutBatch)
    monkeypatch.setattr(
        high_level, "_babeldoc_config_supports_llm_batch_limits", lambda: False
    )
    monkeypatch.setattr(
        high_level, "_babeldoc_config_supports_llm_batch_options", lambda: False
    )
    monkeypatch.setattr(
        high_level, "_babeldoc_config_supports_llm_concurrency_limit", lambda: False
    )

    with pytest.raises(ValueError, match="does not support LLM request concurrency"):
        high_level.create_babeldoc_config(settings, tmp_path / "source.pdf")


def test_create_babeldoc_config_rejects_custom_table_resume_without_babeldoc_support(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _settings(
        tmp_path,
        llm_skip_table_like_fallback_lines=False,
    )
    _install_fake_translators(monkeypatch)
    monkeypatch.setattr(high_level, "BabelDOCConfig", FakeBabelDOCConfigWithoutBatch)
    monkeypatch.setattr(
        high_level, "_babeldoc_config_supports_table_resume_options", lambda: False
    )

    with pytest.raises(ValueError, match="does not support LLM table-skip/checkpoint"):
        high_level.create_babeldoc_config(settings, tmp_path / "source.pdf")


def test_create_babeldoc_config_rejects_custom_dense_batch_without_babeldoc_support(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _settings(
        tmp_path,
        llm_dense_report_batch_max_paragraphs=12,
    )
    _install_fake_translators(monkeypatch)
    monkeypatch.setattr(high_level, "BabelDOCConfig", FakeBabelDOCConfigWithoutBatch)
    monkeypatch.setattr(
        high_level, "_babeldoc_config_supports_dense_report_options", lambda: False
    )

    with pytest.raises(ValueError, match="does not support LLM dense-report batch"):
        high_level.create_babeldoc_config(settings, tmp_path / "source.pdf")
