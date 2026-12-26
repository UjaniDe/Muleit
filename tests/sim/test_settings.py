from pathlib import Path

import pytest

from muleit.sim import settings


def test_every_number_has_a_source_or_is_marked_as_a_guess() -> None:
    for name, source in settings.sources().items():
        assert source.startswith("ASSUMPTION") or "http" in source, name


def test_a_number_without_a_source_is_refused(tmp_path: Path) -> None:
    text = settings.FILE.read_text().replace('source = "ASSUMPTION', 'why = "ASSUMPTION', 1)
    (tmp_path / "settings.toml").write_text(text)
    with pytest.raises(ValueError, match="source"):
        settings.load(tmp_path / "settings.toml")


def test_a_misspelled_or_missing_number_is_refused(tmp_path: Path) -> None:
    text = settings.FILE.read_text().replace("[accounts]", "[acounts]")
    (tmp_path / "settings.toml").write_text(text)
    with pytest.raises(ValueError, match="acounts"):
        settings.load(tmp_path / "settings.toml")
