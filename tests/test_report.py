"""Contact-sheet opt-out and real PIL artifact generation tests."""

from __future__ import annotations

from PIL import Image

from erasus.core.types import EvalReport
from erasus.eval.resurrection import ResurrectionResult
from erasus.runner import _merge_resurrection


def _images() -> ResurrectionResult:
    before = [Image.new("RGB", (8, 8), "white")]
    after = [Image.new("RGB", (8, 8), "black")]
    return ResurrectionResult(images={"before": before, "after": after, "post_quant_int8": after})


def test_contact_sheet_config_is_honored(tmp_path) -> None:
    disabled_dir = tmp_path / "disabled"
    disabled_dir.mkdir()
    disabled_report = EvalReport()
    _merge_resurrection(disabled_report, _images(), disabled_dir, contact_sheets=False)
    assert list(disabled_dir.glob("*.png")) == []
    assert disabled_report.artifacts == {}

    enabled_dir = tmp_path / "enabled"
    enabled_dir.mkdir()
    enabled_report = EvalReport()
    _merge_resurrection(enabled_report, _images(), enabled_dir, contact_sheets=True)
    assert (enabled_dir / "contact_sheet_after.png").is_file()
    assert (enabled_dir / "contact_sheet_post_quant_int8.png").is_file()
    assert len(enabled_report.artifacts) == 2
