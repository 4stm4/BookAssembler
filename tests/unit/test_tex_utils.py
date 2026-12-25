from subprocess import CalledProcessError, CompletedProcess

from src.analyzers.printed import _font_file as printed_font
from src.assembler.latex_builder import _font_file as assembly_font
from src.tex_utils import font_file


def test_font_lookup_shares_cached_successes_and_misses(monkeypatch):
    calls = []

    def kpsewhich(argv, *, capture_output, text, timeout, check):
        assert argv[0] == "kpsewhich" and capture_output and text and check and timeout == 10
        calls.append(argv[-1])
        if argv[-1] == "fixture-unavailable.otf":
            raise CalledProcessError(1, argv, output="unusable output")
        return CompletedProcess(argv, 0, stdout="/fixture/font.otf\n")

    font_file.cache_clear()
    monkeypatch.setattr("src.tex_utils.subprocess.run", kpsewhich)
    try:
        assert printed_font("fixture-available.otf") == assembly_font("fixture-available.otf") == "/fixture/font.otf"
        assert printed_font("fixture-unavailable.otf") is assembly_font("fixture-unavailable.otf") is None
        assert calls == ["fixture-available.otf", "fixture-unavailable.otf"]
    finally:
        font_file.cache_clear()
