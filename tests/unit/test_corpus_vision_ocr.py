import json

import numpy as np
import pytest

from src.corpus.vision_ocr import LocalVision, local_vision, reread_spread


def test_vision_endpoint_is_opt_in_and_local(monkeypatch):
    monkeypatch.delenv("KAE_CORPUS_VISION_URL", raising=False)
    monkeypatch.delenv("KAE_CORPUS_VISION_MODEL", raising=False)
    assert local_vision() is None
    monkeypatch.setenv("KAE_CORPUS_VISION_URL", "http://10.0.0.12:11434")
    monkeypatch.setenv("KAE_CORPUS_VISION_MODEL", "vision-test")
    assert local_vision() == LocalVision("http://10.0.0.12:11434", "vision-test")
    monkeypatch.setenv("KAE_CORPUS_VISION_URL", "https://8.8.8.8:11434")
    with pytest.raises(ValueError, match="CORPUS_VISION_REQUIRES_LOCAL_ENDPOINT"):
        local_vision()


def test_reread_checks_response_ids_and_keeps_the_choice_position(monkeypatch):
    from src.corpus import vision_ocr

    gray = np.full((1000, 1200), 255, np.uint8)
    candidate = {"text": "а) (x+1)=y?", "bbox": [100, 300, 500, 314], "source_words": [
        {"text": "а)", "bbox": [100, 300, 115, 312]},
        {"text": "(x+1)=y?", "bbox": [130, 300, 500, 314]},
    ]}
    lines = [candidate]
    provider = LocalVision("http://10.0.0.12:11434", "vision-test")

    def reply(host, task, png, prompt, **kwargs):
        assert host == provider.url and kwargs["model"] == provider.model
        assert task == "ocr" and png.startswith(b"\x89PNG")
        assert "(x+1)=y?" not in prompt
        return json.dumps({"1": "а) (x + 1) = y²"}, ensure_ascii=False)

    monkeypatch.setattr(vision_ocr, "call_infer", reply)
    evidence = reread_spread(gray, lines, provider)
    assert evidence["updated"] == 1 and evidence["attempts"][0]["status"] == "received"
    assert candidate["source_words"][0] == {"text": "а)", "bbox": [100, 300, 115, 312]}
    assert candidate["text"] == "а) (x + 1) = y²"

    monkeypatch.setattr(vision_ocr, "call_infer", lambda *args, **kwargs: '{"2":"unrelated"}')
    evidence = reread_spread(gray, lines, provider)
    assert not evidence["updated"] and evidence["attempts"][0]["status"] == "unavailable"
    assert candidate["text"] == "а) (x + 1) = y²"


def test_a_large_change_in_equation_requires_corroboration(monkeypatch):
    from src.corpus import vision_ocr

    gray = np.full((1000, 1200), 225, np.uint8)
    source = {"text": "в) @+x 'y;", "bbox": [100, 300, 500, 314], "source_words": [
        {"text": "в)", "bbox": [100, 300, 116, 312]},
        {"text": "@+x 'y;", "bbox": [132, 300, 500, 314]},
    ]}
    provider = LocalVision("http://10.0.0.12:11434", "vision-test")
    first = json.dumps({"1": "в) x² + ax² − y − ay;"}, ensure_ascii=False)
    second = json.dumps({"1": "в) x² − ax² + y − ay;"}, ensure_ascii=False)
    answers = iter([first, second, first, first])
    monkeypatch.setattr(vision_ocr, "call_infer", lambda *args, **kwargs: next(answers))
    disagree = reread_spread(gray, [source], provider)
    assert not disagree["updated"] and source["text"] == "в) @+x 'y;"
    agreed = reread_spread(gray, [source], provider)
    assert agreed["updated"] == 1 and source["text"] == "в) x² + ax² − y − ay;"
    assert [row["contrast"] for row in agreed["attempts"]] == [False, True]


def test_equation_copy_handles_math_markup_without_losing_the_printed_label():
    from src.corpus.vision_ocr import _accepted, _same_reading

    assert _accepted("б) x? + y = 4;", "$(x^{2} + y = 4);$") == "б) (x² + y = 4);"
    assert _same_reading("в) @x+z?", "в) x² + z − 4;", "B) $x^{2}+z−4;$")
    assert not _accepted("Цена одного метра 5 рублей.", "Цена одного метра $5.")
    assert _accepted("Расстояние около 40 км и 4 мм.", r"Расстояние около 40 км и $d\approx4$ мм.") == (
        "Расстояние около 40 км и d≈4 мм."
    )


def test_formula_operand_next_to_a_closing_parenthesis_is_not_a_choice():
    from src.corpus.vision_ocr import _positioned_reply

    words = [{"text": "б)", "bbox": [45, 250, 60, 268]},
             {"text": "(х—у)=и", "bbox": [80, 250, 211, 268]},
             {"text": "y)", "bbox": [220, 250, 244, 268]}]
    actual = _positioned_reply(words, "б) (x − y) = y³(x + y);")
    assert actual[0] == ("б)", [45, 250, 60, 268])
    assert " ".join(value for value, _ in actual) == "б) (x − y) = y³(x + y);"


def test_short_assignment_introductions_do_not_turn_an_equation_into_prose():
    from src.corpus.vision_ocr import _accepted

    before = "а) 0,0037 при y= —5; в) у²х’ при у=4, х=3;"
    after = "а) 0,003y⁷ при y = −5; в) y²x⁴ при y = 4, x = 3;"
    assert _accepted(before, after) == after


def test_math_agreement_uses_printed_minus_and_preserves_prose_following_a_display():
    from src.corpus.vision_ocr import _accepted, _same_reading

    assert _same_reading("в) x? + y = z", "в) x² + y - z", "B) x² + y − z")
    original = "=a (y- 1). Воспользуйтесь приведенной формулой."
    alternative = "= a(y + 1). Восполовайтесь приведенной формулой."
    assert _accepted(original, alternative) == "= a(y + 1). Воспользуйтесь приведенной формулой."
