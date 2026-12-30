import numpy as np

from src.corpus import numeric_vision
from src.corpus.vision_ocr import LocalVision


def _table(headers, values):
    rows = ("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in (headers, values))
    return "<table>" + "".join(rows) + "</table>"


def test_numeric_vision_requires_observed_column_alignment():
    headers = ["11", "", "13", "14"]
    correct = _table(["11", "12", "13", "14"], ["1", "2", "3", "4"])
    shifted = _table(["12", "13", "14", "15"], ["1", "2", "3", "4"])
    assert numeric_vision._numeric_rows(correct, headers, labelled=False)[1] == ["1", "2", "3", "4"]
    assert numeric_vision._numeric_rows(shifted, headers, labelled=False) is None
    assert numeric_vision._numeric_rows(correct.replace("<td>2", '<td colspan="2">2'),
                                        headers, labelled=False) is None
    malformed = correct.replace("<td>4</td></tr>", "<td>4</tr></td>")
    assert numeric_vision._numeric_rows(malformed, headers, labelled=False) is None


def test_mixed_fraction_requires_unambiguous_corroboration():
    table = numeric_vision._readings("-71/2°")
    assert table == {"−71/2°", "−7½°"}
    assert numeric_vision._agreement(table, table) is None
    cropped = numeric_vision._readings(r"$$- 7 ^{1} / _{2} ^{\circ}$$")
    assert numeric_vision._agreement(table, cropped) == "−7½°"
    assert numeric_vision._readings("-1/2°") == {"−½°"}
    assert not numeric_vision._readings("1\n2")
    rows = numeric_vision._numeric_rows(_table(["1"], ["1<br>2"]), ["1"], labelled=False)
    assert not numeric_vision._readings(rows[1][0])
    assert numeric_vision._readings("742<sup>2</sup>)") == {"742²)"}
    assert numeric_vision._readings("738<sup>3)</sup>") == {"738³)"}
    assert not numeric_vision._readings("7383)")
    assert numeric_vision._readings("-71/2°", mixed=True) == {"−7½°"}
    assert numeric_vision._readings("+3/2°", mixed=True, prior="+3½") == {"+3½°"}
    assert numeric_vision._readings(r"+3^{\prime}/_{2}^{\circ}", mixed=True, prior="+3½") == {"+3½°"}
    assert not numeric_vision._readings(r"+3^{\prime}/_{2}^{\circ}", mixed=True)


def test_numeric_reread_keeps_unconfirmed_model_reading_out_of_cell(monkeypatch):
    grid = [[(20 * i, 40 * row, 20 * (i + 1), 40 * (row + 1)) for i in range(6)] for row in range(2)]
    values = [["Day", "1", "2", "3", "4", "5"], ["Temperature", "", "−8", "−1°", "0°", ""]]
    replies = iter([
        _table(values[0], ["Temperature", "-6°", "-8°", "-1°", "0°", "+2°"]),
        _table(["1", "2", "3", "4"], ["-6°", "-8", "-1°", "0°"]),
        "-8", "-8",
        None,
        "+3°", None,
    ])
    monkeypatch.setattr(numeric_vision, "_submit", lambda *_args: next(replies))
    audit = numeric_vision.reread_numeric_cells(
        np.full((80, 120), 240, np.uint8), grid, values, LocalVision("http://127.0.0.1:11437", "ocr"))
    assert values[1] == ["Temperature", "−6°", "−8", "−1°", "0°", ""]
    assert audit == {"status": "unavailable", "columns": [1]}


def test_faint_header_needs_a_second_read_of_each_missing_identifier(monkeypatch):
    grid = [[(20 * i, 40 * row, 20 * (i + 1), 40 * (row + 1)) for i in range(7)] for row in range(2)]
    values = [["Day", "1", "", "", "4", "", ""], ["Pressure", "10", "", "", "40", "50", "60"]]
    replies = iter([
        _table(["Day", "1", "2", "3", "4", "5", "6"], ["Pressure", "10", "20", "30", "40", "50", "60"]),
        _table(["1", "2", "3", "4"], ["10", "20", "30", "40"]),
        _table(["5", "6"], ["50", "60"]),
        "8",
    ])
    native = iter([("5", 85), ("8", 85)])
    monkeypatch.setattr(numeric_vision, "_submit", lambda *_args: next(replies))
    monkeypatch.setattr(numeric_vision, "read_crop", lambda *_args, **_kwargs: next(native))

    audit = numeric_vision.reread_numeric_cells(np.full((80, 140), 240, np.uint8), grid, values,
                                              LocalVision("http://127.0.0.1:11437", "ocr"), weak_grid=True)

    assert values[0] == ["Day", "1", "2", "3", "4", "5", ""]
    assert values[1] == ["Pressure", "10", "20", "30", "40", "50", "60"]
    assert audit["header_columns"] == [2, 3, 5]


def test_a_flattened_note_needs_two_isolated_readings(monkeypatch):
    grid = [[(30 * i, 50 * row, 30 * (i + 1), 50 * (row + 1)) for i in range(6)] for row in range(2)]
    values = [["Day", "1", "2", "3", "4", "5"], ["Pressure", "", "738³)", "740", "750", "760"]]
    replies = iter([
        _table(values[0], ["Pressure", "7313)", "738", "740", "750", "760"]),
        _table(["1", "2", "3", "4"], ["7313)", "738", "740", "750"]),
        "731^{3)}", "731³)",
    ])
    monkeypatch.setattr(numeric_vision, "_submit", lambda *_args: next(replies))

    audit = numeric_vision.reread_numeric_cells(np.full((100, 180), 240, np.uint8), grid, values,
                                              LocalVision("http://127.0.0.1:11437", "ocr"))

    assert values[1][1:3] == ["731³)", "738³)"]
    assert audit["columns"] == [1]
