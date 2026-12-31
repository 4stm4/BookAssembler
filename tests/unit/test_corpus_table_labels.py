from contextlib import nullcontext

import cv2
import numpy as np
import pytest

from src.corpus import table_labels


def _label_with_dot_leader():
    tile = np.full((112, 290), 255, np.uint8)
    for x in range(12, 170, 14):
        cv2.rectangle(tile, (x, 16), (x + 8, 33), 0, -1)
    for y in range(44, 77):
        curve = round(6 * (1 - ((y - 60) / 16) ** 2))
        tile[y, 42 - curve:45 - curve] = 0
        tile[y, 135 + curve:138 + curve] = 0
    for left, right in ((50, 66), (83, 103), (106, 126)):
        cv2.rectangle(tile, (left, 52), (right, 70), 0, -1)
    tile[68:72, 129:133] = 0
    for x in range(155, 278, 18):
        tile[67:71, x:x + 5] = 0
    return tile


@pytest.mark.parametrize("second, expected", [("м", "Высота (в мм.)"), ("и", "Высота (в м.)")])
def test_label_removes_measured_leaders_and_rechecks_each_italic_letter(monkeypatch, second, expected):
    tile = _label_with_dot_leader()
    readings = iter(["м", second])

    def read(image, *, mode, language):
        if mode == 6:
            assert (image[67:71, 155:] == 255).all()
            assert (image[68:72, 129:133] == 0).all()
            return "Высота (в м.) -", 88
        return next(readings), 90

    monkeypatch.setattr(table_labels, "read_crop", read)
    assert table_labels.read_leader_label(tile) == expected


def test_a_short_ellipsis_does_not_trigger_label_rereading(monkeypatch):
    tile = _label_with_dot_leader()
    tile[:, 210:] = 255
    monkeypatch.setattr(table_labels, "read_crop", lambda *_args, **_kw: pytest.fail("unexpected OCR"))
    assert table_labels.read_leader_label(tile) is None


def test_short_leader_requires_support_from_two_independent_crops(monkeypatch):
    tile = _label_with_dot_leader()
    known = {"расход", "воды"}
    monkeypatch.setattr(table_labels, "russian_dictionary", lambda: nullcontext(known.__contains__))
    responses = iter(["Расход воды...", "Расход воды...", "", "Рас ход воды - .", "", ""])
    monkeypatch.setattr(table_labels, "read_crop", lambda *_a, **_kw: (next(responses), 80))
    assert table_labels.read_short_leader_label([tile, tile[:, 3:-3]]) == "Расход воды"

    responses = iter(["Расход воды...", "Расход воды...", "", "Расход воды.", "", ""])
    assert table_labels.read_short_leader_label([tile, tile[:, 3:-3]]) is None


def test_sloped_label_divider_uses_the_local_rule_to_restore_both_bands(monkeypatch):
    tile = np.full((240, 220), 250, np.uint8)
    cv2.line(tile, (0, 128), (219, 108), 20, 2)
    words = {"номер", "группы", "скорость", "потока"}
    monkeypatch.setattr(table_labels, "russian_dictionary", lambda: nullcontext(words.__contains__))
    values = iter(["Номер груп- | пы."] * 10 + ["Скорость потока . . -"] * 10)
    monkeypatch.setattr(table_labels, "read_crop", lambda *_a, **_kw: (next(values), 80))

    labels, divider = table_labels.read_sloped_row_labels(tile, .38)
    assert labels == ["Номер группы.", "Скорость потока"]
    assert .51 < divider[0] < .55 and .43 < divider[1] < .47
    assert table_labels.read_sloped_row_labels(tile, .51) is None
