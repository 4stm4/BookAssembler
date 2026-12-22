from src.corpus.math_layout import exercise_text, mark_exercise_lines, remove_edge_strokes


def test_positioned_answer_choices_keep_tabs_without_suggesting_a_table():
    def word(value, left, right):
        return {"text": value, "bbox": [left, 110, right, 129]}

    row = {"bbox": [100, 110, 400, 129], "text": "a) 2; 6) 12; в) −1.", "source_words": [
        word("a)", 100, 107), word("2;", 113, 125), word("6)", 158, 167),
        word("12;", 175, 199), word("в)", 215, 224), word("−1.", 230, 248),
    ]}
    mark_exercise_lines([row])
    assert row["text"] == "а) 2; б) 12; в) −1."
    assert row["source_words"][2]["separator"] == row["source_words"][4]["separator"] == "\t"
    assert "separator" not in row["source_words"][0]


def test_exercise_text_reflows_words_and_keeps_display_equations_and_choices():
    assert exercise_text([
        "112. Округлите число. Найдите относитель-",
        "ную погрешность для 24 °С.",
        "а) (x+1)(x—1)=x²—1;",
        "б) 10х² при х=—2;\tв) 16.",
    ]) == (
        "112. Округлите число. Найдите относительную погрешность для 24 °C.\n"
        "а) (x + 1)(x − 1) = x² − 1;\nб) 10x² при x = −2;\tв) 16."
    )


def test_repeated_margin_stroke_is_removed_without_touching_ordinary_symbols():
    lines = []
    for top in range(150, 360, 35):
        body = {"text": "+ 2", "bbox": [620, top, 670, top + 18]}
        stroke = {"text": "|", "bbox": [980, top + 2, 983, top + 24]}
        lines.append({"bbox": [620, top, 983, top + 24], "text": "+ 2 |", "source_words": [body, stroke]})
    remove_edge_strokes(lines)
    assert all(line["text"] == "+ 2" and line["bbox"][2] == 670 for line in lines)

    solitary = {"bbox": [980, 930, 983, 946], "text": "|"}
    rows = [{**solitary, "source_words": [solitary]}]
    remove_edge_strokes(rows)
    assert rows[0]["text"] == "|"


def test_math_copy_distinguishes_parenthetical_prose_from_another_factor():
    assert exercise_text(["Найдите функцию y=x² (см. график).", "а) 3a (x+2) = 0;"]) == (
        "Найдите функцию y = x² (см. график).\nа) 3a(x + 2) = 0;"
    )
    assert exercise_text(["Точки A и В на графике. Точка А в плоскости."]) == "Точки A и B на графике. Точка A в плоскости."
    assert exercise_text(["Ордината точки", "Вв 12 раз больше. Площадь 50 cm²."]) == (
        "Ордината точки B в 12 раз больше. Площадь 50 см²."
    )
