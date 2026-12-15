"""Whole-book translation (RFC 0021 §2, §5.1): units, resume, agents.

"Programming the Z80" is 630 pages, some 7200 paragraphs: tens of hours of a
7B model on the edge cluster, a few on the GPU. A job that long stops — a
deploy, a GPU session that ran out — so what it did has to stay done, and
what it could not do must not come out as a "translation" in English.
"""
import threading
import time

import pytest

from src.assembler import translator as T
from src.assembler.latex_builder import build_latex
from src.krm.models import (
    CodeBlock,
    ContainerUnit,
    DiagramBlock,
    KnowledgeDocument,
    ListBlock,
    ListItemBlock,
    NormalizedRect,
    ParagraphBlock,
    StyledTextSpan,
    TableBlock,
    TableCell,
    TextLineInline,
    TocEntryBlock,
    UnknownBlock,
    VisualLayout,
)

RU = "Russian"
EDGE = T.Target("edge", "http://edge", "qwen2.5:7b")


def para(*lines, page=0):
    return ParagraphBlock(
        inlines=[TextLineInline(spans=[StyledTextSpan(text=l)]) for l in lines],
        visual_layout=VisualLayout(bounding_box=NormalizedRect(0.1, 0.1, 0.9, 0.2),
                                   page_or_screen_index=page),
    )


def book(*children):
    return KnowledgeDocument(title="zaks", root_containers=[
        ContainerUnit(title="", level=1, children=list(children))])


def source_of(prompt):
    return prompt.split("Text:\n", 1)[1]


def russian(text):
    return "Перевод: " + " ".join(["слово"] * max(1, len(text) // 6))


@pytest.fixture()
def agent(monkeypatch):
    """A well-behaved agent: Russian of about the source's length."""
    calls = []

    def call(target, prompt):
        calls.append((target.name, source_of(prompt)))
        return russian(source_of(prompt))

    monkeypatch.setattr(T, "_call_target", call)
    return calls


def seg(block):
    return block.metadata["translations"][RU]


def test_duplicate_heading_after_model_commentary_keeps_the_translation():
    section = ContainerUnit(title="Example heading")
    T._record_translation(section, section.title,
                          "Заголовок\n\nThe translation of the title provided is:\n\nЗаголовок", RU)
    T.discard_translation_commentary(KnowledgeDocument(root_containers=[section]))

    assert seg(section)["target_text"] == "Заголовок"
    assert seg(section)["lineage"]["output_hash"] == T._sha("Заголовок")


def test_glossed_examples_keep_the_data_and_translate_the_free_meaning():
    source = '(12) qayna=mi yesterday=direct ‘They came back yesterday.’ [Author 2003, ex. 12]'
    translated = '(12) qayna=mi yesterday=direct «Они вернулись вчера.» [Author 2003, ex. 12]'
    assert T._rejection(source, translated, RU) is None
    assert T._rejection(source, source, RU) == "reply is not in the target language"
    assert T._rejection(source, translated.replace("qayna=mi", "qayna=ma"), RU) == "reply is not in the target language"
    assert T._rejection(source, translated.replace("2003", "2004"), RU) == "reply is not in the target language"


def test_translation_audit_counts_pending_and_language_specific_diagrams():
    diagram = DiagramBlock(visual_layout=para("", page=2).visual_layout, metadata={
        "diagram_tikz": r"\begin{tikzpicture}\node {Данные};\end{tikzpicture}",
        "diagram_target_lang": "Russian",
    })
    doc = book(diagram)
    russian = T.translation_completeness(doc, "ru")
    english = T.translation_completeness(doc, "English")
    assert russian["diagrams"]["translated"] == 1 and russian["complete"]
    assert english["missing"] == 0 and not english["complete"]
    assert english["diagram_missing_pages"] == [3]


class TestSourceText:
    def test_a_word_hyphenated_at_the_line_end_is_whole_again(self):
        p = para("the stack pointer must be in-", "cremented by one.")
        assert T.source_text("paragraph", p) == "the stack pointer must be incremented by one."

    def test_a_hyphen_before_a_capital_stays(self):
        assert T.join_lines(["the IX-", "Register"]) == "the IX- Register"

    def test_spans_keep_their_own_spaces(self):
        line = TextLineInline(spans=[StyledTextSpan(text="LD "), StyledTextSpan(text="A"),
                                     StyledTextSpan(text=",(HL)")])
        assert T._line_text(line) == "LD A,(HL)"

    def test_two_spans_that_would_glue_two_words_get_a_space(self):
        line = TextLineInline(spans=[StyledTextSpan(text="IX"), StyledTextSpan(text="IY")])
        assert T._line_text(line) == "IX IY"


class TestUnits:
    def test_a_sentence_cut_by_the_page_break_is_one_unit(self):
        head = para("(In other microprocessors, the stack pointer points just above the", page=16)
        tail = para("last actual entry.)", page=17)
        [unit] = T.collect_units(book(head, tail))
        assert unit.blocks == [head, tail]
        assert unit.text.endswith("points just above the last actual entry.)")

    def test_a_word_cut_by_the_page_break_is_whole_again(self):
        [unit] = T.collect_units(book(para("must be in-", page=3), para("cremented by one.", page=4)))
        assert unit.text == "must be incremented by one."

    @pytest.mark.parametrize("first, second, pages", [
        ("The sentence ends here.", "and this is lower case", (3, 4)),
        ("no end of sentence", "But this starts a new one.", (3, 4)),
        ("no end of sentence", "and lower case", (3, 3)),
        ("no end of sentence", "and lower case", (3, 5)),
    ])
    def test_otherwise_paragraphs_stay_apart(self, first, second, pages):
        units = T.collect_units(book(para(first, page=pages[0]), para(second, page=pages[1])))
        assert len(units) == 2

    def test_headings_and_contents_entries_are_translated(self):
        entry = TocEntryBlock(entry_text="Registers and Flags", chapter_number="1.2")
        chapter = ContainerUnit(title="THE STACK", level=1, children=[entry])
        doc = KnowledgeDocument(title="zaks", root_containers=[chapter])
        assert [(u.kind, u.text) for u in T.collect_units(doc)] == [
            ("title", "THE STACK"), ("toc", "Registers and Flags")]

    def test_contents_description_invalidates_title_only_cache(self, monkeypatch):
        entry = TocEntryBlock(entry_text="Input and Output", page_label="52")
        doc = book(entry)
        T._record_translation(entry, "Input and Output", "Ввод и вывод", RU)
        entry.metadata["toc_description"] = ["Parallel and serial transfers"]

        [unit] = T.collect_units(doc)
        assert unit.text == "Input and Output\n\nParallel and serial transfers"
        assert T.translation_completeness(doc, RU)["missing"] == 1
        assert T._rejection(unit.text, "Ввод и вывод", RU, kind="toc")
        assert T._rejection(unit.text, "Ввод и вывод\n\nParallel and serial transfers", RU, kind="toc")

        def translate(target, prompt):
            assert source_of(prompt) == unit.text
            return "Ввод и вывод\n\nПараллельная и последовательная передача"

        monkeypatch.setattr(T, "_call_target", translate)
        assert T.translate_document(doc, RU, [EDGE]).done == 1
        assert T.translation_completeness(doc, RU)["missing"] == 0
        rendered = build_latex(doc, RU)
        assert "Ввод и вывод\\dotfill 52" in rendered
        assert "Параллельная и последовательная передача" in rendered
        assert "Parallel and serial transfers" not in rendered

        entry.visual_layout = VisualLayout(bounding_box=NormalizedRect(0.1, 0.2, 0.9, 0.23),
                                           page_or_screen_index=0)
        face = {"face": "serif", "size": 10.0, "bold": False, "italic": False}
        entry.metadata["printed_lines"] = [
            dict(face, part="title", text="Input and Output �52", box=[0.1, 0.2, 0.9, 0.23], baseline=0.22),
            dict(face, part="description", text="Parallel and serial transfers",
                 box=[0.2, 0.24, 0.8, 0.27], baseline=0.26),
        ]
        overlay = build_latex(doc, RU, page_aware=True)
        assert r"\kaeFitTocDescription{126.00mm}{8.91mm}{Параллельная и последовательная передача}" in overlay
        assert "anchor=base east, inner sep=0pt] at (189.00mm, -65.34mm) {52}" in overlay
        assert r"\kaeFitTocTitle{161.77mm}{Ввод и вывод}" in overlay
        assert "Parallel and serial transfers" not in overlay

    def test_unclassified_list_text_remains_translatable_and_keeps_its_marker(self, agent):
        item_content = UnknownBlock(inlines=para("An unclassified sentence in a list.").inlines)
        listing = ListBlock(list_style="alpha", items=[ListItemBlock(marker="b.", content=[item_content])])
        doc = book(listing)

        assert T.translate_document(doc, RU, [EDGE]).done == 1
        tex = build_latex(doc, RU)
        assert r"\item[b.]" in tex and seg(item_content)["target_text"] in tex

    def test_code_goes_through_as_it_is(self):
        """RFC 0021 §2.3: atomic blocks are not translated."""
        assert T.collect_units(book(CodeBlock(code_text="LD A,(HL)\nINC HL"))) == []

    def test_a_line_of_numbers_is_not_sent(self):
        assert T.collect_units(book(para("0100 3E 10"))) == []


class TestJob:
    def test_every_unit_is_translated_once(self, agent):
        a, b = para("The accumulator holds the result."), para("The flags record its properties.")
        stats = T.translate_document(book(a, b), RU, [EDGE])
        assert (stats.total, stats.done, stats.failed, stats.left) == (2, 2, 0, 0)
        assert len(agent) == 2
        assert seg(a)["target_text"].startswith("слово")  # "Перевод:" is not the translation

    def test_nothing_done_is_sent_again(self, agent):
        doc = book(para("The accumulator holds the result."), para("The flags record it."))
        T.translate_document(doc, RU, [EDGE])
        agent.clear()
        stats = T.translate_document(doc, RU, [EDGE])
        assert agent == []
        assert (stats.cached, stats.done) == (2, 0)

    def test_a_changed_source_is_translated_again(self, agent):
        p = para("The accumulator holds the result.")
        doc = book(p, para("The flags record it."))
        T.translate_document(doc, RU, [EDGE])
        p.inlines[0].spans[0].text = "The accumulator holds the sum."
        agent.clear()
        T.translate_document(doc, RU, [EDGE])
        assert agent == [("edge", "The accumulator holds the sum.")]

    def test_audit_checks_source_coverage_without_reusing_a_stale_prompt(self, agent):
        paragraph = para("The accumulator holds the result.")
        doc = book(paragraph)
        T.translate_document(doc, RU, [EDGE])
        doc.metadata["translation_glossary"] = {"accumulator": "аккумулятор"}

        assert T.translation_completeness(doc, RU)["translated"] == 1
        assert T.translation_completeness(doc, RU, require_current_prompt=True)["translated"] == 0
        assert T.translate_document(doc, RU, [EDGE]).done == 1

        paragraph.inlines[0].spans[0].text = "The accumulator holds the sum."
        assert T.translation_completeness(doc, RU)["translated"] == 0

    def test_no_reply_records_nothing(self, monkeypatch):
        monkeypatch.setattr(T, "_call_target", lambda target, prompt: None)
        p = para("The accumulator holds the result of every operation.")
        stats = T.translate_document(book(p), RU, [EDGE])
        assert stats.failed == 1
        assert "translations" not in (p.metadata or {})

    def test_the_source_echoed_back_is_not_a_translation(self, monkeypatch):
        monkeypatch.setattr(T, "_call_target", lambda target, prompt: source_of(prompt))
        p = para("The accumulator holds the result of every operation.")
        T.translate_document(book(p), RU, [EDGE])
        assert "translations" not in (p.metadata or {})
        # So the book shows the English it has, not English called Russian.
        assert "accumulator holds" in build_latex(book(p), RU)

    def test_a_short_heading_with_translation_commentary_is_not_saved(self, monkeypatch):
        paragraph = para("Signal routing")
        reply = (
            "Это заголовок раздела документации.\n\n"
            "Правильное действие: вернуть только перевод.\n"
            "Signal routing"
        )
        monkeypatch.setattr(T, "_call_target", lambda target, prompt: reply)

        stats = T.translate_document(book(paragraph), RU, [EDGE])

        assert stats.failed == 1
        assert "translations" not in paragraph.metadata

    def test_what_one_agent_failed_another_does(self, monkeypatch):
        def call(target, prompt):
            return None if target.name == "dead" else russian(source_of(prompt))
        monkeypatch.setattr(T, "_call_target", call)
        blocks = [para(f"Paragraph number {i} of the chapter on the stack.") for i in range(6)]
        stats = T.translate_document(book(*blocks), RU,
                                     [T.Target("dead", "http://dead", "m"), EDGE])
        assert (stats.done, stats.failed, stats.left) == (6, 0, 0)
        assert {seg(b)["transformation"]["agent"] for b in blocks} == {"edge"}

    def test_an_agent_that_keeps_failing_leaves_the_job(self, monkeypatch):
        monkeypatch.setattr(T, "_call_target", lambda target, prompt: None)
        blocks = [para(f"Paragraph number {i} of the chapter on the stack.") for i in range(3)]
        stats = T.translate_document(book(*blocks), RU, [EDGE])
        # Five failures in a row and the only worker is gone; the units are
        # left for the next start, not given up on.
        assert (stats.done, stats.failed, stats.left) == (0, 0, 3)

    def test_rejected_translations_do_not_retire_a_responsive_agent(self, monkeypatch):
        rejected = [para(f"Reference entry number {i}.") for i in range(T.RETIRE_AFTER)]
        valid = para("The next paragraph has a valid Russian translation.")

        def call(target, prompt):
            source = source_of(prompt)
            return source if source.startswith("Reference") else russian(source)

        monkeypatch.setattr(T, "_call_target", call)
        stats = T.translate_document(book(*rejected, valid), RU, [EDGE])

        assert (stats.done, stats.failed, stats.left) == (1, len(rejected), 0)
        assert seg(valid)["target_text"]
        assert all("translations" not in block.metadata for block in rejected)

    def test_rejected_reply_uses_a_different_prompt_and_keeps_its_cache(self, monkeypatch):
        paragraph = para("The meaning of the perfective form depends on context.")
        doc = book(paragraph)
        prompts = []

        def call(target, prompt):
            prompts.append(prompt)
            source = source_of(prompt)
            return source if len(prompts) == 1 else russian(source)

        monkeypatch.setattr(T, "_call_target", call)
        assert T.translate_document(doc, RU, [EDGE]).done == 1
        assert len(prompts) == 2 and prompts[0] != prompts[1]
        assert seg(paragraph)["transformation"]["prompt_hash"] == T._sha(prompts[1])
        assert T.translate_document(doc, RU, [EDGE]).cached == 1
        assert len(prompts) == 2

    def test_a_stopped_job_leaves_the_rest_for_the_next_start(self, agent):
        stop = threading.Event()
        stop.set()
        stats = T.translate_document(book(para("One sentence here."), para("Another one.")), RU,
                                     [EDGE], stop=stop)
        assert (stats.done, stats.left) == (0, 2)
        assert agent == []

    def test_the_segment_names_the_prompt_the_agent_and_the_model(self, agent):
        p = para("The accumulator holds the result.")
        T.translate_document(book(p), RU, [EDGE])
        s = seg(p)
        prompt = T._build_translate_prompt("The accumulator holds the result.", RU)
        assert s["transformation"]["prompt_hash"] == T._sha(prompt)
        assert (s["transformation"]["agent"], s["transformation"]["model"]) == ("edge", "qwen2.5:7b")
        assert s["source_text"] == "The accumulator holds the result."

    def test_the_continued_block_renders_nothing_of_its_own(self, agent):
        head = para("(In other microprocessors, the stack pointer points just above the", page=16)
        tail = para("last actual entry.)", page=17)
        doc = book(head, tail)
        T.translate_document(doc, RU, [EDGE])
        assert seg(tail) ["merged_into"] == head.id
        assert seg(head)["merged_with"] == [tail.id]
        tex = build_latex(doc, RU)
        assert seg(head)["target_text"] in tex
        assert "last actual entry" not in tex


class TestRejection:
    def test_a_reply_in_another_script_is_rejected(self):
        assert T._rejection("The stack pointer.", "堆栈指针。", RU)

    def test_a_heading_left_in_english_is_rejected(self):
        assert T._rejection("INTRODUCTION", "INTRODUCTION", RU)

    def test_mnemonics_kept_as_they_are_are_fine(self):
        assert T._rejection("LD A,(HL)", "LD A,(HL)", RU) is None

    def test_a_reply_out_of_proportion_is_rejected(self):
        assert T._rejection("The stack pointer points to the top of the stack.", "Стек.", RU)

    def test_quotes_and_a_label_around_the_reply_are_dropped(self):
        assert T._cleaned('Перевод: "Указатель стека."', "The stack pointer.") == "Указатель стека."

    def test_a_translation_instruction_printed_in_the_source_is_preserved(self):
        original = "Correct action: output only the translation."
        translated = "Правильное действие: вывести только перевод."

        assert T._rejection(original, translated, RU) is None


@pytest.mark.parametrize("old,new", [
    ("3.5", "4.5"),
    (r"\\ Напряжение & 3.5", ""),
    ("Напряжение", ""),
    ("{lr}", "{ll}"),
])
def test_table_translation_must_preserve_contents_and_layout(old, new):
    original = r"\begin{tabular}{lr} Delay & -10 \\ Voltage & 3.5 \end{tabular}"
    valid = r"\begin{tabular}{lr} Задержка & -10 \\ Напряжение & 3.5 \end{tabular}"
    assert T._rejection(original, valid, RU, kind="table_latex") is None
    assert T._rejection(original, valid.replace(old, new), RU, kind="table_latex")


def test_invalid_saved_table_translation_falls_back_to_source():
    from src.assembler.latex_builder import _render_translated_table

    original = r"\begin{tabular}{lr} Delay & 10 \\ Voltage & 3 \end{tabular}"
    table = TableBlock(metadata={"latex": original})
    [unit] = T.collect_units(book(table))
    invalid = r"\begin{tabular}{lr} Задержка & 20 \end{tabular}"
    T._record_unit(unit, invalid, RU, T._build_unit_prompt(unit, RU), EDGE)
    assert not T.is_translated(unit, RU)
    assert original in _render_translated_table(table, RU)


def test_reviewed_units_distinguish_translation_source_and_scan(monkeypatch):
    source = para("LOOP LD A, (HL)")
    scan = para("Corrupted OCR")
    translated = para("Input and output")
    doc = book(source, scan, translated)
    choices = {"source": source, "scan": scan, "translation": translated}
    units = {unit.head.id: unit for unit in T.collect_units(doc)}
    reviews = {
        block.id: {"input_hash": T._sha(units[block.id].text), "disposition": choice}
        for choice, block in choices.items()
    }
    reviews[translated.id]["target_text"] = "Ввод и вывод"
    T.apply_translation_reviews(doc, RU, reviews)

    audit = T.translation_completeness(doc, RU, require_current_prompt=True)
    assert (audit["translated"], audit["retained_source"], audit["retained_scan"], audit["missing"]) == (1, 1, 1, 0)
    assert audit["complete"]
    def crop(block, *, min_size_pt):
        assert block is scan and min_size_pt == 1.0
        return "crop.png"

    monkeypatch.setattr("src.assembler.latex_builder._crop_source_figure_png", crop)
    tex = build_latex(doc, RU)
    assert "LOOP LD A, (HL)" in tex
    assert "Ввод и вывод" in tex
    assert "{crop.png}" in tex
    assert "Corrupted OCR" not in tex


def test_reviewed_table_can_repair_layout_but_keeps_signed_values():
    original = r"\begin{tabular}{l} Input & -25 \end{tabular}"
    table = TableBlock(metadata={"latex": original})
    doc = book(table)
    text = r"\begin{tabular}{ll} Вход & +25 \end{tabular}"
    review = {"input_hash": T._sha(original), "disposition": "translation", "target_text": text}
    with pytest.raises(ValueError, match="changed table values"):
        T.apply_translation_reviews(doc, RU, {table.id: review})
    assert T.translation_completeness(doc, RU)["missing"] == 1

    review["target_text"] = text.replace("+25", "-25")
    T.apply_translation_reviews(doc, RU, {table.id: review})

    assert T.translation_completeness(doc, RU)["translated"] == 1
    assert review["target_text"] in build_latex(doc, RU)


def test_assembly_and_audit_report_unrecognized_pages(monkeypatch):
    legacy = para("", page=2)
    legacy.metadata = {"needs_ocr": True}
    doc = book(legacy)
    doc.metadata = {"ocr_missing_pages": [2]}
    audit = T.translation_completeness(doc, RU)
    assert audit["coverage_pct"] is None
    assert audit["complete"] is False
    assert audit["missing_pages"] == [2, 3]
    monkeypatch.setattr(T, "_generate_pdf", lambda *args, **kwargs: None)
    result = T.assemble_book(doc, RU, "unused.pdf", "job")
    assert result["complete"] is False
    assert result["ocr_missing_pages"] == [2, 3]


class TestTargets:
    AGENTS = [
        {"name": "gpu", "host": "http://gpu", "kind": "managed", "roles": ["translate"]},
        {"name": "orangepi", "host": "http://o", "active_model": "m", "roles": ["translate"]},
        {"name": "rpi5", "host": "http://r", "active_model": "m", "roles": ["translate"]},
        {"name": "down", "host": "http://down", "roles": ["translate"]},
        {"name": "vision", "host": "http://v", "kind": "multimodel", "roles": ["vision"]},
    ]

    def test_a_reachable_gpu_takes_the_whole_book(self, monkeypatch):
        """RFC 0022 §7.2: the edge cluster is the fallback, and one model
        keeps one terminology through the book."""
        from src.agents import router
        monkeypatch.setattr(router, "load_agents", lambda: self.AGENTS)
        monkeypatch.setattr(router, "probe_managed",
                            lambda host: (True, {"runner": "up", "tasks": ["qwen"]}))
        monkeypatch.setattr(router, "_probe_ollama",
                            lambda host: (host != "http://down", ["m"]))
        assert [t.name for t in T.translation_targets()] == ["gpu"] * T.GPU_WORKERS

    def test_without_a_gpu_each_reachable_ollama_is_one_worker(self, monkeypatch):
        from src.agents import router
        monkeypatch.setattr(router, "load_agents", lambda: self.AGENTS)
        monkeypatch.setattr(router, "probe_managed", lambda host: (False, {}))
        monkeypatch.setattr(router, "_probe_ollama",
                            lambda host: (host != "http://down", ["m"]))
        assert [t.name for t in T.translation_targets()] == ["orangepi", "rpi5"]

    def test_a_gpu_call_is_not_retried_on_timeout(self, monkeypatch):
        """The Runner keeps generating a timed-out answer; a retry would queue
        a copy behind it. The job puts the unit back itself."""
        from src.agents import router
        seen = {}
        monkeypatch.setattr(router, "call_infer",
                            lambda host, task, **kw: seen.update(kw, task=task) or "ok")
        T._call_target(T.Target("kaggle", "http://gpu", "qwen", "multimodel"), "prompt")
        assert (seen["task"], seen["attempts"]) == ("translate", 1)

    def test_a_manager_without_a_running_runner_is_not_a_target(self, monkeypatch):
        from src.agents import router
        monkeypatch.setattr(router, "load_agents", lambda: [
            {"name": "gpu", "host": "http://gpu", "kind": "managed", "roles": ["translate"]},
            {"name": "rpi5", "host": "http://r", "roles": ["translate"]},
        ])
        monkeypatch.setattr(router, "probe_managed", lambda host: (True, {"runner": "down"}))
        monkeypatch.setattr(router, "_probe_ollama", lambda host: (True, ["m"]))
        assert [t.name for t in T.translation_targets()] == ["rpi5"]


class TestApi:
    """The job as the editor runs it: start, progress, saved to disk, resume."""

    @pytest.fixture()
    def client(self, tmp_path, monkeypatch):
        pytest.importorskip("fastapi")
        import json

        from fastapi.testclient import TestClient

        monkeypatch.setenv("KAE_DATA_DIR", str(tmp_path))
        monkeypatch.setattr(T, "translation_targets", lambda: [EDGE])
        job_id = "translate-job"
        lines = [{"text": "The stack pointer must be in-", "bbox": [0.1, 0.1, 0.9, 0.12]},
                 {"text": "cremented by one.", "bbox": [0.1, 0.12, 0.6, 0.14]}]
        para_json = {"id": "p-1", "type": "ParagraphBlock", "page_index": 3,
                     "text": "The stack pointer must be in- cremented by one.",
                     "bbox": [0.1, 0.1, 0.9, 0.14], "lines": lines, "confidence_score": 0.9}
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / f"{job_id}.json").write_text(json.dumps({
            "title": "zaks", "_source_uri": f"upload://{job_id}.pdf", "_source_type": "pdf",
            "page_count": 4,
            "containers": [{"id": "root", "type": "ContainerUnit", "title": "", "level": 1,
                            "children": [para_json]}],
        }))
        from src.api.app import create_app
        with TestClient(create_app()) as tc:
            yield tc, job_id, docs / f"{job_id}.json"

    @staticmethod
    def wait_done(tc, job_id):
        for _ in range(100):
            if tc.get(f"/api/v1/jobs/{job_id}/progress").json().get("stage") in ("done", "error"):
                return
            time.sleep(0.05)
        pytest.fail("translation did not finish")

    def test_the_translation_is_saved_and_a_second_start_resumes(self, client, agent):
        import json
        tc, job_id, path = client
        res = tc.post(f"/api/v1/jobs/{job_id}/translate/start", json={"target_lang": RU}).json()
        assert (res["total_units"], res["cached"], res["agents"]) == (1, 0, ["edge"])
        self.wait_done(tc, job_id)
        assert agent == [("edge", "The stack pointer must be incremented by one.")]

        saved = json.loads(path.read_text())["containers"][0]["children"][0]
        assert saved["metadata"]["translations"][RU]["target_text"].startswith("слово")

        again = tc.post(f"/api/v1/jobs/{job_id}/translate/start", json={"target_lang": RU}).json()
        assert again["cached"] == 1

    def test_source_retention_review_is_audited_and_persisted(self, client):
        import json

        tc, job_id, path = client
        prefix = f"/api/v1/jobs/{job_id}/translate"
        unit, = tc.get(f"{prefix}/pending").json()["units"]
        assert unit["page"] == 4
        assert unit["source_text"] == "The stack pointer must be incremented by one."

        review = {"input_hash": "stale", "disposition": "source"}
        body = {"target_lang": RU, "reviews": {unit["node_id"]: review}}
        assert tc.post(f"{prefix}/review", json=body).status_code == 409

        review["input_hash"] = unit["input_hash"]
        result = tc.post(f"{prefix}/review", json=body)
        assert result.status_code == 200
        audit = result.json()
        assert audit["complete"] and audit["retained_source"] == 1 and audit["translated"] == 0
        assert tc.get(f"{prefix}/pending").json()["units"] == []
        stored = json.loads(path.read_text())["containers"][0]["children"][0]
        assert stored["metadata"]["translations"][RU]["disposition"] == "source"

    def test_reloaded_krm_keeps_the_audit_and_cell_translation_cache(self, tmp_path, monkeypatch, agent):
        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient

        from src.adapters.pdf_adapter import PdfSourceAdapter
        from src.analyzers.pipeline import PipelineRunner
        from src.api.app import create_app

        paragraph = para("The stack pointer is in-", "cremented by one.")
        label = para("Supply voltage in standby.")
        label.visual_layout = None
        table = TableBlock(grid=[[TableCell(content=[label])]], row_count=1, column_count=1)
        listing = CodeBlock(code_text="0100 1600 LD D,0 ; Clear D", programming_language="z80",
                            has_line_numbers=True)
        doc = book(paragraph, table, listing)
        doc.metadata["translation_glossary"] = {"voltage": "напряжение"}
        doc.metadata["toc_folio_note"] = {RU: "Номера печатного издания"}

        monkeypatch.setenv("KAE_DATA_DIR", str(tmp_path / "kae"))
        monkeypatch.setenv("KAE_SSD_PATH", str(tmp_path / "ssd"))
        monkeypatch.setenv("KAE_PYJOBKIT_BACKEND", "memory")
        monkeypatch.setattr(PdfSourceAdapter, "parse", lambda *_: doc)
        monkeypatch.setattr(PipelineRunner, "execute", lambda *_, **_kwargs: None)
        monkeypatch.setattr(T, "translation_targets", lambda: [EDGE])
        with TestClient(create_app()) as tc:
            upload = tc.post("/api/v1/documents/upload", files={"file": ("example.pdf", b"test", "application/pdf")})
            assert upload.status_code == 201
            job_id = upload.json()["job_id"]
            job = f"/api/v1/jobs/{job_id}"
            self.wait_done(tc, job_id)
            assert tc.get(f"{job}/status").json()["status"] == "COMPLETED"
            start = tc.post(f"{job}/translate/start", json={"target_lang": RU})
            assert start.status_code == 200
            self.wait_done(tc, job_id)
            audit = tc.get(f"{job}/translate/audit").json()
            assert (audit["translated"], audit["total"]) == (2, 2)

        with TestClient(create_app()) as tc:
            assert tc.get(f"{job}/translate/audit").json() == audit
            reloaded_table, reloaded_listing = tc.get(f"{job}/result").json()["containers"][0]["children"][1:]
            assert reloaded_table["rows"] == [["Supply voltage in standby."]]
            assert "_grid" not in reloaded_table
            assert reloaded_listing["programming_language"] == "z80"
            assert reloaded_listing["has_line_numbers"] is True
            import json
            saved = json.loads((tmp_path / "kae" / "docs" / f"{job_id}.json").read_text())
            assert saved["_translation_metadata"]["toc_folio_note"] == {RU: "Номера печатного издания"}
            resume = tc.post(f"{job}/translate/start", json={"target_lang": RU}).json()
            assert (resume["cached"], resume["total_units"]) == (2, 2)
        assert len(agent) == 2

    def test_audit_assigns_legacy_cells_without_geometry_to_the_table_page(self, tmp_path, monkeypatch):
        import json

        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient
        from src.api.app import create_app

        monkeypatch.setenv("KAE_DATA_DIR", str(tmp_path))
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "table.json").write_text(json.dumps({
            "containers": [{"type": "ContainerUnit", "children": [{
                "type": "TableBlock", "page_index": 3, "rows": [["Supply voltage"]],
            }]}],
        }))
        with TestClient(create_app()) as tc:
            audit = tc.get("/api/v1/jobs/table/translate/audit").json()
        assert audit["missing_by_page"] == {"4": 1}
        assert audit["missing_pages"] == [4]

    def test_the_book_is_not_assembled_while_it_is_being_translated(self, client, monkeypatch):
        tc, job_id, _ = client
        gate = threading.Event()

        def slow(target, prompt):
            gate.wait(5)
            return russian(source_of(prompt))

        monkeypatch.setattr(T, "_call_target", slow)
        tc.post(f"/api/v1/jobs/{job_id}/translate/start", json={"target_lang": RU})
        try:
            assert tc.post(f"/api/v1/jobs/{job_id}/assemble", json={"target_lang": RU}).status_code == 409
            assert tc.post(f"/api/v1/jobs/{job_id}/translate/start",
                           json={"target_lang": RU}).status_code == 409
        finally:
            gate.set()
        self.wait_done(tc, job_id)

    def test_when_the_gpu_session_ends_the_edge_carries_on(self, client, monkeypatch):
        """Kaggle's session ends mid-book: the GPU's workers leave the job and
        the edge cluster, reachable now, finishes it — nobody restarts it."""
        tc, job_id, _ = client
        gpu = T.Target("kaggle", "http://gpu", "qwen-vl", "multimodel")
        plan = iter([[gpu], [EDGE]])
        monkeypatch.setattr(T, "translation_targets", lambda: next(plan, [EDGE]))

        def call(target, prompt):
            return None if target.gpu else russian(source_of(prompt))

        monkeypatch.setattr(T, "_call_target", call)
        tc.post(f"/api/v1/jobs/{job_id}/translate/start", json={"target_lang": RU})
        self.wait_done(tc, job_id)
        assert tc.get(f"/api/v1/jobs/{job_id}/progress").json()["stage"] == "done"
        [para] = tc.get(f"/api/v1/jobs/{job_id}/result").json()["containers"][0]["children"]
        assert para["metadata"]["translations"][RU]["transformation"]["agent"] == "edge"

    def test_stop_without_a_running_job_is_404(self, client):
        tc, job_id, _ = client
        assert tc.post(f"/api/v1/jobs/{job_id}/translate/stop").status_code == 404
