import numpy as np

from specdec import CharVocab, NGramLM, SpecStats, speculative_sample
from specdec.analysis import acceptance_by_class, bar_chart, char_class
from specdec.corpus import CORPUS


def test_char_class():
    assert [char_class(c) for c in " \na7,."] == ["space", "space", "letter", "digit", "punctuation", "punctuation"]


def test_counts_by_class():
    chars = ["a", " ", ","]
    rows = acceptance_by_class([(0, True), (0, False), (1, True), (2, False)], chars)
    assert (rows["letter"].checked, rows["letter"].accepted) == (2, 1)
    assert rows["space"].rate == 1.0
    assert rows["punctuation"].rate == 0.0
    assert rows["digit"].checked == 0 and rows["digit"].rate == 0.0


def test_trace_agrees_with_stats():
    v = CharVocab(CORPUS)
    ids = v.encode(CORPUS)
    target = NGramLM(ids, len(v), n=5, k=0.001)
    draft = NGramLM(ids, len(v), n=3, k=0.001)
    st = SpecStats()
    speculative_sample(target, draft, v.encode("the "), 300, 4, np.random.default_rng(3), st)
    assert len(st.checked) == st.accepted + st.rejected
    assert sum(ok for _, ok in st.checked) == st.accepted
    rows = acceptance_by_class(st.checked, v.chars)
    assert sum(r.checked for r in rows.values()) == len(st.checked)


def test_bar_chart_skips_empty_classes():
    rows = acceptance_by_class([(0, True), (1, False)], ["a", " "])
    text = bar_chart(rows, width=10)
    assert "letter ##########" in text and "digit" not in text
