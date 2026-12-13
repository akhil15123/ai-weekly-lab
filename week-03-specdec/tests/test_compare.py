from specdec.compare import compare, to_markdown


def test_compare_covers_every_technique():
    rows = compare(n_tokens=200)
    names = [r.name for r in rows]
    assert names[0] == "autoregressive"
    assert {"speculative", "adaptive γ", "tree, 4 branches", "multi-head draft", "early stop 0.7", "lenient 0.5"} <= set(names)
    base = rows[0]
    assert base.tokens_per_pass == base.speedup_cheap == base.speedup_costly == 1.0


def test_only_lenient_is_inexact_and_numbers_are_sane():
    rows = compare(n_tokens=200)
    assert [r.name for r in rows if not r.exact] == ["lenient 0.5"]
    for r in rows[1:]:
        assert 0 < r.acceptance <= 1
        assert r.tokens_per_pass >= 1
        assert r.speedup_costly <= r.speedup_cheap  # dearer drafts never help more


def test_better_draft_gives_more_tokens_per_pass():
    weak = {r.name: r for r in compare(n_tokens=300, draft_n=2)}
    strong = {r.name: r for r in compare(n_tokens=300, draft_n=4)}
    assert strong["speculative"].tokens_per_pass > weak["speculative"].tokens_per_pass


def test_markdown_table_has_a_row_per_technique():
    rows = compare(n_tokens=100)
    table = to_markdown(rows)
    assert table.count("\n") == len(rows) + 1
    assert "| lenient 0.5 | no |" in table
