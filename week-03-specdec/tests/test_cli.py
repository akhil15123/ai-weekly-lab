import pytest

from specdec.__main__ import main


def run(capsys, *args):
    assert main(list(args)) == 0
    cap = capsys.readouterr()
    return cap.out, cap.err


def test_default_run_prints_text_and_stats(capsys):
    out, err = run(capsys, "--tokens", "40", "--prompt", "the ")
    assert out.startswith("the ")
    assert "40 tokens in" in err and "speedup" in err


@pytest.mark.parametrize("args", [
    ("--draft", "heads", "--gamma", "3"),
    ("--gamma", "adaptive", "--top-p", "0.9"),
    ("--branches", "3", "--top-k", "5"),
    ("--temperature", "0", "--draft", "2"),
])
def test_modes_run(capsys, args):
    _, err = run(capsys, "--tokens", "30", *args)
    assert "30 tokens in" in err


def test_same_seed_same_text(capsys):
    a, _ = run(capsys, "--tokens", "50", "--seed", "7")
    b, _ = run(capsys, "--tokens", "50", "--seed", "7")
    assert a == b


def test_custom_corpus(tmp_path, capsys):
    f = tmp_path / "c.txt"
    f.write_text("xyz xyzzy xyz " * 50)
    out, _ = run(capsys, "--corpus", str(f), "--prompt", "xy", "--tokens", "20", "--target", "4", "--draft", "2")
    assert set(out.strip()) <= set("xyz ")


@pytest.mark.parametrize("args", [("--draft", "heads", "--gamma", "adaptive"), ("--branches", "2", "--gamma", "adaptive")])
def test_incompatible_options_exit(capsys, args):
    with pytest.raises(SystemExit):
        main(["--tokens", "5", *args])
