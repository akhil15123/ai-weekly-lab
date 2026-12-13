"""Results at a glance: every technique on the same setup, as markdown tables.

Run: python examples/summary.py
"""

from specdec.compare import compare, to_markdown


def main():
    for draft_n in (3, 4):
        print(f"\n### {draft_n}-gram draft, 6-gram target, γ = 4, 2,000 tokens\n")
        print(to_markdown(compare(draft_n=draft_n)))


if __name__ == "__main__":
    main()
