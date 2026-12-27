"""A synthetic help-desk corpus where keyword and semantic search each fail.

Each article is about one product and one issue, written with a random pick
from synonym sets ("laptop"/"notebook"/"ultrabook", "battery"/"cell",
"drains"/"depletes"/"dies"), and names a unique model code like ``kq-4821``.

Queries come in three kinds:

* ``code``: the model code plus a word of the issue. One relevant article.
  Keyword search nails it; a dense model has never seen the code twice and
  can't place it.
* ``paraphrase``: product and issue written with synonyms the query picks
  independently. All articles on that product and issue are relevant.
  Keyword search only finds the ones that happen to use the same words;
  dense search knows the synonyms are interchangeable.
* ``mixed``: a code plus a paraphrased issue. Needs both.

``grades`` holds graded judgements as well: 2 for the relevant articles, 1
for the other articles on the same product and issue (for a code query, the
right topic but the wrong unit).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

PRODUCTS = [
    ["laptop", "notebook", "ultrabook"], ["phone", "smartphone", "handset"], ["router", "modem", "gateway"],
    ["printer", "copier", "inkjet"], ["headphones", "earbuds", "headset"], ["camera", "webcam", "camcorder"],
    ["monitor", "display", "screen"], ["keyboard", "keypad", "keyboards"], ["tablet", "slate", "ipad"],
    ["speaker", "soundbar", "loudspeaker"],
]
ISSUES = [
    [["battery", "cell"], ["drains", "depletes", "dies"], ["quickly", "fast", "rapidly"]],
    [["overheats", "overheating", "scorching"], ["fan", "cooling", "vent"], ["noise", "whine", "buzzing"]],
    [["wifi", "wireless", "wlan"], ["drops", "disconnects", "cuts"], ["signal", "connection", "link"]],
    [["update", "firmware", "upgrade"], ["fails", "stalls", "hangs"], ["install", "installation", "setup"]],
    [["sound", "audio", "volume"], ["crackles", "distorts", "stutters"], ["output", "playback", "speakers"]],
    [["charger", "adapter", "cable"], ["broken", "faulty", "defective"], ["port", "socket", "connector"]],
    [["login", "password", "sign-in"], ["rejected", "refused", "denied"], ["account", "profile", "credentials"]],
    [["flickering", "flicker", "blinking"], ["brightness", "backlight", "dimming"], ["image", "picture", "panel"]],
]
# Words that come with a product whatever its name: they are what lets a dense
# model learn that "laptop" and "ultrabook" mean the same thing.
CONTEXT = [
    ["lid", "trackpad", "hinge", "chassis"], ["sim", "touchscreen", "app", "carrier"],
    ["isp", "ethernet", "lan", "bandwidth"], ["toner", "paper", "tray", "cartridge"],
    ["ear", "bluetooth", "pairing", "mic"], ["lens", "photo", "video", "sensor"],
    ["hdmi", "pixels", "resolution", "refresh"], ["keys", "typing", "keycap", "switches"],
    ["stylus", "apps", "rotation", "case"], ["bass", "subwoofer", "music", "treble"],
]
FILLER = ("customer reported the problem started last week after normal use support steps tried restart "
          "reset settings checked warranty status replacement option escalated technician notes "
          "resolution pending confirmation follow up ticket closed").split()
CODE_LETTERS = "abcdefghjkmnpqrstuvwxyz"


@dataclass
class Corpus:
    docs: list[str]
    labels: list[tuple[int, int, str]]          # (product, issue, code) per doc
    queries: list[str] = field(default_factory=list)
    relevant: list[set[int]] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    grades: list[dict[int, int]] = field(default_factory=list)  # graded judgements per query


def _code(rng: random.Random, used: set[str]) -> str:
    while True:
        c = rng.choice(CODE_LETTERS) + rng.choice(CODE_LETTERS) + "-" + str(rng.randint(1000, 9999))
        if c not in used:
            used.add(c)
            return c


def _filler(rng: random.Random, n: int) -> list[str]:
    return rng.sample(FILLER, n) if n <= len(FILLER) else rng.choices(FILLER, k=n)


def _issue_words(rng: random.Random, issue: int) -> list[str]:
    return [rng.choice(slot) for slot in ISSUES[issue]]


def build(per_pair: int = 4, queries_per_kind: int = 100, seed: int = 0,
          filler: tuple[int, int] = (6, 6)) -> Corpus:
    """``filler`` is the (min, max) number of generic words per article; widen it for varied lengths.

    Fillers are drawn with replacement once the range passes the filler
    vocabulary, so long articles repeat words, as long real ones do.
    """
    rng = random.Random(seed)
    used: set[str] = set()
    docs, labels = [], []
    for p in range(len(PRODUCTS)):
        for i in range(len(ISSUES)):
            for _ in range(per_pair):
                code = _code(rng, used)
                words = ([rng.choice(PRODUCTS[p]), code] + _issue_words(rng, i) + rng.sample(CONTEXT[p], 2)
                         + _filler(rng, filler[0] if filler[0] == filler[1] else rng.randint(*filler)))
                rng.shuffle(words)
                docs.append(" ".join(words))
                labels.append((p, i, code))
    c = Corpus(docs, labels)
    by_pair: dict[tuple[int, int], set[int]] = {}
    for d, (p, i, _) in enumerate(labels):
        by_pair.setdefault((p, i), set()).add(d)
    qrng = random.Random(seed + 1)
    for kind in ("code", "paraphrase", "mixed"):
        for _ in range(queries_per_kind):
            d = qrng.randrange(len(docs))
            p, i, code = labels[d]
            if kind == "code":
                q = f"{code} {qrng.choice(qrng.choice(ISSUES[i]))}"
                rel = {d}
            elif kind == "paraphrase":
                q = " ".join([qrng.choice(PRODUCTS[p])] + _issue_words(qrng, i))
                rel = by_pair[(p, i)]
            else:
                q = " ".join([code] + _issue_words(qrng, i)[:2])
                rel = {d}
            c.queries.append(q)
            c.relevant.append(rel)
            c.kinds.append(kind)
            # 2: answers the query; 1: same product and issue, so useful but not the one asked for
            c.grades.append({x: 2 if x in rel else 1 for x in by_pair[(p, i)]})
    return c
