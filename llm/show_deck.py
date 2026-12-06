"""Print registered decklists with card names, or write them all to
decks/LISTS.md.

  .venv/bin/python llm/show_deck.py swag chaos_turbo
  .venv/bin/python llm/show_deck.py --all     # rewrites decks/LISTS.md
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ygo.ocgcore import CoreLib, REPO  # noqa: E402
from ygo.pool import DECKS, load_deck  # noqa: E402
from ygo.llmagent import clean  # noqa: E402


def listing(name, db):
    main, extra = load_deck(name, db)
    fmt = lambda ids: ", ".join(
        f"{n}× {k}" if n > 1 else k for k, n in collections.Counter(
            clean(db.name(c)) for c in ids).items())
    out = [f"## `{name}` — {DECKS[name][1]}", f"`{DECKS[name][0]}`", "",
           f"**Main ({len(main)}):** {fmt(main)}", ""]
    if extra:
        out += [f"**Extra ({len(extra)}):** {fmt(extra)}", ""]
    return "\n".join(out)


if __name__ == "__main__":
    db = CoreLib(verbose_errors=False).db
    if sys.argv[1:] == ["--all"]:
        text = ["# Decklists", "", "Every registered deck, as the engine loads "
                "it (card versions resolved for the deck's era). Kuhb Games' "
                "lists also have their own page: decks/kuhb/README.md.", ""]
        text += [listing(n, db) for n in DECKS]
        with open(os.path.join(REPO, "decks", "LISTS.md"), "w") as f:
            f.write("\n".join(text))
        print(f"wrote decks/LISTS.md ({len(DECKS)} decks)")
    else:
        for n in sys.argv[1:]:
            print(listing(n, db))
