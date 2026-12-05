"""Goat format specifics: whitelist banlist parsing, name resolution,
deck loading and legality validation."""
import os
import re

from .ocgcore import REPO, CardDatabase

LFLIST_PATH = os.path.join(REPO, "deps", "LFLists", "GOAT.lflist.conf")


def load_lflist(path=LFLIST_PATH):
    """Parse the GOAT whitelist: {card_id: max_copies}. Cards absent from
    the whitelist are illegal (0 copies)."""
    limits = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(("#", "!", "$")):
                continue
            m = re.match(r"^(\d+)\s+(\d+)", line)
            if m:
                limits[int(m.group(1))] = int(m.group(2))
    return limits


def _norm(name):
    return re.sub(r"\s*\((?:goat|pre-errata|anime|dm)\)\s*$", "",
                  name.strip().lower())


class GoatPool:
    """Name -> whitelisted card id resolution + deck validation."""

    def __init__(self, db: CardDatabase = None, lflist_path=LFLIST_PATH):
        self.db = db or CardDatabase()
        self.limits = load_lflist(lflist_path)
        self.by_name = {}
        for cid in self.limits:
            name = self.db.names.get(cid)
            if name:
                self.by_name.setdefault(_norm(name), cid)

    def resolve(self, name):
        cid = self.by_name.get(_norm(name))
        if cid is None:
            raise KeyError(f"not in goat pool: {name!r}")
        return cid

    def to_goat_id(self, cid):
        """Map an arbitrary printing/errata id to the whitelisted goat id
        for the same card name, if any."""
        if cid in self.limits:
            return cid
        name = self.db.names.get(cid)
        if name is None:
            # alt-art printings use base passcode +/- a small offset and
            # aren't all in BabelCDB; fall back to a known neighbor id
            for delta in (-1, 1, -2, 2, -3, 3):
                name = self.db.names.get(cid + delta)
                if name and _norm(name) in self.by_name:
                    return self.by_name[_norm(name)]
            return None
        return self.by_name.get(_norm(name))

    def load_decklist(self, path):
        """Load 'N Card Name' lines (or .ydk passcode lines). Sections:
        lines '#main'/'#extra' switch; default main. Returns (main, extra).
        Non-goat ids in .ydk files are remapped by name when possible."""
        main, extra = [], []
        target = main
        is_ydk = path.endswith(".ydk")
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                low = line.lower()
                if low.startswith(("#extra", "!extra")):
                    target = extra
                    continue
                if low.startswith(("#side", "!side")):
                    target = None
                    continue
                if low.startswith(("#main", "#created", "#")):
                    if low.startswith("#main"):
                        target = main
                    continue
                if target is None:
                    continue
                if is_ydk and not re.fullmatch(r"\d+", line):
                    continue  # stray comment line (e.g. "created by...")
                if re.fullmatch(r"\d+", line):
                    cid = self.to_goat_id(int(line))
                    if cid is None:
                        raise KeyError(
                            f"{line}: not in goat pool "
                            f"({self.db.names.get(int(line))})")
                    target.append(cid)
                else:
                    m = re.match(r"^(\d+)x?\s+(.*)$", line)
                    count, name = ((int(m.group(1)), m.group(2))
                                   if m else (1, line))
                    target.extend([self.resolve(name)] * count)
        return main, extra

    def validate(self, main, extra):
        problems = []
        if not 40 <= len(main) <= 60:
            problems.append(f"main deck has {len(main)} cards")
        if len(extra) > 15:
            problems.append(f"extra deck has {len(extra)} cards")
        from collections import Counter
        for cid, n in Counter(main + extra).items():
            limit = self.limits.get(cid, 0)
            if n > limit:
                problems.append(
                    f"{self.db.name(cid)} x{n} exceeds limit {limit}")
        return problems
