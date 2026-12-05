#!/usr/bin/env python3
"""First-pass parser for DuelingBook replay JSON (goat format).

Input: replay JSON as captured from the /view-replay endpoint (or the
re-serialized {duelId, format, p1, p2, plays} wrapper used in samples/).

Output: a structured event list -- one event per play entry:
    game, turn, seconds, player, action_type, card_name, zone_from, zone_to
plus a summary of entries that could not be classified.

DuelingBook is a *manual* simulator: plays are UI actions, not engine
decisions. The log strings are the most reliable source of zone info, so we
combine the structured fields (play, card, id) with regex over
private_log/public_log (private_log reveals hidden card identities and is
present for both players in the samples).
"""

import json
import re
import sys
from dataclasses import dataclass, asdict, field

# ---------------------------------------------------------------------------
# Play-type classification
# ---------------------------------------------------------------------------

# play -> (action_type, default zone_from, default zone_to)
PLAY_TABLE = {
    "Draw card":        ("draw", "deck", "hand"),
    "Mill":             ("mill", "deck", "gy"),
    "Normal Summon":    ("normal_summon", "hand", "monster_zone"),
    "SS ATK":           ("special_summon_atk", None, "monster_zone"),
    "SS DEF":           ("special_summon_def", None, "monster_zone"),
    "Flip Summon":      ("flip_summon", "monster_zone", "monster_zone"),
    "Flip":             ("flip_faceup", "monster_zone", "monster_zone"),
    "Set monster":      ("set_monster", "hand", "monster_zone"),
    "Set ST":           ("set_spelltrap", "hand", "st_zone"),
    "Activate ST":      ("activate_spelltrap", None, "st_zone"),
    "To GY":            ("to_grave", None, "gy"),
    "To hand":          ("to_hand", None, "hand"),
    "To T Deck":        ("to_top_deck", None, "deck_top"),
    "To B Deck":        ("to_bottom_deck", None, "deck_bottom"),
    "To deck":          ("to_deck", None, "deck"),
    "To ED":            ("to_extra_deck", None, "extra_deck"),
    "Banish":           ("banish", None, "banished"),
    "Banish FD":        ("banish_facedown", None, "banished"),
    "Attack":           ("attack", "monster_zone", "monster_zone"),
    "Attack directly":  ("attack_direct", "monster_zone", None),
    "To ATK":           ("position_atk", None, None),
    "To DEF":           ("position_def", None, None),
    "Move":             ("move_zone", None, None),
    "Target card":      ("target", None, None),
    "Declare":          ("declare_effect", None, None),
    "Activate":         ("activate", None, None),
    "Edit stats":       ("edit_stats", None, None),
    "Add counter":      ("add_counter", None, None),
    "Remove counter":   ("remove_counter", None, None),
    "Life points":      ("life_points", None, None),
    "Coin":             ("coin_flip", None, None),
    "Die":              ("dice_roll", None, None),
    "Show hand":        ("reveal_hand", "hand", None),
    "Reveal":           ("reveal", None, None),
    "Shuffle deck":     ("shuffle_deck", None, None),
    "Shuffle hand":     ("shuffle_hand", None, None),
    # phases / turn structure
    "Start turn":       ("phase_draw", None, None),
    "Enter SP":         ("phase_standby", None, None),
    "Enter M1":         ("phase_main1", None, None),
    "Enter BP":         ("phase_battle", None, None),
    "Enter M2":         ("phase_main2", None, None),
    "Enter EP":         ("phase_end", None, None),
    "End turn":         ("end_turn", None, None),
    # match / game structure
    "Pick first":       ("pick_first", None, None),
    "Admit defeat":     ("admit_defeat", None, None),
    "Siding":           ("siding_start", None, None),
    "Done siding":      ("siding_done", None, None),
    "Begin next duel":  ("next_game", None, None),
    "Offer rematch":    ("offer_rematch", None, None),
    "Accept rematch":   ("accept_rematch", None, None),
    # noise / non-game
    "Duel message":     ("chat", None, None),
    "Good":             ("signal_ok", None, None),
    "Thinking":         ("thinking", None, None),
    "View deck":        ("view_pile", None, None),
    "View GY":          ("view_pile", None, None),
    "View GY 2":        ("view_pile", None, None),
    "View ED":          ("view_pile", None, None),
    "View ED 2":        ("view_pile", None, None),
    "View Banished":    ("view_pile", None, None),
    "View Banished 2":  ("view_pile", None, None),
    "Stop viewing":     ("view_stop", None, None),
    "Add watcher":      ("watcher", None, None),
    "Remove watcher":   ("watcher", None, None),
    "Left duel":        ("connection", None, None),
    "Rejoin duel":      ("connection", None, None),
    "Resume game":      ("connection", None, None),
    "Countdown":        ("connection", None, None),
}

# Actions that constitute actual game state changes (vs. noise/meta)
STATE_ACTIONS = {
    "draw", "mill", "normal_summon", "special_summon_atk", "special_summon_def",
    "flip_summon", "flip_faceup", "set_monster", "set_spelltrap",
    "activate_spelltrap", "activate", "to_grave", "to_hand", "to_top_deck",
    "to_bottom_deck", "to_deck", "to_extra_deck", "banish", "banish_facedown",
    "attack", "attack_direct", "position_atk", "position_def", "move_zone",
    "life_points", "edit_stats", "add_counter", "remove_counter",
    "coin_flip", "dice_roll",
}

# ---------------------------------------------------------------------------
# Zone extraction from log strings
# ---------------------------------------------------------------------------

QUOTED = r'"((?:[^"\\]|\\.)+)"'

ZONE_PATTERNS = [
    # from X to Y
    (re.compile(r"from (?P<f>hand) \(\d+/\d+\) to (?P<t>[MS]-\d)"), "f", "t"),
    (re.compile(r"from (?P<f>[MS]-\d|hand|GY|Deck|Banished|Extra Deck|top of deck) to (?P<t>[MS]-\d|hand|GY|Deck|Banished|Extra Deck|top of deck|bottom of deck)"), "f", "t"),
    (re.compile(r"from (?P<f>hand) \(\d+/\d+\)"), "f", None),
    (re.compile(r"from (?P<f>[MS]-\d|GY|Deck|Banished|Extra Deck|top of deck)"), "f", None),
    (re.compile(r"to (?P<t>[MS]-\d|hand|GY|Deck|Banished|Extra Deck|top of deck|bottom of deck)"), None, "t"),
    (re.compile(r"in (?P<t>[MS]-\d)"), None, "t"),
]

CARD_RE = re.compile(QUOTED)


def norm_zone(z):
    if z is None:
        return None
    z = z.strip()
    mapping = {"GY": "gy", "Deck": "deck", "hand": "hand", "Banished": "banished",
               "Extra Deck": "extra_deck", "top of deck": "deck_top",
               "bottom of deck": "deck_bottom"}
    if z in mapping:
        return mapping[z]
    if re.fullmatch(r"M-\d", z):
        return z  # keep explicit monster zone index
    if re.fullmatch(r"S-\d", z):
        return z
    return z


def best_log(play):
    """Return (private_or_public_text, public_text). log may be dict or list."""
    lg = play.get("log")
    if isinstance(lg, dict):
        return lg.get("private_log") or lg.get("public_log") or "", lg.get("public_log") or ""
    if isinstance(lg, list) and lg:
        # 'Pick first' carries a list (choice + both opening hands)
        texts = [l.get("private_log") or l.get("public_log") or "" for l in lg]
        return " | ".join(texts), " | ".join(l.get("public_log") or "" for l in lg)
    return "", ""


def extract_card(play, log_text):
    card = play.get("card")
    if isinstance(card, dict):
        return card.get("name")
    if isinstance(card, str):
        return card
    m = CARD_RE.search(log_text)
    if m:
        return m.group(1).replace('\\"', '"')
    return None


def extract_zones(log_text, default_from, default_to):
    zf, zt = None, None
    for rx, fk, tk in ZONE_PATTERNS:
        m = rx.search(log_text)
        if m:
            gd = m.groupdict()
            if fk and gd.get("f") and zf is None:
                zf = gd["f"]
            if tk and gd.get("t") and zt is None:
                zt = gd["t"]
            if zf and zt:
                break
    return norm_zone(zf) or default_from, norm_zone(zt) or default_to


@dataclass
class Event:
    index: int
    game: int
    turn: int
    seconds: int | None
    player: str | None
    action_type: str | None
    card_name: str | None
    zone_from: str | None
    zone_to: str | None
    is_state_action: bool = False
    raw_play: str = ""
    detail: str = ""


def parse_replay(data):
    plays = data["plays"] if isinstance(data, dict) else data
    events = []
    unparsed = {}
    game = 1
    turn = 0
    for i, p in enumerate(plays):
        play = p.get("play", "")
        priv, pub = best_log(p)
        player = p.get("username")

        if play == "Begin next duel":
            game += 1
            turn = 0
        if play in ("Pick first",):
            turn = 1
        if play == "Start turn":
            turn += 1

        entry = PLAY_TABLE.get(play)
        if entry is None:
            unparsed[play] = unparsed.get(play, 0) + 1
            events.append(Event(i, game, turn, p.get("seconds"), player,
                                None, None, None, None, False, play, pub[:120]))
            continue

        action, dzf, dzt = entry
        card = extract_card(p, priv)
        zf, zt = extract_zones(priv, dzf, dzt)
        events.append(Event(i, game, turn, p.get("seconds"), player, action,
                            card, zf, zt, action in STATE_ACTIONS, play,
                            (priv if action == "chat" else pub)[:120]))
    return events, unparsed


def summarize(events, unparsed):
    total = len(events)
    parsed = sum(1 for e in events if e.action_type is not None)
    state = [e for e in events if e.is_state_action]
    state_with_card_expected = [e for e in state if e.action_type not in (
        "life_points", "edit_stats", "add_counter", "remove_counter",
        "coin_flip", "dice_roll", "attack_direct", "shuffle_deck", "shuffle_hand")]
    state_with_card = sum(1 for e in state_with_card_expected if e.card_name)
    return {
        "total_plays": total,
        "classified": parsed,
        "classify_rate": round(parsed / total, 4) if total else 0,
        "state_change_events": len(state),
        "state_events_with_card_name": state_with_card,
        "card_name_rate_on_state_events": round(
            state_with_card / len(state_with_card_expected), 4) if state_with_card_expected else 0,
        "games_in_match": max((e.game for e in events), default=0),
        "max_turn_seen": max((e.turn for e in events), default=0),
        "unparsed_play_types": unparsed,
    }


def main():
    if len(sys.argv) < 2:
        print("usage: parse_replay.py replay.json [--events out.jsonl]")
        sys.exit(1)
    data = json.load(open(sys.argv[1]))
    events, unparsed = parse_replay(data)
    summary = summarize(events, unparsed)
    if "--events" in sys.argv:
        out = sys.argv[sys.argv.index("--events") + 1]
        with open(out, "w") as fh:
            for e in events:
                fh.write(json.dumps(asdict(e)) + "\n")
    meta = {k: data.get(k) for k in ("duelId", "format", "p1", "p2") if isinstance(data, dict)}
    print(json.dumps({"meta": meta, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
