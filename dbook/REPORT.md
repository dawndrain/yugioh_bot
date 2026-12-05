# DuelingBook goat replays as training data (research agent findings, 2026-08-20)

## Samples & tools on disk
- `samples/goat_1032410-67455401.json` (663 plays), `samples/goat_282047-67697263.json`
  (801 plays, pristine from "Pick first"), `samples/goat_24981-68076325.json` (408 plays)
- `samples/*.events.jsonl` — parsed event lists; `parse_replay.py` — first-pass parser

## Endpoint
- Replay page `duelingbook.com/replay?id=[userId-]duelId`; data via
  `POST https://www.duelingbook.com/view-replay?id=...` with a **fresh Cloudflare
  Turnstile token per fetch** (sitekey 0x4AAAAAAC17T9xSOtcacJq5). Added specifically to
  stop replay scrapers (DB forum p=82251). Samples were captured by loading replay pages
  in a real browser session (Turnstile passes invisibly) — no bypass attempted.
- Format codes: gr/gu = Goat Rated/Unrated.

## Schema
A replay = a full bo3 match incl. siding. `plays` = flat timestamped array; each entry has
`play` (~55 types), `seconds`, `username`, `log {public_log, private_log?, type}`, plus
per-type fields (full card objects with name/serial/stats, per-card `object_id`, LP
amounts, shuffle permutations, player ratings on game end). Zones are explicit in log
strings (`Normal Summoned "Giant Rat" from hand (1/6) to M-3`).

**Key finding: `private_log` reveals hidden information for BOTH players** — every draw,
every set card identity, both opening hands at "Pick first". These are full-information
game records (contradicts YGOscope's 2020 public-only description).

## Extractability
- Board state turn-by-turn: yes (explicit zones, phases, object ids)
- Hands: yes, fully (both players, via private_log)
- Decklists: not included; mostly reconstructible from a bo3's observed cards
- Noise: ~30% non-game entries; takebacks detectable (summon then `To T Deck` of the same
  object_id); manual LP edits; causeless `To GY` shortcuts; no rules engine.
- Parser: 100% of 1,872 plays classified across 3 samples; 842 state-change events;
  100% card-name coverage. (3 samples won't show the long tail.)

## Corpus size
Duel ids are global sequential ints (~30k duels/day site-wide; counter >80M). Goat share
unknown; est. 10^5–10^6 goat replays in the id space. Bulk enumeration is infeasible by
design (Turnstile).

## Verdict
Parsing/semantics: clearly feasible, better than expected (full-info, zone-exact,
rating-tagged, includes siding). **Acquisition is the blocker.** Realistic paths:
1. Ask DuelingBook for access (they grant it to affiliated projects — YGOscope is
   "Powered by Duelingbook").
2. Community-shared replay links (tournament threads, Discords, goatformat.com):
   hundreds–low thousands of high-skill matches, fetchable at human pace in a real
   browser session — enough for an imitation-learning seed, not for Metamon-scale.
No Turnstile automation — it exists precisely to prevent that.
