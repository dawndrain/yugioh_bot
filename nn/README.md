> This is the original README of the self-play neural-net bot, kept as written.
> The scripts it names now live in `nn/` and are run from the repository root
> (`python nn/train.py ...`). For the current project see the top-level README.

# yugioh_bot — superhuman GOAT format via search + RL

Goal: a superhuman Yu-Gi-Oh bot for GOAT format (April 2005), then format
science: deck tier lists, skill-ceiling measurement, card unban/time-travel
experiments, traditional format, Edison, cross-format tournaments.

## Stack (working as of 2026-08-19)

- **Engine**: `deps/ygopro-core` (edo9300, AGPL-3.0) built as
  `deps/libocgcore.dylib` (arm64) by `deps/build_core.sh`. Runs
  `DUEL_MODE_GOAT` — 2005 TCG rules incl. ignition priority, built by the
  EDOPro/goatformat.com collaboration.
- **Card data**: `deps/BabelCDB` (cards.cdb + cards-unofficial.cdb +
  goat-entries.cdb pre-errata variants), scripts in `deps/CardScripts`
  (official/ + goat/ + pre-errata/), banlist `deps/LFLists/GOAT.lflist.conf`
  (a whitelist = the entire legal pool, ~1700 ids).
- **Binding**: `ygo/ocgcore.py` (ctypes), `ygo/messages.py` (full wire
  protocol: request parsing + response encoding, derived from
  playerop.cpp), `ygo/duel.py` (duel loop, RandomAgent, GreedyAgent,
  replay-based `fork()`), `ygo/state.py` (query API + heuristic eval),
  `ygo/goat.py` (whitelist, name→id resolution, deck legality).
- **Decks**: `decks/*.ydk` — real tournament lists pulled from the Format
  Library API (`https://formatlibrary.com/api/decks?filter=formatId:eq:8`,
  per-deck `.../api/decks/{id}` returns raw ydk). Alt-art passcodes are
  remapped to whitelisted goat ids by name.

Run `/usr/bin/python3 smoke_test.py 20` (needs an **arm64** Python; conda
env is x86_64-under-Rosetta and cannot load the dylib).

Status: random and greedy-1-ply agents play complete legal goat duels at
~30k decisions/s (random). Fork determinism verified byte-identical.
Greedy beats random 4/4. Random-pilot round robin: Panda Burn 300-0
(burn needs no decisions), goat control > chaos turbo (random chaos
self-mills to deckout).

## Design decisions (from research 2026-08-19)

- **No engine snapshot API exists** (state lives partly in a Lua VM; core
  duel object non-copyable; confirmed across all 175 upstream issues).
  State key = (seed[4], ordered card list, response byte log); restore =
  replay. Verified deterministic. MCTS should keep live forked duels at
  tree nodes to amortize replay to O(1) per expansion.
- **Hidden info**: the host is omniscient (queries see everything).
  Fair agents must mask. `DUEL_PSEUDO_SHUFFLE` makes shuffles no-ops →
  determinization = deal a permuted deck consistent with observations and
  replay (IS-MCTS style).
- **Prior art** (see agent research reports in git history / chat):
  sbl1996/ygo-agent (MIT, PPO+LSTM+transformer over envpool, MR5 modern
  decks, frozen 2024) — steal its obs/action encoding design
  (docs/feature_engineering.md, docs/action.md); cjiang1209/yugioh-agent
  (2026, ctypes+edo9300 core+PyTorch PPO — validates our architecture);
  WindBot = rule-based executor baseline, no goat decks. Nobody has
  search working; nobody has goat. Field is open.
- **Data**: no engine-verified human replay corpus exists (DuelingBook is
  a manual sim). Decklists are solved (Format Library API). Plan: pure
  self-play + optional SL init from our own MCTS baseline (the tactics
  arena recipe), not human replays.

## Roadmap

1. ✅ engine + protocol + decks + random/greedy baselines
2. ✅ perfect-info MCTS (`ygo/mcts.py`): UCT/PUCT, live-fork parking,
   tree reuse across decisions (`TreeReuseMixin`)
3. ✅ throughput: Lua bytecode precompile (`deps/luadump` +
   `deps/luac_cache/`) cut duel creation 12ms → 3ms; light-replay forks
4. ✅ NN stack: `ygo/features.py` (entity rows + pointer-style action
   rows; `mask_hidden` hides opp hand/facedowns so the same cheat-teacher
   data trains an honest student), `ygo/model.py` (small entity
   transformer, policy over candidates + residual-value head),
   `selfplay.py` (AlphaZero-style shared-tree selfplay, .npz shards),
   `train.py` (MPS), `ygo/nnagent.py` (NNPolicyAgent + PUCT NNMCTSAgent)
5. ✅ batch 1 → v0 (71% acc) → arena: v0 mid-table; v0 priors HURT
   search (weak first-gen nets degrade PUCT)
5b. ✅ `ygo/heuristics.py` scripted goat agent → best agent (Elo ~1650+);
   `ScriptMCTS` (expert priors) ties it; transposition table
   (`Duel.state_key`, RNG-divergence-verified) + no-progress penalties +
   cycle guards in `Duel.run`
5c. ✅ behavior cloning (`clone_data.py`, 1600 games/1.09M samples) →
   v1c: 95% val acc, beats its teacher 7-5 at 100x the speed
5d. ⏳ v1c-guided search vs script → round-2 selfplay
   (`--teacher script` / `--model models/v1c.pt`) → v2
6. vast.ai scale-up: `cloud/setup_vast.sh` (key: /tmp/vastai.key)
7. League/population play (ByteRL lesson: naive self-play is exploitable);
   deck round-robins with strong agents → tier list, matchup matrix
8. Honest search: replay-consistent determinization IS-MCTS
   (pin revealed cards, permute unknowns via DUEL_PSEUDO_SHUFFLE, reject
   diverging worlds)
9. Format science: unban experiments, time-travel cards (Cyber Dragon per
   MBT's thread; Dragoon per MKohl40), traditional format, Edison,
   single-set formats, cross-format duels (advanced: cross-era card
   interactions may need script work)

Known leak to fix later: the honest student's value baseline
(`heuristic_eval`) still reads true facedown stats at inference.

**2026-08-21 invalidation:** all results above item 5d were generated
before the deck-shuffle fix (ocgcore does not shuffle at startup; every
duel replayed one fixed draw order per matchup — found by Dawn watching
replays, diagnosed by a sibling session). The observed deckout-equilibrium
meta (never Upstart, never Dustshoot, tribute-setting) was partly an
artifact of the deterministic game. Ladder direction likely survives;
numbers don't.

## Post-shuffle rebuild (2026-08-21)

Everything below is fit on shuffled games only; pre-fix nets are retired.

- Script v3 (`ygo/heuristics.py` after Dawn's 13-item play review:
  WindBot battle/summon policy, Sinister always returns, chain-under-
  removal via `current_chain`, no tribute-sets, ACT_PRIORITY ordering)
  produces real-looking games (Dawn: "an actual game now").
- Clone data v3: 1,600 script-v3 games → 680k samples (`data_clone3`) →
  v3c / v3ch (masked) at 90% val acc.
- Unified ladder (`fit_ladder.py`, goat-control mirrors,
  `results/unified_ladder_postfix.json`): **v3c-guided search 1700 >
  script v3 1642 > v3ch honest clone 1577 > mcts48 1544 > v3c clone
  1454 > random ≈ greedy ~1290.** Expert iteration reproduces post-fix,
  but the margin shrank: net-guided search beats script 7-5 (was 10-1-1
  in the deterministic pre-fix game). The honest (masked) clone is the
  *stronger* raw policy — ties omniscient script 6-6 and beats plain
  mcts48 5-3 with no search.
- First deck matrix (script pilots both sides, 50 games/pairing,
  `results/deck_matrix_script.json`): goat control 1690 dominates
  (43-7 chaos turbo, 38-12 warrior, 40-10 panda burn); warrior 43-7
  over panda burn; panda 29-21 over chaos. Caveat: script priorities are
  tuned for goat-control staples, so other decks are piloted below par.
- Round-2 status: 360 v3c-guided selfplay games (32 sims) → 112k samples
  (`data_search3`). Nets trained on that alone (v2s), mixed (v2m), or
  fine-tuned from v3c (`train.py --init`, v2f) all FAIL to beat v3ch as
  raw policies — search-data volume is the bottleneck, which is the case
  for the vast.ai scale-up (roadmap 6). A 900-game batch is generating;
  v2f-guided vs v3c-guided search eval pending.
- Artifact (ladder + deck matrix + replay theater, rebuilt by
  `viewer/build_goat_lab.py`):
  https://claude.ai/code/artifact/c4fc3f37-d255-4eda-a721-03a75cd5ff93

Eval-function upgrades (facedown discount, card-advantage, deck-thinning
value) remain the likely next lever: plain mcts48 sits 100 Elo below
script, and leaf eval is its binding constraint.

## Search v2: process snapshots + Gumbel (2026-09-02)

Ported from the tactics_arena project after a side-by-side review. The
key finding first: in the legacy search (`ygo/mcts.py`) 29 of 48 sims at a
turn-12 position rebuilt the duel from the start, because a parked engine
is consumed when a sim advances it, so every sibling expansion had to
replay. Replay cost is linear in game length (3 ms at turn 1, 22 ms by
turn 40) and was ~83% of search time. Fix:

- **`ygo/procduel.py`**: snapshots by `os.fork()`. A child process holds a
  live duel copy (C++ core + Lua VM, copy-on-write) and executes commands
  over a socketpair; clones are forks of forks, and each new clone connects
  back to a per-process unix listener and announces a token (SCM_RIGHTS
  fd passing was tried first and on macOS silently mis-wired ~0.7% of
  clones under load). A clone costs ~1 ms regardless of game length, and
  the child's continuation is byte-identical to a replay fork (verified).
  Children never touch torch; they only run the engine.
- **`ygo/search.py`**: Gumbel AlphaZero (Danihelka 2022) over those
  snapshots. Root: Gumbel-top-m + sequential halving, pick by
  g + logit + sigma(Q). Non-root: the deterministic completed-Q rule
  (unvisited actions complete Q with the node mean, which fixes PUCT's
  Q=0 first-play problem at 32-48 sims); nodes without priors fall back
  to UCT. Policy target = `improved_policy()` = softmax(logits +
  sigma(completed Q)) over all root actions, not visit counts. Net leaves
  within one halving round are evaluated as one batch (candidates own
  disjoint subtrees, so no virtual loss). Tree reused across decisions.
  Every expanded node keeps its snapshot (LRU-capped, `max_parked`).
- Arena specs: `gN` plain, `gsN` scripted-expert priors, `gnN:path` net
  priors; `eN` suffix picks the eval version. `bench_search.py` times
  legacy vs new at fixed positions (48 sims: legacy 190 -> 436 ms as the
  game lengthens, new ~95 ms flat).

Two Linux-box findings that matter for throughput (`ygo/procduel.py`):
a process with torch loaded (~400 MB) forks in ~10 ms versus ~1 ms for a
bare engine process, so every engine child now descends from a torch-free
`DuelProc.factory()` created before torch is imported (self-play games
live in such a child as a `ProcGame`; arena games are mirrored into one by
replaying the response log once per search); and parent/child socket
handoffs across cores cost ~4 ms each on a 32-thread box, so every
worker pins itself and its children to one CPU (`pin_to_cpu`: 48-sim
search 335 ms unpinned -> 86 ms pinned).

Running on vast.ai (`cloud/`): `setup_vast.sh` builds the core on the
box, `rsync_exclude.txt` keeps data out of the sync, `box_start.sh` runs
the anchor matches and then `run_forever.sh runs/r1 ...`, which restarts
`loop.py` on any exit (`touch runs/r1/STOP` to stop). `pull_run.sh <host>
<port> r1` mirrors the run's light files locally and rebuilds
`runs/r1/dashboard.html` (`viewer/build_dashboard.py`); the same page
served from the run directory with `python -m http.server` polls
`metrics.jsonl` live. Workers pin to CPUs in index order, so on a P+E-core
box the first 16 workers land on the fast cores.

Speedup work (2026-09-03): `ygo/evalserver.py` is a batched GPU net
server (one reader thread per client, one batcher, uniform-logit fallback
on any forward failure, readiness by connect); `loop.py --eval-server`
serves the newest net to self-play and the anchor match, and workers
using `--model remote:<sock>` never import torch. In the engine child,
the board is now parsed once per step (was twice), and a clone performs
its first step before connecting back, saving a round trip per
simulation. Measured on the box per simulation: engine 0.12 ms, board
parse + candidates + features 0.37 ms, parent-side tree logic 0.15 ms;
the rest is process handoff. `cloud/sweep_workers.sh` measures games/min
across worker counts with and without the server.

**The value head was the problem (2026-09-03).** Isolation matches with
the search-corpus net, 60 games each vs the scripted agent: net policy +
heuristic leaf value (`gy48`) 37-23-0, +83 Elo; script policy + net leaf
value (`gv48`) 10-43-7, -215 Elo. So every net-guided search since the
first ladder was being sunk by the residual value head, while the policy
head was already a better prior than the script. The head is trained only
on positions that were actually played and is miscalibrated on the
off-policy leaf positions search visits, where the material heuristic is
robust. `selfplay.py --leaf-value heur` is now the default and the loop's
anchors use `gy`. Runs r1-r4 (clone corpus, search corpus, expert
iteration) were all flat at about -150 for this reason; r5 restarts net
self-play with heuristic leaves.

**Native engine child (2026-09-04).** `deps/duelserver.cpp` (built by
`deps/build_duelserver.sh`) replaces the Python engine child for
net-guided search: a 120 KB C++ process holding one duel that answers the
same commands (create/replay, step, candidates, fingerprint, heuristic,
features, clone-by-fork with connect-back). `ygo/native.py` is the client;
`deps/test_native.py` is the differential test against the Python
implementation (2,047 positions over 8 scripted games, byte-identical
requests, candidates, features and outcomes). The scripted expert stays
in Python, so script-prior searches and `--teacher script` self-play keep
the Python child; `search.py` picks the native factory whenever the priors
do not need the expert. `selfplay.py`/`matches.py --engine {native,python}`
(native by default). Measured: a 48-sim search 2.2x faster than the Python
child on the Mac; native clone 0.8 ms pinned on the Xeon box.

**Replay theater** (`replay_record.py`, `viewer/build_replays.py`,
`viewer/replay_template.html`): records a game between any two arena
agents with the board before every decision and, for search agents, the
root analysis (each candidate in words with prior, visits, value and
improved-policy probability, the chosen one, simulations and wall time).
The page shows real card art (YGOPRODeck small images, cached in
`viewer/card_cache/`, embedded for the cards that appear), an omniscient
toggle, a timeline of heuristic vs search value with simulation bars and
contested-decision markers, and jump keys (next turn, next contested
decision). `bash viewer/make_replays.sh <host> <port> <run>` records three
games with a run's newest net and rebuilds `replays/theater.html`.

**Decision-space and eval fixes from watching replays (2026-09-04).**
Dawn spotted the net flipping 0/0 Scapegoat tokens to attack; the replay
analysis showed every reposition and "end turn" scoring within 0.005 of
each other, because the material heuristic used max(ATK, DEF) regardless
of position and the punishment is a turn away. Heuristic v3 (Python and
native, differentially tested) values the stat the position uses and
charges half the battle damage the opponent could deal next turn to
attack-position monsters weaker than their best attacker (or directly
when the field is empty). Chain prompts were 3 of every 4 decisions; the
chain gate (`ygo/duel.py candidate_responses` with a duel, mirrored in
the native child) offers only "pass" unless the window is forced, a chain
is already on the stack, or the timing is a summon, attack declaration,
end phase or main-phase end; zone choice collapses to the first free zone;
and the search budget scales with candidate count (16 per candidate, min
8). On the same seeded goat mirror: searched decisions 273 -> 76, chain
windows 127 -> 8, simulations 13.1k -> 3.3k, think time 37 s -> 9 s, and
the game turned from a 40-turn loss into a 17-turn win. `YGO_CHAIN_GATE=0`
and `YGO_SIMS_PER_CAND=1000` restore the old behaviour for A/Bs; `eN`
agent-spec suffix and `--eval-version` pick the heuristic.
- **No unselect (2026-09-04).** Select/unselect prompts (e.g. Black Luster Soldier's banish cost) offer only selectable cards plus Finish; the unselect entries are dropped in both children. Offering them let the search toggle a card on and off until the decision cap (seen in a quiescent self-play game, seed 42: the whole turn spent toggling Blade Knight, scored as a draw). Unselect is kept only when nothing is selectable and Finish is not allowed.
- **Seeing deeper (2026-09-04).** Every candidate in a recording carries its principal variation (`pv`: the most-visited line below it, with the value at each ply, in the root actor's view) and the leaf it ends at; the theater shows it under each row. Recordings also carry a replay key (`replay`, `responses`, per-step `nresp`), so `inspect_position.py <replay> --step N --sims 800 --expand 2` rebuilds any position on the Python engine and re-searches it with a real budget (it lifts the 16-sims-per-candidate cap via `YGO_SIMS_PER_CAND`). Select prompts are titled with the core's hint ("to discard", "to destroy", attack target) and card labels carry owner and zone. Native child: `NEXT` is idempotent (REPLAY already sits at the pending request; a second process call answered it with a stale buffer and skipped one prompt).
- **Interchangeable candidates merge (2026-09-04, Dawn: the net "considers moving each goat separately").** Both children key every candidate by what it does — canonical card (alias or code, so the four Sheep Tokens and errata copies are one card), owner, zone type, position, effect — with the zone index dropped, and keep the first of each key (`ygo.duel.candidate_signature`/`dedupe_candidates`, `cand_key` in the native child). Repositioning keys on the card's current position. `YGO_DEDUP=0` disables. Also dropped: **setting normal spells** (`YGO_SET_SPELLS=1` restores). Ordering transpositions (playing A then B vs B then A) are not merged; that needs a transposition table in the tree.
- **Forced prompts are free (2026-09-05).** A clone-step in either child now runs on through every one-candidate prompt (gated chain windows, the single free zone, a lone target) before the node is built, reporting the responses it played (`obs["auto"]`); tree reuse walks past each child's forced run and checks the game answered them the same way, and a forced prompt reached inside a reused run is answered without a search while the tree is kept. `YGO_AUTO_STEP=0` disables. Effect at 48 sims: the tree spans a whole turn (attack, second attack, main 2, end turn) instead of ~12 plies of chain windows; the BLS chain decision of seed 41 flips to the attack line. Elo, same net (r7 gen 25), same seeds, 100 games vs script: new search +323 [235, 449] vs old search +191 [115, 275]. Sampled candidates are sorted before merging so both children keep the same representative. `deps/test_native.py` now also checks clone-step parity (forced run + landing prompt) per candidate.
- **Native tree (2026-09-05, `YGO_NATIVE_SEARCH=1`).** The Gumbel tree ported into the engine child (`C_ADVANCE`/`C_SEARCH`/`C_EVAL` in duelserver.cpp, `NativeSearch` in ygo/search.py): the child holds the root, expands a node by fork + replay of the edge responses from the root + observe (quiescence in place, no second fork), asks Python for net evaluations one batch at a time, and returns the tree, which Python rebuilds as Node objects. Reproduces the Python tree's visit counts in net mode. It is NOT faster: on both macOS and Linux a simulation costs the same ~0.8-1.3 ms either way, because the cost is the process fork per expansion, not the tree code. Kept as an option; default off. **Transposition table (2026-09-05, native tree only, `YGO_TRANSPOSE=0` disables):** a fresh child whose state fingerprint already exists in the tree (same player and candidates, not on the current path) links to the existing node instead of a duplicate, so different move orders share one subtree; forced prompts are stored per edge since the run to a shared node differs by parent. Measured with net priors: 0-5 merges at 48 sims, 3-17 at 128 (2-13% of nodes), most in main phases with several set/summon choices. The discovering fork is never saved (the state is only known after the step).
- **Simulation ladder (2026-09-05, r7 gen 25 net, eval v6, prior floor 0.1, per-candidate cap lifted, 100 games vs script, same seeds):** net prior 16 sims +301, 32 +288, 64 +354, 128 +478, 256 +676 (98-2); script prior 16 +225, 64 +494; raw policy -131. Strength keeps rising steeply with the budget, so self-play moved to 128 sims (`--sims 128`, `YGO_SIMS_PER_CAND=64`) at gen 32 of r9. Raw-policy ladder of r9: gen 0 -131, gen 8 -156, gen 17 -60. Worker sweep on the big box: 20 workers 23.7 games/min, 40 45.3, 80 61.5 (hyperthreading, no kernel serialization). Eval v6 vs v5 head-to-head +28 [-35, +92].

Self-play / training ports (all from tactics_arena's playbook):

- `selfplay.py` (old one is `selfplay_legacy.py`): improved-policy
  targets, `root_q` (the search's own root value, a low-variance value
  target in a luck-heavy game), playout cap randomization `--pcap
  FRAC,DIV` (only FRAC of decisions get full sims and a policy target;
  ~3x cheaper games), win/draw/loss + final-LP-margin aux targets, shards
  flushed every `--flush-games` games (a killed worker no longer loses
  everything), `games.jsonl` per game.
- `train.py`: `--data` takes a comma list of dirs (replay window: clone
  corpus + last generations), `--pol-sharpen`, `--q-mix`, `--value-weight`
  default 4 (policy CE starves the value head through the shared trunk at
  1:1), training-only aux heads (`--aux-weight`; never exported, agents
  unchanged), policy loss normalized by rows that carry a target. Legacy
  shards load with defaults.
- `matches.py`: sharded head-to-head with sides alternating, LP and card
  margins (do not saturate; informative on draws), bootstrap 95% Elo
  interval. A 12-game result is +/-120 Elo: never act on one.
- `gamelab/elo_fit.py` (Bradley-Terry with bootstrap error bars, soft
  anchor) and `gamelab/nash.py` (mixed Nash over a deck round robin).
  Game-agnostic; copied rather than shared with tactics_arena on purpose.
- `loop.py`: self-play -> train -> anchor match, resumable after the
  newest finished generation, latest-net self-play, no gate by default
  (measure with 60+ sharded games instead), replay window + warm start
  at low lr (the two changes that made RL climb in tactics_arena).

## License note

ygopro-core is AGPL-3.0 — fine for research; if we ever host a public
bot/service, the service code linking the core must be AGPL too.

## DuelingBook replays as training data (2026-09-06)

`dbook/reconstruct.py` replays a DuelingBook goat match inside the engine
and writes shards in the trainer's format (`data_dbook/<match>.npz` plus
`games.jsonl` with a replay key per game, so `inspect_position.py` and the
theater can rebuild any position). DuelingBook is a manual simulator, so a
replay is a list of UI clicks with private logs that reveal every draw and
set card for both players; the driver registers each deck in the logged
draw order (opening hand, draws, mills on top; searched cards underneath;
inert filler below that), runs the duel under `DUEL_PSEUDO_SHUFFLE`, and at
every engine prompt matches the acting player's next logged command
(summon X, attack Y with Z, chain W, discard V, enter the battle phase) to
a candidate. Logged results (cards moving, LP changing, Type declarations)
answer the engine's follow-up prompts and never block anyone. Engine LP and
hand sizes are checked against the log; a game that stops matching is
truncated at its last verified prompt (rules mistakes by the players and
unlogged actions do happen). Samples are one-hot policy targets on the
human's move over the search's own candidate list (`candidate_responses`
with the chain gate and dedupe), with outcome labels from the concession.

Core patch (`deps/ygopro-core-pseudo-shuffle.patch`, applied by
`build_core.sh`): under the pseudo-shuffle flag a card shuffled into the
deck (Trap Dustshoot's return) sinks to the bottom instead of sitting on
top, and a later redraw of it is served by a second copy in the registered
order. Nothing else uses the flag yet.

First run on the 4 matches on disk (12 games): 8 games replay to the end,
567 of 654 logged commands matched, 768 decisions (353 main-phase, 196
chain windows, 111 battle, 65 card selections). The stored replay keys
rebuild every game to the recorded life points. Remaining stops: one
Solemn Judgment played on a Metamorphosis summon (illegal), one
Metamorphosis tributing a face-down monster (the script wants a level),
and two deep-game deck mismatches after Cyber Jar. Game 1 of a match has
no "Pick first" entry, so its opening hands are known only as played
(filler pads the rest); the `game1` flag in `games.jsonl` marks those.

`dbook/agreement.py` measures top-1 agreement of a net with the human
moves. On these 768 decisions (chance 0.33): v3c 0.55, sl_gs48_mix 0.54,
v3ch 0.53; chain windows ~0.78, battle ~0.65, main phase 0.38-0.44.
Human data at scale: the Format Library indexes 793 goat tournament
replays (`dbook/receiver.py` captures one per click, `dbook/collect.py`
pages through them in a real browser), roughly 2,300 games and 100k+
decisions if all captured, which is a human-play prior and a benchmark
rather than a replacement for self-play.

## Playing against the bots, and against Claude (2026-09-07)

`play_server.py` serves a browser table on localhost:

    .venv/bin/python play_server.py            # open http://localhost:8787
    .venv/bin/python play_server.py --opponent claude --deck chaos_turbo --second

The page's setup bar picks your deck, the opponent's deck, the opponent
(any `arena.py` spec: `script`, `gs48e6`, `gy48e6:runs/r7/models/gen25.pt`,
`gy128e6:...`, `claude`, `claude:claude-sonnet-5:high`), who goes first
and an optional seed. The view is honest: your hand, both boards with the
opponent's set cards face-down, both graveyards and banished piles, and a
log that never names the opponent's draws (`Narrator.line(e, viewer=)`).
The board is the Replay Theater's (felt, card art, rotated defense cards,
fanned piles that spread on hover, cards flying between zones, light and
dark themes); card art is served at `/img/<id>.jpg` from
`viewer/card_cache/` and fetched from the YGOPRODeck CDN on a miss (the
goat-entries alias gives the real printing's id). Hover a card for its
picture and printed text (`CardDatabase.text/summary/string`, read from
the cdb `texts` table; effect-description ids `code*16+n` now label
activations, chain links and yes/no prompts); each option carries a
thumbnail of its card (`describe.option_card`). Each decision lists
your legal options as buttons (number keys 1-9 work); zone choices are
collapsed to the first free zone. The bot moves in a background thread
and the page polls while it thinks, so a slow opponent does not hang the
request. Bot failures fall back to a random legal move with a warning in
the log rather than ending the game.

`ygo/llmagent.py` is Claude as a duelist (`ClaudeAgent`, arena spec
`claude[:model[:effort]]`); see the next section. `say` is table talk
shown in the play log.

## Claude vs Claude, cross-format (2026-12-05)

The nets are weak; Claude is not. `llm_duel.py` seats a `ClaudeAgent` on
each side and records the game for a replay page.

    .venv/bin/python llm_duel.py --deck0 chaos_turbo --deck1 teledad \
        --p0 fable:low --p1 fable:low --seed 1 \
        --out replays/llm/chaos_vs_teledad_fable_low_s1.json
    .venv/bin/python viewer/build_replays.py --template llm --gz \
        --out replays/llm/theater.html replays/llm/*.json

- **Player** (`ygo/llmagent.py`): one stateless model call per real
  decision. The system prompt holds the table rules, both archetype names
  and the player's own list with printed text (cached). Each message is
  the honest view from that seat: hand, fields with the opponent's set
  cards hidden, graveyards, own Extra Deck, the last 70 lines of the
  public log, the last six own actions, and a private note the model
  rewrites every decision (its only memory). The answer is JSON
  `{choice, why, say, note}`. Forced prompts never reach a model. Card
  selections are enumerated in full (`llm_options`), not sampled.
- **Backend**: `claude -p` with the system prompt replaced and all tools
  off (no API key on this machine; it rides the Claude Code login), or
  the anthropic SDK when `ANTHROPIC_API_KEY` is set. `--json-schema` is
  deliberately not used on the CLI: it costs a second model turn.
- **Cross-format** (`ygo/pool.py`): `CardPool` loads any ydk and swaps in
  "(Pre-Errata)" database entries where they exist; goat lists keep the
  goat pool's ids. Both sides play under the goat duel mode, i.e. the
  2002-2011 rules (first-turn draw, ignition priority). Synchros work
  (40 random-agent Chaos Turbo vs TeleDAD games ran clean). Xyz-era decks
  would need a decision about which rule set the table uses.
- **Decks**: registry in `ygo/pool.py` `DECKS`. New lists come from the
  Format Library API (`/api/formats` for ids, `/api/decks?filter=formatId:eq:N`,
  `/api/decks/{id}` has the ydk); TeleDAD is Jerry Wang's SJC Houston 2009
  winner (deck 3496).
- **Viewer** (`viewer/llm_template.html`): the replay theater with the
  search table swapped for the model's options, its one-line reason,
  table talk, private note and the exact prompt it saw; a life-point
  timeline with output tokens per decision; tokens and dollars per seat.

Known gaps: `AnnounceCard` prompts (declare a card name: Mind Crush,
Prohibition) are not answerable yet; the chain gate still auto-passes
windows outside the usual timings; a bounced face-down card's name is
withheld from the opponent but searched cards are always named.
