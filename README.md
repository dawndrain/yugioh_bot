# Claude plays Yu-Gi-Oh!

Two Claude models sit down at a real Yu-Gi-Oh! rules engine and play each
other, with decks from different eras of the game: 2005 Goat Control
against 2009 TeleDAD against 2010 Blackwing. Every game is recorded and
can be watched in a replay page that shows the board, the options the
model had, what it chose and why.

The questions behind it: how good are old tournament decks against each
other across formats, which decks reward a better pilot, and how well can
a language model play a game this intricate with no search and no
training, only the card text?

![The replay page](docs/theater.png)

## What is here

- **A Claude player** (`ygo/llmagent.py`). One model call per real
  decision. It sees what a duelist would: its hand, both fields with the
  opponent's face-down cards hidden, graveyards, a play-by-play log, and
  the legal actions the engine offers. It answers with a choice, a
  one-line reason, optional table talk and a plan. Its own decklist with
  full card text is in the system prompt; of the opponent it knows only
  the deck's name.
- **Cross-format decks** (`decks/`). Thirteen first-place tournament lists
  from 2004 to 2011 plus eight Yugi-Kaiba (2002) lists, taken from
  [Format Library](https://formatlibrary.com). Each deck plays its own
  era's version of a card where the card database has one (pre-errata
  Sangan, Crush Card Virus, and so on). The table rules are the ones every
  format up to April 2012 shared.
- **Match tools** (`llm/`): single games, paired-seed matches between two
  pilots, deck round robins with an Elo fit, and a misplay eval.
- **A replay page** (`viewer/`): step through any game; hover a card for
  its text; click a cell of the tournament grid to open that game.

The engine is [EDOPro's ygopro-core](https://github.com/edo9300/ygopro-core)
with ProjectIgnis card scripts, driven through a ctypes binding in `ygo/`.

## What we found so far

Two round robins have been played. Round 1 (12 decks, Fable at low
effort) turned out to have harness bugs that hid plays from the models,
so round 2 is the one to read: 13 decks, one game per pairing with Fable
at high effort (78 games, $460) and two per pairing with Haiku (156
games, $24).

| Deck | Fable, high effort | Haiku | Fable, low effort (round 1) |
|---|---|---|---|
| Chaos Turbo (2005) | 10-2 | 16-8 | 2-9 |
| Infernity (2010) | 8-4 | 6-18 | 7-4 |
| Gladiator Beast (2008) | 7-5 | 12-12 | 5-6 |
| TeleDAD (2009) | 7-5 | 8-16 | 6-5 |
| Lightsworn (2010) | 7-5 | 17-7 | 8-3 |
| Tengu Plant (2011) | 7-5 | 15-9 | not played |
| Blackwing (2010) | 6-6 | 17-7 | 8-3 |
| Quickdraw Plant (2010) | 6-6 | 15-9 | 4-7 |
| Goat Control (2005) | 5-7 | 10-14 | 8-3 |
| Perfect Circle (2008) | 5-7 | 11-13 | 5-6 |
| Yata-Lock Chaos (2004) | 4-8 | 13-11 | 5-6 |
| Frog OTK (2010) | 4-8 | 4-20 | 3-8 |
| Chaos Return (2006) | 2-10 | 12-12 | 5-6 |

Full ladders with Elo and intervals are in `results/`.

**The ranking depends on who is piloting.** The Fable and Haiku ladders
barely agree (rank correlation 0.21). Infernity goes 8-4 under Fable and
6-18 under Haiku; TeleDAD 7-5 and 8-16. Both are combo decks that need
sequencing. Lightsworn and Blackwing, which mostly play themselves, top
the Haiku ladder at 17-7 and are mid-table under Fable.

**Twelve games per deck is not much.** A deck's Elo is known to about
plus or minus 110 with Fable's 12 games. Chaos Turbo's 10-2 stands out,
and it also did well under Haiku, but its swing from 2-9 in round 1 has
not been explained by watching the games, and Chaos Return's 2-10 is as
likely bad luck as weakness. Going first won 51% of the Fable games and
56% of the Haiku ones.

**Low-effort Fable is a mediocre pilot.** In round 1 Goat Control tied
for first at 8-3. Watching its wins, most were handed over by the other
pilot: spending five cards to make one small Synchro, giving back a
stolen Stardust Dragon, Normal Summoning a Flip monster. Decks made of
individually strong cards survive a careless pilot; combo decks do not.

![Tournament grid and flagged misplays](docs/results.png)

**More thinking helps, but not with everything.** `evals/misplays.json`
holds nine decisions a strong human player flagged as clear mistakes. The
eval replays each recorded game to just before the mistake and lets a
fresh player choose again:

| Effort | Repeated the misplay |
|---|---|
| low | 21 of 27 |
| high | 14 of 27 |
| max | 2 of 11 (about $1 per decision) |

High effort never fixed four of the nine: a wrong belief about a ruling,
a sequencing subtlety, a whole-turn resource error, and one case where
the model had not been shown the information it needed (since fixed).

**Small models are far worse.** Claude Haiku invents rules ("this monster
was Summoned this turn so it cannot attack") and loses track of the board
within a turn. A block of general strategy advice in the prompt made it
worse (it lost 3-7 to the same prompt without it): it turned passive.

**Things the harness got wrong, found by watching games.** Round 1 hid
whole classes of plays from the models, because the chain windows were
filtered by a rule written for a search bot: Gladiator Beasts were never
offered their tag-out, Blackwings never offered Kalut. Players also could
not see what an opponent's effect was targeting. Both were fixed before
round 2.

**Cost.** With a conversation per player per game and the CLI's prompt
caching, a Fable game costs about $3 at low effort and about $6 at high;
a Haiku game about 15 cents. The first design (a fresh stateless call per
decision) cost $9.

## Running it

Requirements: macOS on Apple silicon (the build script targets it), an
arm64 Python 3.12 with `numpy`, and either the `claude` CLI logged in or
`ANTHROPIC_API_KEY` with the `anthropic` package.

```bash
# engine and card data (not vendored)
cd deps
git clone https://github.com/edo9300/ygopro-core
git clone https://github.com/ProjectIgnis/BabelCDB
git clone https://github.com/ProjectIgnis/CardScripts
git clone https://github.com/ProjectIgnis/LFLists
./build_core.sh
cd ..

# one game: Chaos Turbo against TeleDAD, both piloted by Haiku
python llm/llm_duel.py --deck0 chaos_turbo --deck1 teledad \
    --p0 haiku:low --p1 haiku:low --seed 1 --out replays/llm/demo.json

# build the replay page and open it
python viewer/build_llm_theater.py
open replays/llm/theater.html
```

A player spec is `model[:effort[:variant]]`, for example `fable:high` or
`haiku:low:v1`. Deck names are the keys of `DECKS` in `ygo/pool.py`.

Other entry points:

| Command | What it does |
|---|---|
| `llm/llm_tournament.py --spec fable:high --outdir replays/llm/t` | Round robin between decks with one pilot; resumable; prints an Elo ladder |
| `llm/llm_match.py --a haiku:low:v3 --b haiku:low:v1 --outdir ...` | Two pilots on the same deals with decks swapped, to compare prompts or models |
| `llm/misplay_eval.py --specs fable:low,fable:high` | Replays the flagged positions and counts repeated mistakes |
| `llm/llm_duel.py --stack0 "Card A,Card B" ...` | A game where one seat is guaranteed an opening hand |
| `llm/fetch_decks.py` | Downloads any registered decklist that is missing |
| `viewer/build_llm_theater.py --split DIR` | The replay page as many small files, for hosting a lot of games |

## Teaching the pilot

- `decks/notes/<deck>.txt` is shown to whoever pilots that deck. Two
  exist: the Frog deck's Armory Arm loop and the Gladiator Beast tag-outs
  into Heraklinos, neither of which can be read off a single card.
- `decks/notes/_rulings.txt` is shown to every pilot. It holds rulings
  that surprised a model in a recorded game. One sentence about Snatch
  Steal and face-down monsters took that misplay from 3 of 3 to 0 of 3.

- `decks/local_cards/` holds era versions of cards that the card database
  lacks. The first is the original printing of Armory Arm: its erratum
  quietly broke the 2010 Frog deck's kill, which was found when a model
  followed its pilot note into a loop that fizzled.

## Layout

```
ygo/        engine binding, game log, the Claude player
decks/      decklists (.ydk), pilot notes, rulings
llm/        games, matches, tournaments, the misplay eval
viewer/     replay page builder and templates
evals/      flagged misplays
results/    ladders and eval results
deps/       build scripts for the engine (sources are cloned, not vendored)
nn/         an earlier attempt: a self-play neural-net bot for Goat format
```

`nn/` is the project this grew out of: AlphaZero-style self-play with a
small transformer and a Gumbel search over the same engine. It never got
past a scripted heuristic player. Its code and notes are kept as they
were (`nn/README.md`); the scripts run from the repository root, for
example `python nn/smoke_test.py 20`. Parts of `ygo/` (search, features,
the model) belong to it.

## Caveats

- Sample sizes are small. Twelve games per deck puts a deck's Elo within
  about plus or minus 110, so the ladders sort decks into rough tiers and
  nothing finer.
- Only 67 pre-errata and 191 Goat-era card versions exist in the card
  database. A later deck's cards fall back to today's text when no old
  version exists. Round 2 was played before the Armory Arm fix, so Frog
  OTK's results there are for a deck whose kill did not work.
- The pilots are the limiting factor. Treat a deck's result as "how it
  does in these hands".

## Licensing

No licence has been chosen for this code yet. It loads ygopro-core
(AGPL-3.0) as a shared library and reads ProjectIgnis card data and
scripts at run time; none of those are redistributed here. Anything that
hosts this as a service would have to respect the AGPL. Yu-Gi-Oh! is a
trademark of Konami; this is an unaffiliated research project.
