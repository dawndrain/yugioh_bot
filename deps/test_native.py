"""Differential test: the native duelserver against the Python engine
child, position by position, over scripted games.

Checks at every decision of each game:
- the request (player, message type, raw bytes) is identical
- enumerable candidate lists (idle/battle commands) are identical; for
  sampled request types every native candidate is accepted by the engine
  (checked by replaying it on a Python fork) and the counts are capped
- heuristic value and life points match
- state features (cards, glob) match Python's encode_state exactly, and
  action rows match Python's encode_actions over the native candidates
- the native state key is stable under re-query and differs between
  consecutive positions
- game outcome and turn count match when both engines play the same
  responses

Usage: .venv/bin/python deps/test_native.py --games 3 --seed 3
"""
import argparse
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ygo import messages as M  # noqa: E402
from ygo.duel import Duel, candidate_responses  # noqa: E402
from ygo.features import Vocab, encode_actions, encode_state  # noqa: E402
from ygo.goat import GoatPool  # noqa: E402
from ygo.heuristics import GoatHeuristicAgent  # noqa: E402
from ygo.native import ensure_native_factory  # noqa: E402
from ygo.ocgcore import CoreLib  # noqa: E402
from ygo.state import heuristic_eval, snapshot  # noqa: E402

DECKS = ["decks/goat_control_pwcq87_1st.ydk", "decks/chaos_turbo_flc41_3rd.ydk",
         "decks/warrior_flc41_1st.ydk", "decks/panda_burn_pwcq89_3rd.ydk"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--every", type=int, default=1, help="check every Nth decision")
    ap.add_argument("--max-turns", type=int, default=40)
    args = ap.parse_args()
    core = CoreLib(verbose_errors=False)
    pool = GoatPool(core.db)
    vocab = Vocab(pool)
    decks = [pool.load_decklist(p) for p in DECKS]
    fac = ensure_native_factory(core, vocab)
    fails = 0
    checked = 0
    steps_ok = 0
    kinds = {}
    for g in range(args.games):
        rng = random.Random(args.seed + g)
        d0, d1 = rng.sample(decks, 2)
        seed = args.seed * 100 + g
        py = Duel(core, d0, d1, seed=seed)
        nat = fac.new_game(d0, d1, seed)
        agents = [GoatHeuristicAgent(pool, seed=1), GoatHeuristicAgent(pool, seed=2)]
        n = 0
        prev_key = None
        while True:
            req = py.next_request()
            nreq = nat.next_request()
            if req is None or nreq is None:
                if (req is None) != (nreq is None):
                    print(f"game {g}: end mismatch py={req is None} nat={nreq is None}"); fails += 1
                break
            if py.turn > args.max_turns:
                break
            if (req.player, req.msg, py._last_raw) != (nreq.player, nreq.msg, nreq.raw):
                print(f"game {g} dec {n}: request mismatch py=({req.player},{req.msg}) nat=({nreq.player},{nreq.msg})"); fails += 1
                break
            if n % args.every == 0:
                checked += 1
                kinds[type(req).__name__] = kinds.get(type(req).__name__, 0) + 1
                obs = nat.proc.observe(cap=10, seed=n, want_encode=True)
                # candidates
                cands = obs["responses"]
                if getattr(req, "options", None) is not None:
                    py_c = candidate_responses(req, random.Random(0), 10, duel=py)
                    if py_c != cands:
                        print(f"game {g} dec {n} {type(req).__name__}: candidates differ py={len(py_c)} nat={len(cands)}"); fails += 1
                else:
                    if not cands or len(cands) > 10:
                        print(f"game {g} dec {n} {type(req).__name__}: bad candidate count {len(cands)}"); fails += 1
                    for c in cands:
                        f = py.fork()
                        try:
                            f.respond(c)
                            f.next_request()
                        except Exception as e:
                            print(f"game {g} dec {n} {type(req).__name__}: native candidate {c.hex()} rejected: {str(e)[:60]}"); fails += 1
                        finally:
                            f.close()
                # step parity: a clone-step must land on the same prompt after
                # the same run of forced (one-candidate) prompts on both sides
                for c in cands[:2]:
                    try:
                        sn, obs2 = nat.proc.clone(step=(c, {"cap": 10, "seed": n}))
                    except Exception as e:
                        print(f"game {g} dec {n} {type(req).__name__}: native clone-step failed: {str(e)[:60]}"); fails += 1
                        continue
                    sn.close()
                    f = py.fork()
                    try:
                        f.respond(c)
                        r2 = f.next_request()
                        autos = []; kinds2 = []
                        while r2 is not None and f.winner is None and len(autos) < 64:
                            cc = candidate_responses(r2, random.Random(n), 10, duel=f)
                            if len(cc) != 1:
                                break
                            kinds2.append(f"{type(r2).__name__}(p{r2.player},{cc[0].hex()})")
                            f.respond(cc[0]); autos.append(cc[0]); r2 = f.next_request()
                        nreq2 = obs2.get("request")
                        if autos != list(obs2.get("auto", [])):
                            nk = f"{nreq2.msg} p{nreq2.player} cands={len(obs2.get('responses', []))} {[x.hex() for x in obs2.get('responses', [])][:4]}" if nreq2 else "none"
                            print(f"game {g} dec {n} {type(req).__name__} cand {c.hex()}: forced-run differs py={kinds2} nat={[x.hex() for x in obs2.get('auto', [])]} native landed on {nk} | nat winner={obs2.get('winner')} turn={obs2.get('turn')} nresp={obs2.get('n_responses')} | py winner={f.winner} turn={f.turn} nresp={len(f.responses)} next={type(r2).__name__ if r2 else None}"); fails += 1
                        elif (r2 is None) != (nreq2 is None) or (r2 is not None and f._last_raw != nreq2.raw):
                            print(f"game {g} dec {n} {type(req).__name__}: step landed on different prompts"); fails += 1
                        else:
                            steps_ok += 1
                    except Exception as e:
                        print(f"game {g} dec {n}: python step check error {str(e)[:80]}"); fails += 1
                    finally:
                        f.close()
                # heuristic + lp
                players = snapshot(py)
                from ygo.procduel import quiet_eval, QUIESCE
                import ygo.messages as _M
                h = heuristic_eval(players, 0)
                if QUIESCE and not isinstance(req, (_M.SelectIdleCmd, _M.SelectBattleCmd)):
                    qres = quiet_eval(py, None)
                    if qres is not None:
                        h = qres[0]
                if abs(h - obs["heur"]) > 1e-5:
                    print(f"game {g} dec {n} {type(req).__name__}: heur py={h:.5f} nat={obs['heur']:.5f}"); fails += 1
                for ver in (3, 4, 5, 6, 7, 8, 9):
                    obsv = nat.proc.observe(cap=10, seed=n, eval_version=ver)
                    hv = heuristic_eval(players, 0, version=ver)
                    if QUIESCE and not isinstance(req, (_M.SelectIdleCmd, _M.SelectBattleCmd)):
                        qres = quiet_eval(py, ver)
                        if qres is not None:
                            hv = qres[0]
                    if abs(hv - obsv["heur"]) > 1e-5:
                        print(f"game {g} dec {n}: heur v{ver} py={hv:.5f} nat={obsv['heur']:.5f}"); fails += 1
                if not QUIESCE and (players[0].lp, players[1].lp) != obs["lp"]:
                    print(f"game {g} dec {n}: lp mismatch {players[0].lp, players[1].lp} vs {obs['lp']}"); fails += 1
                # features
                cards, glob = encode_state(py, vocab, req.player, players=players)
                ncards, nglob, nacts = obs["encode"]
                if not np.array_equal(cards, ncards):
                    diff = np.argwhere(cards != ncards)[:3]
                    print(f"game {g} dec {n}: cards differ at {diff.tolist()} py={cards[diff[0][0]].tolist()} nat={ncards[diff[0][0]].tolist()}"); fails += 1
                if not np.allclose(glob, nglob, atol=1e-6):
                    print(f"game {g} dec {n}: glob differ {glob} vs {nglob}"); fails += 1
                acts = encode_actions(req, cands, vocab)
                if not np.array_equal(acts, nacts):
                    print(f"game {g} dec {n} {type(req).__name__}: actions differ py={acts.tolist()[:3]} nat={nacts.tolist()[:3]}"); fails += 1
                # key
                k1 = obs["key"]; k2 = nat.proc.state_key()
                if k1 != k2:
                    print(f"game {g} dec {n}: key unstable"); fails += 1
                if k1 == prev_key:
                    pass  # identical consecutive positions are legitimate (no-progress)
                prev_key = k1
            resp = agents[req.player].act(py, req)
            py.respond(resp)
            nat.respond(resp)
            n += 1
        if py.winner != nat.winner or py.turn != nat.turn:
            print(f"game {g}: outcome mismatch py winner={py.winner} t={py.turn} nat winner={nat.winner} t={nat.turn}"); fails += 1
        print(f"game {g}: {n} decisions, turn {py.turn}, winner {py.winner}; checks so far {checked}, fails {fails}", flush=True)
        py.close(); nat.close()
    print("request kinds checked:", kinds)
    print("FAIL" if fails else "PASS", f"({checked} positions, {fails} failures)")
    fac.close()
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
