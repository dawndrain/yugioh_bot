"""Do the pilots repeat known misplays? A small regression eval.

Each case in evals/misplays.json names a recorded game, a step just before
a play a human flagged as a clear mistake, and a pattern that recognises
the mistake. The eval replays the recording up to that step, seats fresh
Claude players (the one under test inherits the note it had written by
then), and plays on: one decision, or to the end of the turn. A run fails
if the seat under test makes a choice matching the pattern.

  .venv/bin/python llm/misplay_eval.py --specs fable:low,fable:high,fable:max --n 3

A fresh player starts from a full view of the board and the recent log,
not from the original conversation, so this measures the decision, not
the exact context the mistake was made in.
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_case(job):
    case, spec, rep = job["case"], job["spec"], job["rep"]
    import ygo.duel as duel_mod
    from llm_duel import parse_spec
    from ygo.describe import describe
    from ygo.duel import Duel
    from ygo.llmagent import ClaudeAgent, clean
    from ygo.ocgcore import CoreLib
    from ygo.pool import DECKS
    duel_mod.SET_SPELLS = True
    with open(os.path.join(ROOT, case["file"])) as f:
        rec = json.load(f)
    seat = rec["decks"].index(case["deck"])
    core = CoreLib(verbose_errors=False)
    r = rec["replay"]
    duel = Duel(core, tuple(map(list, r["decks"][0])), tuple(map(list, r["decks"][1])),
                _seed4=r["seed4"])
    for h in rec["responses"][:case["step"]]:
        duel.next_request()
        duel.respond(bytes.fromhex(h))
    notes = [s["llm"]["note"] for s in rec["steps"][:case["step"]]
             if s.get("llm") and s["player"] == seat and s["llm"].get("note")]
    agents = []
    for i in (0, 1):
        model, effort, style, memory = parse_spec(spec if i == seat else job["opp"])
        a = ClaudeAgent(model=model, effort=effort, style=style, memory=memory,
                        seed=1000 * rep + i, deck_name=DECKS[rec["decks"][i]][1],
                        opp_deck_name=DECKS[rec["decks"][1 - i]][1])
        if not job.get("rulings"):
            a.rulings = None  # measure the pilot, not the crib sheet
        agents.append(a)
    agents[seat].note = notes[-1] if notes else ""
    turn0, chosen, use, why = None, [], {}, []
    try:
        for _ in range(120):
            req = duel.next_request()
            if req is None:
                break
            if turn0 is None:
                turn0 = duel.turn
            if duel.turn != turn0:
                break
            ag = agents[req.player]
            resp = ag.act(duel, req)
            if req.player == seat and ag.last is not None:
                chosen.append(clean(describe(req, resp, ag.db)))
                why.append(ag.last["why"])
                if case["until"] == "decision":
                    break
            duel.respond(resp)
    finally:
        for a in agents:
            a.close()
        u = agents[seat].usage
        duel.close()
    bad = [c for c in chosen if re.search(case["bad"], c)]
    return dict(id=case["id"], spec=spec, rep=rep, failed=bool(bad),
                rulings=bool(job.get("rulings")),
                chosen=chosen, why=why[:1] if case["until"] == "decision" else why[:3],
                calls=u["calls"], output=u["output"], thinking=u.get("thinking", 0),
                cost=round(u.get("cost_usd", 0), 3), errors=u["errors"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", default="fable:low,fable:high,fable:max")
    ap.add_argument("--opp", default="fable:low", help="pilot of the other seat")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--cases", default=None, help="comma-separated ids")
    ap.add_argument("--rulings", action="store_true",
                    help="show pilots decks/notes/_rulings.txt (off by default)")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default="results/misplay_eval.json")
    args = ap.parse_args()
    with open(os.path.join(ROOT, "evals", "misplays.json")) as f:
        cases = json.load(f)
    if args.cases:
        cases = [c for c in cases if c["id"] in args.cases.split(",")]
    jobs = [dict(case=c, spec=s, rep=k, opp=args.opp, rulings=args.rulings)
            for c in cases for s in args.specs.split(",") for k in range(args.n)]
    results = []
    with ProcessPoolExecutor(args.jobs) as ex:
        for f in as_completed([ex.submit(run_case, j) for j in jobs]):
            try:
                r = f.result()
            except Exception as e:
                print("ERROR", repr(e)[:200], flush=True)
                continue
            results.append(r)
            print(f"{r['id']:26} {r['spec']:12} #{r['rep']} "
                  f"{'MISPLAY' if r['failed'] else 'ok     '} "
                  f"{r['thinking'] // max(1, r['calls']):5d} think/call ${r['cost']:.2f}  "
                  f"{' > '.join(r['chosen'][:4])[:110]}", flush=True)
            with open(os.path.join(ROOT, args.out), "w") as fh:
                json.dump(results, fh, indent=1)
    print("\nmisplays / runs")
    specs = args.specs.split(",")
    print(f"{'case':26} " + " ".join(f"{s:>12}" for s in specs))
    for c in cases:
        row = []
        for s in specs:
            rs = [r for r in results if r["id"] == c["id"] and r["spec"] == s]
            row.append(f"{sum(r['failed'] for r in rs)}/{len(rs)}")
        print(f"{c['id']:26} " + " ".join(f"{x:>12}" for x in row))
    for s in specs:
        rs = [r for r in results if r["spec"] == s]
        if rs:
            print(f"{s}: {sum(r['failed'] for r in rs)}/{len(rs)} misplays, "
                  f"{sum(r['thinking'] for r in rs) // max(1, sum(r['calls'] for r in rs))} "
                  f"thinking tokens per decision, ${sum(r['cost'] for r in rs):.2f}")


if __name__ == "__main__":
    main()
