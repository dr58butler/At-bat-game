"""
simulate.py
Experiments + demo at-bats for the at-bat game.

EXPERIMENTS (exact calculations, no randomness), per pitcher:
  equilibrium            both players play the mixed-strategy equilibrium
  real mix               pitcher uses his actual 2026 mix AT EACH COUNT (from the raw
                         pitch data), batter guesses naively
  real mix, exploited    same pitcher behavior, batter BEST-RESPONDS at every count
  predictable            pitcher always aims his most-used pitch in the zone,
                         batter best-responds (how badly does predictability get punished?)
  tipping                batter sees the pitch before choosing (value of hidden information)
Saved to data/experiments.csv

DEMO: plays one at-bat pitch by pitch with a fixed random seed and saves the log
(count, both mixed strategies, pitch aimed/landed, batter's guess, result) to
data/demo_{pitcher}_seed{N}.csv for plots.py.

Usage:
    python src/simulate.py                               # experiments (70% command)
    python src/simulate.py --accuracy 1.0                # experiments, perfect command
    python src/simulate.py --demo misiorowski --seed 7   # one demo at-bat
    python src/simulate.py --find misiorowski            # list seeds with interesting at-bats
    python src/simulate.py --montecarlo 10000            # simulated check vs. exact rates
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from solver import (BATTER_ACTIONS, COUNTS, PROB_COLS, RUN_VALUES, RV_WALK, WOBA_SCALE,
                    apply_command, payoff_matrix, solve_pitcher)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
MIX_SHRINK = 20   # pseudo-pitches of the pitcher's overall mix added at each count
DEFAULT_ACCURACY = 0.7
FASTBALLS = {"FF", "SI", "FC"}
RESULTS = ["ball", "called_strike", "whiff", "foul", "out", "1B", "2B", "3B", "HR"]


# ----------------------------------------------------------------------------
# Exact PA rates for any JOINT strategy (needed when the batter's choice depends
# on the pitch, as in the tipping experiment)
# ----------------------------------------------------------------------------
def pa_joint(table, actions, joint, max_pitches=200) -> dict:
    """joint(b, s) -> matrix P[i, j] = prob(pitcher action i AND batter action j)."""
    rates = dict.fromkeys(["K", "BB", "out", "1B", "2B", "3B", "HR"], 0.0)
    mass, pitches = {(0, 0): 1.0}, 0.0
    for _ in range(max_pitches):
        new = {}
        for (b, s), m in mass.items():
            pitches += m
            P = joint(b, s)
            for i, (pt, loc) in enumerate(actions):
                for j, act in enumerate(BATTER_ACTIONS):
                    w = m * P[i, j]
                    if w < 1e-15:
                        continue
                    r = table.loc[(pt, loc, act)]
                    for k in ["out", "1B", "2B", "3B", "HR"]:
                        rates[k] += w * r[f"p_{k}"]
                    if b == 3:
                        rates["BB"] += w * r["p_ball"]
                    else:
                        new[(b + 1, s)] = new.get((b + 1, s), 0) + w * r["p_ball"]
                    strike = r["p_called_strike"] + r["p_whiff"]
                    if s == 2:
                        rates["K"] += w * strike
                        new[(b, s)] = new.get((b, s), 0) + w * r["p_foul"]
                    else:
                        new[(b, s + 1)] = new.get((b, s + 1), 0) + w * (strike + r["p_foul"])
        mass = new
        if sum(mass.values()) < 1e-12:
            break
    rv = RV_WALK * rates["BB"] + sum(RUN_VALUES[k] * rates[k] for k in RUN_VALUES)
    rates["woba"] = rv * WOBA_SCALE
    rates["pitches_per_pa"] = pitches
    return rates


# ----------------------------------------------------------------------------
# Backward induction for non-equilibrium scenarios
# ----------------------------------------------------------------------------
def _fixed_point(solve_count, b, s, tol=1e-10, max_iter=500):
    """Two-strike counts reference their own value (fouls); iterate to convergence."""
    V_self = 0.0
    for _ in range(max_iter):
        v, joint = solve_count(V_self)
        if abs(v - V_self) < tol:
            return v, joint
        V_self = v
    raise RuntimeError(f"No convergence at {b}-{s}")


def batter_best_response(table, actions, pitcher_mix):
    """Pitcher plays fixed mix x(b,s); batter picks the best action at every count."""
    V, joints = {}, {}
    for (b, s) in COUNTS:
        x = pitcher_mix(b, s)

        def solve_count(v_self):
            V[(b, s)] = v_self
            A = payoff_matrix(table, actions, V, b, s)
            payoffs = x @ A
            j = int(np.argmax(payoffs))
            y = np.eye(len(BATTER_ACTIONS))[j]
            return payoffs[j], np.outer(x, y)

        if s == 2:
            V[(b, s)], joints[(b, s)] = _fixed_point(solve_count, b, s)
        else:
            V[(b, s)], joints[(b, s)] = solve_count(0.0)
    return V, joints


def tipping(table, actions):
    """Batter sees the pitch first: for each pitch he picks his best action;
    the pitcher, knowing that, throws the pitch that minimizes the batter's best payoff."""
    V, joints = {}, {}
    for (b, s) in COUNTS:
        def solve_count(v_self):
            V[(b, s)] = v_self
            A = payoff_matrix(table, actions, V, b, s)
            best_j = A.argmax(axis=1)
            best_v = A.max(axis=1)
            i = int(np.argmin(best_v))
            P = np.zeros_like(A)
            P[i, best_j[i]] = 1.0
            return best_v[i], P

        if s == 2:
            V[(b, s)], joints[(b, s)] = _fixed_point(solve_count, b, s)
        else:
            V[(b, s)], joints[(b, s)] = solve_count(0.0)
    return V, joints


# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------
def real_mix_by_count(pitcher, actions) -> dict:
    """Pitcher's actual pitch-type x location mix at each count (vs. LHH),
    shrunk toward his overall mix where a count has few pitches."""
    from outcomes import PITCH_MAP
    df = pd.read_csv(RAW / f"{pitcher}_vs_lhh_2026.csv")
    df["pitch_type"] = df["pitch_type"].replace(PITCH_MAP)
    df["location"] = np.select([df["zone"].between(1, 9), df["zone"].between(11, 14)],
                               ["in_zone", "chase"], default="")
    df["action"] = list(zip(df["pitch_type"], df["location"]))
    df = df[df["action"].isin(actions)]

    def mix(sub):
        c = sub["action"].value_counts()
        return np.array([c.get(a, 0) for a in actions], dtype=float)

    overall = mix(df)
    overall /= overall.sum()
    out = {}
    for (b, s) in COUNTS:
        c = mix(df[(df["balls"] == b) & (df["strikes"] == s)])
        x = c + MIX_SHRINK * overall
        out[(b, s)] = x / x.sum()
    return out


def run_experiments(accuracy: float) -> None:
    raw = pd.read_csv(DATA / "outcomes.csv")
    inputs = pd.read_csv(DATA / "outcome_inputs.csv")
    rows = []

    for pitcher in raw["pitcher"].unique():
        # Aimed (noisy) table for strategic scenarios; landed (clean) table for real mix
        V_eq, strat, actions, aimed = solve_pitcher(raw, pitcher, accuracy)
        clean = raw[raw["pitcher"] == pitcher].set_index(
            ["pitch_type", "location", "batter_action"])

        def add(name, rates):
            rows.append({"pitcher": pitcher, "scenario": name, **rates})

        # 1. Equilibrium
        add("equilibrium", pa_joint(aimed, actions, lambda b, s: np.outer(*strat[(b, s)])))

        # 2. Real mix by count, naive batter (guesses fastball as often as fastballs come)
        x_real = real_mix_by_count(pitcher, actions)

        def naive(b, s):
            x = x_real[(b, s)]
            fb = sum(p for (pt, _), p in zip(actions, x) if pt in FASTBALLS)
            return np.outer(x, [fb, 1 - fb, 0.0])

        add("real mix", pa_joint(clean, actions, naive))

        # 3. Real mix, batter best-responds
        _, J = batter_best_response(clean, actions, lambda b, s: x_real[(b, s)])
        add("real mix, batter exploits", pa_joint(clean, actions, lambda b, s: J[(b, s)]))

        # 4. Predictable: always his most-used pitch, aimed in the zone
        top = inputs[inputs["pitcher"] == pitcher].groupby("pitch_type")["n_pitcher"].sum().idxmax()
        x_pred = np.array([1.0 if a == (top, "in_zone") else 0.0 for a in actions])
        _, J = batter_best_response(aimed, actions, lambda b, s: x_pred)
        add(f"predictable (always {top} in zone)", pa_joint(aimed, actions, lambda b, s: J[(b, s)]))

        # 5. Tipping
        _, J = tipping(aimed, actions)
        add("tipping (batter sees pitch)", pa_joint(aimed, actions, lambda b, s: J[(b, s)]))

    df = pd.DataFrame(rows)[["pitcher", "scenario", "woba", "K", "BB", "HR", "pitches_per_pa"]]
    df.insert(2, "accuracy", accuracy)
    suffix = "" if accuracy == DEFAULT_ACCURACY else f"_acc{round(accuracy * 100)}"
    df.to_csv(DATA / f"experiments{suffix}.csv", index=False)

    show = df.drop(columns="accuracy").copy()
    show["woba"] = show["woba"].map("{:.3f}".format)
    for c in ["K", "BB", "HR"]:
        show[c] = show[c].map("{:.1%}".format)
    show["pitches_per_pa"] = show["pitches_per_pa"].map("{:.2f}".format)
    print(f"Command accuracy: {accuracy:.0%}\n")
    print(show.rename(columns={"pitches_per_pa": "P/PA"}).to_string(index=False))
    print(f"\nSaved data/experiments{suffix}.csv")


# ----------------------------------------------------------------------------
# Random at-bats (demo + Monte Carlo)
# ----------------------------------------------------------------------------
def play_at_bat(clean, strat, actions, accuracy, rng):
    """One at-bat. Returns a list of per-pitch dicts and the final result."""
    b = s = 0
    log = []
    while True:
        x, y = strat[(b, s)]
        i = rng.choice(len(actions), p=x)
        j = rng.choice(len(BATTER_ACTIONS), p=y)
        pt, aim = actions[i]
        other = "chase" if aim == "in_zone" else "in_zone"
        landed = aim if rng.random() < accuracy else other
        act = BATTER_ACTIONS[j]
        r = clean.loc[(pt, landed, act)]
        probs = r[PROB_COLS].to_numpy(dtype=float)
        result = RESULTS[rng.choice(len(RESULTS), p=probs / probs.sum())]

        entry = {"pitch_num": len(log) + 1, "count": f"{b}-{s}", "pitch_type": pt,
                 "aimed": aim, "landed": landed, "batter_action": act, "result": result}
        for (apt, aloc), p in zip(actions, x):
            entry[f"P_{apt}_{aloc}"] = round(float(p), 4)
        for bact, p in zip(BATTER_ACTIONS, y):
            entry[f"B_{bact}"] = round(float(p), 4)

        final = None
        if result == "ball":
            b += 1
            if b == 4:
                final = "BB"
        elif result in ("called_strike", "whiff"):
            s += 1
            if s == 3:
                final = "K"
        elif result == "foul":
            s = min(s + 1, 2)
        else:
            final = result
        entry["new_count"] = final if final else f"{b}-{s}"
        log.append(entry)
        if final:
            return log, final


def setup(pitcher, accuracy):
    raw = pd.read_csv(DATA / "outcomes.csv")
    _, strat, actions, _ = solve_pitcher(raw, pitcher, accuracy)
    clean = raw[raw["pitcher"] == pitcher].set_index(["pitch_type", "location", "batter_action"])
    return clean, strat, actions


def run_demo(pitcher, seed, accuracy) -> None:
    clean, strat, actions = setup(pitcher, accuracy)
    log, final = play_at_bat(clean, strat, actions, accuracy, np.random.default_rng(seed))
    df = pd.DataFrame(log)
    path = DATA / f"demo_{pitcher}_seed{seed}.csv"
    df.to_csv(path, index=False)
    print(f"{pitcher} vs Schwarber, seed {seed}, {accuracy:.0%} command\n")
    for e in log:
        miss = "" if e["aimed"] == e["landed"] else f" (aimed {e['aimed']}, MISSED)"
        print(f"  {e['count']}  {e['pitch_type']} {e['landed']}{miss}  | batter: "
              f"{e['batter_action']:7s} -> {e['result']:13s} -> {e['new_count']}")
    print(f"\nResult: {final}.  Saved {path.relative_to(ROOT)}")


def find_seeds(pitcher, accuracy, n=200) -> None:
    clean, strat, actions = setup(pitcher, accuracy)
    print(f"Seeds with at-bats of 5+ pitches ({pitcher}, {accuracy:.0%} command):")
    shown = 0
    for seed in range(n):
        log, final = play_at_bat(clean, strat, actions, accuracy, np.random.default_rng(seed))
        if len(log) >= 5:
            path = " ".join(f"{e['count']}:{e['pitch_type']}->{e['result']}" for e in log)
            print(f"  seed {seed:3d}  {final:3s}  {len(log)} pitches   {path}")
            shown += 1
            if shown == 15:
                break


def run_montecarlo(n, accuracy) -> None:
    raw = pd.read_csv(DATA / "outcomes.csv")
    rng = np.random.default_rng(0)
    for pitcher in raw["pitcher"].unique():
        clean, strat, actions = setup(pitcher, accuracy)
        finals = [play_at_bat(clean, strat, actions, accuracy, rng)[1] for _ in range(n)]
        c = pd.Series(finals).value_counts(normalize=True)
        rv = RV_WALK * c.get("BB", 0) + sum(RUN_VALUES[k] * c.get(k, 0) for k in RUN_VALUES)
        print(f"{pitcher:12s} {n} sims: wOBA {rv * WOBA_SCALE:.3f}  K {c.get('K', 0):.1%}  "
              f"BB {c.get('BB', 0):.1%}  HR {c.get('HR', 0):.1%}")
    print("(should match the 'equilibrium' rows of the experiments table within ~1%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--accuracy", type=float, default=DEFAULT_ACCURACY)
    parser.add_argument("--demo", metavar="PITCHER")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--find", metavar="PITCHER")
    parser.add_argument("--montecarlo", type=int, metavar="N")
    args = parser.parse_args()

    if args.demo:
        run_demo(args.demo, args.seed, args.accuracy)
    elif args.find:
        find_seeds(args.find, args.accuracy)
    elif args.montecarlo:
        run_montecarlo(args.montecarlo, args.accuracy)
    else:
        run_experiments(args.accuracy)
