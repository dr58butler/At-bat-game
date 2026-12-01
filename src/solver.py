"""
solver.py
Solve the at-bat game: mixed-strategy Nash equilibrium at every count,
with backward induction across counts.

Each count (balls, strikes) is a zero-sum matrix game:
    rows    = pitcher actions (pitch_type x location)   -> pitcher MINIMIZES
    columns = batter actions (sit_fb, sit_off, take)     -> batter MAXIMIZES
    entry   = batter's expected run value of that pitch, including the value
              of the count it leads to (backward induction)

Counts are solved from 3-2 back to 0-0. A two-strike foul leaves the count
unchanged, so 2-strike counts are solved by fixed-point iteration.

Inputs:   data/outcomes.csv
Outputs:  data/count_values.csv   value of every count, per pitcher
          data/equilibrium.csv    both players' mixed strategies at every count

Usage:
    python src/solver.py                  # solve all pitchers, perfect command
    python src/solver.py --accuracy 0.7   # pitcher's pitch lands where aimed 70% of the time
    python src/solver.py --test           # check the LP on the 2x2 example from our plan
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# 2026 linear weights relative to an out (FanGraphs Guts!, w / wOBAScale)
RUN_VALUES = {"out": 0.0, "1B": 0.72, "2B": 1.02, "3B": 1.29, "HR": 1.66}
RV_WALK = 0.56
RV_STRIKEOUT = 0.0
WOBA_SCALE = 1.238

BATTER_ACTIONS = ["sit_fb", "sit_off", "take"]
COUNTS = [(b, s) for s in (2, 1, 0) for b in (3, 2, 1, 0)]   # solve order


# ----------------------------------------------------------------------------
# Matrix game solver
# ----------------------------------------------------------------------------
def solve_matrix_game(A: np.ndarray):
    """
    Zero-sum game, A[i, j] = payoff to the column player (batter).
    Row player (pitcher) minimizes, column player (batter) maximizes.
    Returns (row_mix, col_mix, value).
    """
    m, n = A.shape

    # Pitcher: min v  s.t.  sum_i x_i A[i,j] <= v  for all j,  sum x = 1, x >= 0
    c = np.r_[np.zeros(m), 1.0]
    A_ub = np.c_[A.T, -np.ones(n)]
    res_p = linprog(c, A_ub=A_ub, b_ub=np.zeros(n),
                    A_eq=np.r_[np.ones(m), 0.0].reshape(1, -1), b_eq=[1.0],
                    bounds=[(0, None)] * m + [(None, None)], method="highs")

    # Batter: max u  s.t.  sum_j y_j A[i,j] >= u  for all i,  sum y = 1, y >= 0
    c = np.r_[np.zeros(n), -1.0]
    A_ub = np.c_[-A, np.ones(m)]
    res_b = linprog(c, A_ub=A_ub, b_ub=np.zeros(m),
                    A_eq=np.r_[np.ones(n), 0.0].reshape(1, -1), b_eq=[1.0],
                    bounds=[(0, None)] * n + [(None, None)], method="highs")

    if not (res_p.success and res_b.success):
        raise RuntimeError("LP failed to solve")

    x, v_p = res_p.x[:m], res_p.x[m]
    y, v_b = res_b.x[:n], res_b.x[n]
    if abs(v_p - v_b) > 1e-6:
        raise RuntimeError(f"Primal/dual values disagree: {v_p} vs {v_b}")

    x, y = np.clip(x, 0, None), np.clip(y, 0, None)
    return x / x.sum(), y / y.sum(), v_p


# ----------------------------------------------------------------------------
# Command (location accuracy)
# ----------------------------------------------------------------------------
PROB_COLS = ["p_ball", "p_called_strike", "p_whiff", "p_foul",
             "p_out", "p_1B", "p_2B", "p_3B", "p_HR"]


def apply_command(outcomes: pd.DataFrame, accuracy: float = 1.0) -> pd.DataFrame:
    """
    The pitcher AIMS for a location; the pitch lands there with probability
    `accuracy`, otherwise in the other location. accuracy = 1.0 is perfect command.
    """
    if accuracy >= 1.0:
        return outcomes.copy()
    idx = ["pitcher", "pitch_type", "batter_action"]
    zone = outcomes[outcomes["location"] == "in_zone"].set_index(idx)[PROB_COLS]
    chase = outcomes[outcomes["location"] == "chase"].set_index(idx)[PROB_COLS]
    aim_zone = (accuracy * zone + (1 - accuracy) * chase).reset_index()
    aim_chase = (accuracy * chase + (1 - accuracy) * zone).reset_index()
    aim_zone["location"], aim_chase["location"] = "in_zone", "chase"
    return pd.concat([aim_zone, aim_chase], ignore_index=True)


# ----------------------------------------------------------------------------
# Plate-appearance outcome rates for any pair of strategies
# ----------------------------------------------------------------------------
def pa_distribution(table: pd.DataFrame, pitcher_actions, strategy, max_pitches=200) -> dict:
    """
    Exact K / BB / ball-in-play rates for one PA.
    table: outcome rows for one pitcher, indexed by (pitch_type, location, batter_action)
    strategy(b, s) -> (pitcher_probs aligned with pitcher_actions, batter_probs aligned
                       with BATTER_ACTIONS)
    """
    rates = dict.fromkeys(["K", "BB", "out", "1B", "2B", "3B", "HR"], 0.0)
    mass = {(0, 0): 1.0}
    pitches = 0.0
    for _ in range(max_pitches):
        new = {}
        for (b, s), m in mass.items():
            pitches += m
            x, y = strategy(b, s)
            for i, (pt, loc) in enumerate(pitcher_actions):
                for j, act in enumerate(BATTER_ACTIONS):
                    w = m * x[i] * y[j]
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
    rates["pitches_per_pa"] = pitches
    rates["woba"] = rv * WOBA_SCALE
    return rates


# ----------------------------------------------------------------------------
# Backward induction over counts
# ----------------------------------------------------------------------------
def next_value(V: dict, balls: int, strikes: int) -> float:
    if balls >= 4:
        return RV_WALK
    if strikes >= 3:
        return RV_STRIKEOUT
    return V[(balls, strikes)]


def payoff_matrix(table: pd.DataFrame, pitcher_actions, V: dict, b: int, s: int) -> np.ndarray:
    """Batter's expected run value for each (pitcher action, batter action) at count b-s."""
    v_ball = next_value(V, b + 1, s)
    v_strike = next_value(V, b, s + 1)
    v_foul = V[(b, s)] if s == 2 else next_value(V, b, s + 1)

    A = np.zeros((len(pitcher_actions), len(BATTER_ACTIONS)))
    for i, (pt, loc) in enumerate(pitcher_actions):
        for j, act in enumerate(BATTER_ACTIONS):
            r = table.loc[(pt, loc, act)]
            A[i, j] = (
                r["p_ball"] * v_ball
                + (r["p_called_strike"] + r["p_whiff"]) * v_strike
                + r["p_foul"] * v_foul
                + sum(r[f"p_{k}"] * rv for k, rv in RUN_VALUES.items())
            )
    return A


def solve_pitcher(outcomes: pd.DataFrame, pitcher: str, accuracy: float = 1.0,
                  tol=1e-10, max_iter=500):
    """Solve every count for one pitcher. Returns (values, strategies, pitcher_actions, table)."""
    outcomes = apply_command(outcomes, accuracy)
    table = outcomes[outcomes["pitcher"] == pitcher].set_index(
        ["pitch_type", "location", "batter_action"])
    pitcher_actions = sorted({(pt, loc) for pt, loc, _ in table.index},
                             key=lambda a: (a[0], a[1] != "in_zone"))

    V = {}
    strategies = {}
    for (b, s) in COUNTS:
        if s == 2:
            # Fixed point: this count's value appears in its own matrix (two-strike fouls)
            V[(b, s)] = 0.0
            for _ in range(max_iter):
                A = payoff_matrix(table, pitcher_actions, V, b, s)
                x, y, v = solve_matrix_game(A)
                done = abs(v - V[(b, s)]) < tol
                V[(b, s)] = v
                if done:
                    break
            else:
                raise RuntimeError(f"No convergence at {b}-{s}")
        else:
            A = payoff_matrix(table, pitcher_actions, V, b, s)
            x, y, v = solve_matrix_game(A)
            V[(b, s)] = v
        strategies[(b, s)] = (x, y)

    return V, strategies, pitcher_actions, table


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
def count_grid(V: dict) -> pd.DataFrame:
    grid = pd.DataFrame(index=[f"{b} balls" for b in range(4)],
                        columns=[f"{s} strikes" for s in range(3)], dtype=float)
    for (b, s), v in V.items():
        grid.loc[f"{b} balls", f"{s} strikes"] = v
    return grid.round(3)


def run_all(accuracy: float = 1.0) -> None:
    outcomes = pd.read_csv(DATA / "outcomes.csv")
    value_rows, strat_rows = [], []
    print(f"Command accuracy: {accuracy:.0%}")

    for pitcher in outcomes["pitcher"].unique():
        V, strategies, actions, table = solve_pitcher(outcomes, pitcher, accuracy)

        for (b, s), v in V.items():
            value_rows.append({"pitcher": pitcher, "balls": b, "strikes": s,
                               "count": f"{b}-{s}", "value": round(v, 4)})
            x, y = strategies[(b, s)]
            for (pt, loc), p in zip(actions, x):
                strat_rows.append({"pitcher": pitcher, "count": f"{b}-{s}", "balls": b,
                                   "strikes": s, "player": "pitcher",
                                   "action": f"{pt}_{loc}", "prob": round(p, 4)})
            for act, p in zip(BATTER_ACTIONS, y):
                strat_rows.append({"pitcher": pitcher, "count": f"{b}-{s}", "balls": b,
                                   "strikes": s, "player": "batter",
                                   "action": act, "prob": round(p, 4)})

        v0 = V[(0, 0)]
        print(f"\n=== {pitcher} ===")
        print(f"Value at 0-0: {v0:.3f} runs per PA (relative to an out)"
              f"  ->  implied wOBA ~ {v0 * WOBA_SCALE:.3f}")
        print("\nCount values:")
        print(count_grid(V).to_string())
        x, y = strategies[(0, 0)]
        print("\n0-0 pitcher mix:")
        for (pt, loc), p in sorted(zip(actions, x), key=lambda t: -t[1]):
            if p > 0.005:
                print(f"  {pt:3s} {loc:8s} {p:6.1%}")
        print("0-0 batter mix:")
        for act, p in zip(BATTER_ACTIONS, y):
            print(f"  {act:8s} {p:6.1%}")
        r = pa_distribution(table, actions, lambda b, s: strategies[(b, s)])
        print(f"Equilibrium PA rates: K {r['K']:.1%}  BB {r['BB']:.1%}  HR {r['HR']:.1%}"
              f"  pitches/PA {r['pitches_per_pa']:.2f}")

    suffix = "" if accuracy >= 1.0 else f"_acc{round(accuracy * 100)}"
    pd.DataFrame(value_rows).to_csv(DATA / f"count_values{suffix}.csv", index=False)
    pd.DataFrame(strat_rows).to_csv(DATA / f"equilibrium{suffix}.csv", index=False)
    print(f"\nSaved data/count_values{suffix}.csv and data/equilibrium{suffix}.csv")
    print("Reference: Schwarber's actual 2026 xwOBA = .364")


def run_test() -> None:
    # 2x2 example from the project plan: rows FB/SL (pitcher), cols sit FB/sit offspeed
    A = np.array([[0.10, -0.02],
                  [-0.05, 0.06]])
    x, y, v = solve_matrix_game(A)
    print(f"Pitcher P(FB) = {x[0]:.3f}   (expected ~0.478)")
    print(f"Batter P(sit FB) = {y[0]:.3f}   (expected ~0.348)")
    print(f"Value = {v:.4f}   (expected ~0.0217)")
    ok = abs(x[0] - 11 / 23) < 1e-6 and abs(v - 0.005 / 0.23) < 1e-6
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--accuracy", type=float, default=1.0,
                        help="probability a pitch lands in the location the pitcher aims for")
    args = parser.parse_args()
    run_test() if args.test else run_all(args.accuracy)
