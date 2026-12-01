"""
validate.py
Two checks on the model, saved as one comparison table:

  1. REAL MIX baseline: each pitcher throws his actual 2026 pitch-type/location
     mix vs. LHH (from the data), the batter guesses fastball as often as
     fastballs are actually thrown. If the outcome table is sound, the resulting
     K% / BB% / wOBA should look like real baseball.

  2. EQUILIBRIUM at several command accuracies: the game-theoretic pitcher with
     perfect command (1.0) down to realistic misses (0.6).

The gap between (1) and (2) is the value of optimal pitch selection under our
model -- an upper bound, since real pitchers can't command the ball perfectly.

Inputs:  data/outcomes.csv, data/outcome_inputs.csv
Output:  data/validation.csv

Usage:
    python src/validate.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from solver import (BATTER_ACTIONS, apply_command, pa_distribution, solve_pitcher)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

ACCURACIES = [1.0, 0.8, 0.7, 0.6]
FASTBALLS = {"FF", "SI", "FC"}


def real_mix_rates(outcomes: pd.DataFrame, inputs: pd.DataFrame, pitcher: str) -> dict:
    """PA rates when the pitcher uses his actual pitch mix (same in every count)."""
    table = outcomes[outcomes["pitcher"] == pitcher].set_index(
        ["pitch_type", "location", "batter_action"])
    g = inputs[inputs["pitcher"] == pitcher]
    actions = list(zip(g["pitch_type"], g["location"]))
    x = (g["n_pitcher"] / g["n_pitcher"].sum()).to_numpy()

    fb_share = g.loc[g["pitch_type"].isin(FASTBALLS), "n_pitcher"].sum() / g["n_pitcher"].sum()
    y = np.array([fb_share, 1 - fb_share, 0.0])          # sit_fb, sit_off, take
    assert BATTER_ACTIONS == ["sit_fb", "sit_off", "take"]

    rates = pa_distribution(table, actions, lambda b, s: (x, y))
    rates["zone_pct"] = x[[loc == "in_zone" for _, loc in actions]].sum()
    return rates


def equilibrium_rates(outcomes: pd.DataFrame, pitcher: str, accuracy: float) -> dict:
    V, strategies, actions, table = solve_pitcher(outcomes, pitcher, accuracy)
    rates = pa_distribution(table, actions, lambda b, s: strategies[(b, s)])

    # share of pitches AIMED at the zone, weighted by how often each count occurs
    aim = []
    for (b, s), (x, _) in strategies.items():
        aim.append(sum(p for (pt, loc), p in zip(actions, x) if loc == "in_zone"))
    rates["zone_pct"] = float(np.mean(aim))
    return rates


def main() -> None:
    outcomes = pd.read_csv(DATA / "outcomes.csv")
    inputs = pd.read_csv(DATA / "outcome_inputs.csv")

    rows = []
    for pitcher in outcomes["pitcher"].unique():
        r = real_mix_rates(outcomes, inputs, pitcher)
        rows.append({"pitcher": pitcher, "scenario": "real mix", **r})
        for acc in ACCURACIES:
            r = equilibrium_rates(outcomes, pitcher, acc)
            rows.append({"pitcher": pitcher, "scenario": f"equilibrium, {acc:.0%} command", **r})

    df = pd.DataFrame(rows)
    cols = ["pitcher", "scenario", "woba", "K", "BB", "HR", "pitches_per_pa", "zone_pct"]
    df = df[cols]
    df.to_csv(DATA / "validation.csv", index=False)

    show = df.copy()
    show["woba"] = show["woba"].map("{:.3f}".format)
    for c in ["K", "BB", "HR", "zone_pct"]:
        show[c] = show[c].map("{:.1%}".format)
    show["pitches_per_pa"] = show["pitches_per_pa"].map("{:.2f}".format)
    show = show.rename(columns={"pitches_per_pa": "P/PA", "zone_pct": "zone%"})
    print(show.to_string(index=False))
    print("\nSaved data/validation.csv")
    print("Reference: Schwarber 2026 actual (vs. everyone): xwOBA .364, K 31.4%, BB 15.0%, HR 6.4%")
    print("Note: zone% for equilibrium rows = share of pitches AIMED in the zone, averaged over counts")


if __name__ == "__main__":
    main()
