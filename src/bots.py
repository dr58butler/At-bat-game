"""
bots.py
Pitcher bots and batter bots that play at-bats against each other.

Every pitch, both bots choose SIMULTANEOUSLY using only what their player would know:
    pitcher bot sees: the count            -> chooses pitch type + where to aim
    batter bot sees:  the count            -> chooses sit_fb / sit_off / take
After the pitch, the batter sees what was thrown (pitch type + where it landed),
which is all a learning batter can use to update.

PITCHER BOTS
    EquilibriumPitcher   mixed-strategy Nash equilibrium at each count (from solver.py)
    RealPitcher          imitates the real pitcher's 2026 pitch mix at each count
    PredictablePitcher   always aims his most-used pitch in the zone

BATTER BOTS
    EquilibriumBatter    mixed-strategy Nash equilibrium at each count
    NaiveBatter          guesses fastball as often as this pitcher throws fastballs overall
    LearnerBatter        starts knowing nothing; tracks what the pitcher throws at each
                         count and best-responds to those tendencies (fictitious play)

Usage:
    python src/bots.py                 # tournament + learning curves (70% command)
    python src/bots.py --accuracy 1.0
    python src/bots.py --watch misiorowski equilibrium learner   # watch 3 bot at-bats
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from solver import BATTER_ACTIONS, PROB_COLS, RUN_VALUES, RV_WALK, WOBA_SCALE, solve_pitcher
from simulate import batter_best_response, pa_joint, real_mix_by_count

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DEFAULT_ACCURACY = 0.7
FASTBALLS = {"FF", "SI", "FC"}
RESULTS = ["ball", "called_strike", "whiff", "foul", "out", "1B", "2B", "3B", "HR"]

TRAIN_AT_BATS = 2000     # how long the learner gets to study each pitcher
UPDATE_EVERY = 50        # learner re-computes its best response every N at-bats
PRIOR = 1.0              # learner's starting pseudo-count for every pitch option


# ============================================================================
# Shared setup for one real pitcher
# ============================================================================
class Matchup:
    """Everything the bots need for one pitcher vs. Schwarber."""

    def __init__(self, pitcher: str, accuracy: float):
        raw = pd.read_csv(DATA / "outcomes.csv")
        self.pitcher = pitcher
        self.accuracy = accuracy
        self.V_eq, self.strat, self.actions, self.aimed = solve_pitcher(raw, pitcher, accuracy)
        self.clean = raw[raw["pitcher"] == pitcher].set_index(
            ["pitch_type", "location", "batter_action"])
        self.probs = {k: self.clean.loc[k, PROB_COLS].to_numpy(dtype=float)
                      for k in self.clean.index}
        self.real_mix = real_mix_by_count(pitcher, self.actions)

        inputs = pd.read_csv(DATA / "outcome_inputs.csv")
        g = inputs[inputs["pitcher"] == pitcher]
        self.fb_share = g.loc[g["pitch_type"].isin(FASTBALLS), "n_pitcher"].sum() / g["n_pitcher"].sum()
        self.top_pitch = g.groupby("pitch_type")["n_pitcher"].sum().idxmax()


# ============================================================================
# Pitcher bots
# ============================================================================
class PitcherBot:
    name = "pitcher"
    uses_command_noise = True       # does the bot AIM (and sometimes miss)?

    def __init__(self, m: Matchup):
        self.m = m

    def mix(self, b, s) -> np.ndarray:
        raise NotImplementedError

    def choose(self, b, s, rng):
        """Returns (pitch_type, aimed_location, landed_location)."""
        i = rng.choice(len(self.m.actions), p=self.mix(b, s))
        pt, aim = self.m.actions[i]
        if self.uses_command_noise and rng.random() >= self.m.accuracy:
            landed = "chase" if aim == "in_zone" else "in_zone"
        else:
            landed = aim
        return pt, aim, landed

    def eval_table(self):
        """Outcome table matching how this bot's choices map to real locations."""
        return self.m.aimed if self.uses_command_noise else self.m.clean


class EquilibriumPitcher(PitcherBot):
    name = "equilibrium"

    def mix(self, b, s):
        return self.m.strat[(b, s)][0]


class RealPitcher(PitcherBot):
    name = "real tendencies"
    uses_command_noise = False      # real mix is where real pitches actually landed

    def mix(self, b, s):
        return self.m.real_mix[(b, s)]


class PredictablePitcher(PitcherBot):
    name = "predictable"

    def mix(self, b, s):
        return np.array([1.0 if a == (self.m.top_pitch, "in_zone") else 0.0
                         for a in self.m.actions])


# ============================================================================
# Batter bots
# ============================================================================
class BatterBot:
    name = "batter"

    def __init__(self, m: Matchup):
        self.m = m

    def mix(self, b, s) -> np.ndarray:
        raise NotImplementedError

    def choose(self, b, s, rng):
        return BATTER_ACTIONS[rng.choice(len(BATTER_ACTIONS), p=self.mix(b, s))]

    def observe(self, b, s, pitch_type, landed):
        """Called after each pitch with what the batter saw. Default: ignore."""

    def end_at_bat(self):
        """Called after each at-bat."""


class EquilibriumBatter(BatterBot):
    name = "equilibrium"

    def mix(self, b, s):
        return self.m.strat[(b, s)][1]


class NaiveBatter(BatterBot):
    name = "naive"

    def mix(self, b, s):
        return np.array([self.m.fb_share, 1 - self.m.fb_share, 0.0])


class LearnerBatter(BatterBot):
    """Fictitious play: belief = observed frequency of each pitch at each count;
    action = best response to that belief (re-computed every UPDATE_EVERY at-bats)."""
    name = "learner"

    def __init__(self, m: Matchup):
        super().__init__(m)
        n = len(m.actions)
        self.seen = {(b, s): np.full(n, PRIOR) for b in range(4) for s in range(3)}
        self.index = {a: i for i, a in enumerate(m.actions)}
        self.at_bats = 0
        self._update_policy()

    def belief(self, b, s):
        c = self.seen[(b, s)]
        return c / c.sum()

    def _update_policy(self):
        # best response to current beliefs, using where pitches LANDED (what he can see)
        _, joints = batter_best_response(self.m.clean, self.m.actions, self.belief)
        self.policy = {k: J.sum(axis=0) for k, J in joints.items()}

    def mix(self, b, s):
        return self.policy[(b, s)]

    def observe(self, b, s, pitch_type, landed):
        self.seen[(b, s)][self.index[(pitch_type, landed)]] += 1

    def end_at_bat(self):
        self.at_bats += 1
        if self.at_bats % UPDATE_EVERY == 0:
            self._update_policy()


PITCHER_BOTS = {"equilibrium": EquilibriumPitcher, "real": RealPitcher,
                "predictable": PredictablePitcher}
BATTER_BOTS = {"equilibrium": EquilibriumBatter, "naive": NaiveBatter,
               "learner": LearnerBatter}


# ============================================================================
# Game engine
# ============================================================================
def play_at_bat(m: Matchup, pitcher: PitcherBot, batter: BatterBot, rng, log=False):
    b = s = 0
    history = []
    while True:
        pt, aim, landed = pitcher.choose(b, s, rng)     # simultaneous: neither sees
        act = batter.choose(b, s, rng)                   # the other's choice
        p = m.probs[(pt, landed, act)]
        result = RESULTS[rng.choice(len(RESULTS), p=p / p.sum())]
        batter.observe(b, s, pt, landed)                 # batter sees what was thrown

        if log:
            history.append(f"{b}-{s}  {pt} {landed:7s}{'' if aim == landed else ' (missed)':9s}"
                           f" batter {act:7s} -> {result}")
        final = None
        if result == "ball":
            b += 1
            final = "BB" if b == 4 else None
        elif result in ("called_strike", "whiff"):
            s += 1
            final = "K" if s == 3 else None
        elif result == "foul":
            s = min(s + 1, 2)
        else:
            final = result
        if final:
            batter.end_at_bat()
            return final, history


def exact_woba(pitcher: PitcherBot, batter_mix) -> dict:
    """Exact expected PA result for a pitcher bot vs. a batter policy (no randomness)."""
    return pa_joint(pitcher.eval_table(), pitcher.m.actions,
                    lambda b, s: np.outer(pitcher.mix(b, s), batter_mix(b, s)))


# ============================================================================
# Tournament + learning curves
# ============================================================================
def run_tournament(accuracy: float) -> None:
    raw = pd.read_csv(DATA / "outcomes.csv")
    rows, curve = [], []

    for pname in raw["pitcher"].unique():
        m = Matchup(pname, accuracy)
        print(f"\n=== {pname} (Nash value: wOBA {m.V_eq[(0, 0)] * WOBA_SCALE:.3f}) ===")

        for pkey, PBot in PITCHER_BOTS.items():
            pbot = PBot(m)
            for bkey, BBot in BATTER_BOTS.items():
                bbot = BBot(m)

                if bkey == "learner":
                    rng = np.random.default_rng(0)
                    for n in range(1, TRAIN_AT_BATS + 1):
                        play_at_bat(m, pbot, bbot, rng)
                        if n % UPDATE_EVERY == 0:
                            r = exact_woba(pbot, bbot.mix)
                            curve.append({"pitcher": pname, "pitcher_bot": pbot.name,
                                          "at_bats": n, "woba": r["woba"]})

                r = exact_woba(pbot, bbot.mix)
                label = "learner (after training)" if bkey == "learner" else bbot.name
                rows.append({"pitcher": pname, "pitcher_bot": pbot.name, "batter_bot": label,
                             "woba": r["woba"], "K": r["K"], "BB": r["BB"], "HR": r["HR"]})

        t = pd.DataFrame([r for r in rows if r["pitcher"] == pname])
        grid = t.pivot(index="pitcher_bot", columns="batter_bot", values="woba")
        grid = grid.loc[["equilibrium", "real tendencies", "predictable"],
                        ["equilibrium", "naive", "learner (after training)"]]
        print("wOBA (rows = pitcher bot, columns = batter bot):")
        print(grid.round(3).to_string())

    suffix = "" if accuracy == DEFAULT_ACCURACY else f"_acc{round(accuracy * 100)}"
    pd.DataFrame(rows).to_csv(DATA / f"tournament{suffix}.csv", index=False)
    pd.DataFrame(curve).to_csv(DATA / f"learning_curve{suffix}.csv", index=False)
    print(f"\nSaved data/tournament{suffix}.csv and data/learning_curve{suffix}.csv")
    print("Read: equilibrium pitcher row should barely change across batter bots "
          "(can't be exploited);\n      learner should beat naive against real/predictable pitchers.")


def watch(pname, pkey, bkey, accuracy, n=3, seed=1) -> None:
    m = Matchup(pname, accuracy)
    pbot, bbot = PITCHER_BOTS[pkey](m), BATTER_BOTS[bkey](m)
    rng = np.random.default_rng(seed)
    for k in range(n):
        final, hist = play_at_bat(m, pbot, bbot, rng, log=True)
        print(f"\nAt-bat {k + 1}: {pbot.name} pitcher bot vs {bbot.name} batter bot")
        print("\n".join("  " + h for h in hist))
        print(f"  RESULT: {final}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--accuracy", type=float, default=DEFAULT_ACCURACY)
    parser.add_argument("--watch", nargs=3, metavar=("PITCHER", "PITCHER_BOT", "BATTER_BOT"),
                        help="e.g. --watch misiorowski equilibrium learner")
    args = parser.parse_args()
    if args.watch:
        watch(*args.watch, args.accuracy)
    else:
        run_tournament(args.accuracy)
