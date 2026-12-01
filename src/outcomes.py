"""
outcomes.py
Build the outcome table: for each (pitcher, pitch_type, location, batter_action),
the probability of each pitch result.

Inputs  (from pull_data.py):  data/raw/*.csv
Outputs:
    data/outcomes.csv         the 72-row outcome table (the shared contract)
    data/outcome_inputs.csv   per-cell sample sizes + component rates (for checking)

Method (per pitcher, pitch type, location):
  1. Count swing / whiff / foul / ball-in-play / called-strike rates and the
     ball-in-play result mix for three sources:
       hitter   = Schwarber vs. pitchers of the same handedness
       pitcher  = that pitcher vs. left-handed hitters
       league   = all LHH vs. pitchers of the same handedness (baseline)
  2. Shrink hitter and pitcher rates toward the league rate (small samples).
  3. Combine with log5 / odds ratio: odds = odds_hitter * odds_pitcher / odds_league
  4. Apply the batter's guess (sit_fb / sit_off / take) using the multipliers below.

Usage:
    python src/outcomes.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Settings (assumptions -- documented in README, tested in sensitivity analysis)
# ----------------------------------------------------------------------------
WHIFF_CORRECT = 0.7      # whiff rate multiplier when the batter guesses right
WHIFF_WRONG = 1.4        # ... when he guesses wrong
DAMAGE_CORRECT = 1.15    # multiplier on hit probabilities (1B/2B/3B/HR) on a correct guess
DAMAGE_WRONG = 0.85      # ... on a wrong guess
MAX_WHIFF = 0.95
SHRINK_M = 30            # pseudo-pitches of league data added to each hitter/pitcher cell

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data"

PITCHERS = {
    "misiorowski": {"hand": "R", "pitches": ["FF", "FC", "CU", "SL"]},
    "eovaldi":     {"hand": "R", "pitches": ["FS", "FC", "CU", "FF"]},
    "griffin":     {"hand": "L", "pitches": ["ST", "FC", "SI", "FF"]},
}

FASTBALLS = {"FF", "SI", "FC"}
LOCATIONS = ["in_zone", "chase"]
ACTIONS = ["sit_fb", "sit_off", "take"]
BIP_KEYS = ["out", "1B", "2B", "3B", "HR"]

# Rare Statcast codes folded into the closest pitch we model
PITCH_MAP = {"KC": "CU", "CS": "CU", "SV": "SL", "FO": "FS", "SC": "CH", "FA": "FF"}

WHIFF = {"swinging_strike", "swinging_strike_blocked", "foul_tip", "missed_bunt"}
FOUL = {"foul", "foul_bunt"}
BIP = {"hit_into_play"}
CALLED_STRIKE = {"called_strike"}
BALL = {"ball", "blocked_ball", "hit_by_pitch", "pitchout"}   # HBP folded into ball

HIT_EVENTS = {"single": "1B", "double": "2B", "triple": "3B", "home_run": "HR"}


# ----------------------------------------------------------------------------
# Loading and labeling
# ----------------------------------------------------------------------------
def prep(df: pd.DataFrame) -> pd.DataFrame:
    """Label each pitch with location bucket and result category."""
    df = df.copy()
    df["pitch_type"] = df["pitch_type"].replace(PITCH_MAP)
    df["location"] = np.select(
        [df["zone"].between(1, 9), df["zone"].between(11, 14)],
        ["in_zone", "chase"], default=None)

    d = df["description"]
    df["result"] = np.select(
        [d.isin(WHIFF), d.isin(FOUL), d.isin(BIP), d.isin(CALLED_STRIKE), d.isin(BALL)],
        ["whiff", "foul", "bip", "called_strike", "ball"], default=None)

    df["bip_result"] = np.where(
        df["result"] == "bip",
        df["events"].map(HIT_EVENTS).fillna("out"),
        None)

    return df.dropna(subset=["location", "result", "pitch_type"])


def counts(df: pd.DataFrame) -> dict:
    """Raw counts for one cell."""
    r = df["result"].value_counts()
    b = df["bip_result"].value_counts()
    c = {k: int(r.get(k, 0)) for k in ["whiff", "foul", "bip", "called_strike", "ball"]}
    c["n"] = len(df)
    c["swing"] = c["whiff"] + c["foul"] + c["bip"]
    c["take"] = c["called_strike"] + c["ball"]
    c["bip_mix"] = {k: int(b.get(k, 0)) for k in BIP_KEYS}
    return c


# ----------------------------------------------------------------------------
# Rates, shrinkage, log5
# ----------------------------------------------------------------------------
def shrink(successes, trials, prior, m=SHRINK_M):
    return (successes + m * prior) / (trials + m)


def raw_rates(c: dict) -> dict:
    """Unshrunk rates (used for the league baseline)."""
    def safe(a, b):
        return a / b if b > 0 else np.nan
    bip_total = sum(c["bip_mix"].values())
    return {
        "swing": safe(c["swing"], c["n"]),
        "whiff": safe(c["whiff"], c["swing"]),
        "foul": safe(c["foul"], c["foul"] + c["bip"]),
        "cs": safe(c["called_strike"], c["take"]),
        "bip_mix": {k: safe(v, bip_total) for k, v in c["bip_mix"].items()},
    }


def shrunk_rates(c: dict, lg: dict) -> dict:
    bip_total = sum(c["bip_mix"].values())
    return {
        "swing": shrink(c["swing"], c["n"], lg["swing"]),
        "whiff": shrink(c["whiff"], c["swing"], lg["whiff"]),
        "foul": shrink(c["foul"], c["foul"] + c["bip"], lg["foul"]),
        "cs": shrink(c["called_strike"], c["take"], lg["cs"]),
        "bip_mix": {k: shrink(c["bip_mix"][k], bip_total, lg["bip_mix"][k]) for k in BIP_KEYS},
    }


def _odds(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return p / (1 - p)


def log5(h, p, lg):
    o = _odds(h) * _odds(p) / _odds(lg)
    return o / (1 + o)


def log5_mix(h: dict, p: dict, lg: dict) -> dict:
    """Multinomial version: weight_k = h_k * p_k / lg_k, then normalize."""
    eps = 1e-6
    w = {k: (h[k] + eps) * (p[k] + eps) / (lg[k] + eps) for k in BIP_KEYS}
    total = sum(w.values())
    return {k: v / total for k, v in w.items()}


# ----------------------------------------------------------------------------
# Batter action -> outcome probabilities
# ----------------------------------------------------------------------------
def apply_action(r: dict, pitch_type: str, action: str) -> dict:
    s, w, f, cs = r["swing"], r["whiff"], r["foul"], r["cs"]
    mix = dict(r["bip_mix"])

    if action == "take":
        s = 0.0
    else:
        correct = (pitch_type in FASTBALLS) == (action == "sit_fb")
        w = min(w * (WHIFF_CORRECT if correct else WHIFF_WRONG), MAX_WHIFF)
        dmg = DAMAGE_CORRECT if correct else DAMAGE_WRONG
        for k in ["1B", "2B", "3B", "HR"]:
            mix[k] *= dmg
        total = sum(mix.values())
        mix = {k: v / total for k, v in mix.items()}

    bip_mass = s * (1 - w) * (1 - f)
    out = {
        "p_ball": (1 - s) * (1 - cs),
        "p_called_strike": (1 - s) * cs,
        "p_whiff": s * w,
        "p_foul": s * (1 - w) * f,
    }
    for k in BIP_KEYS:
        out[f"p_{k}"] = bip_mass * mix[k]
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def load_league(hitter: pd.DataFrame, pitcher_frames: dict) -> pd.DataFrame:
    path = RAW / "league_2026.csv"
    if path.exists():
        print("Using league baseline from league_2026.csv")
        lg = prep(pd.read_csv(path, low_memory=False))
        return lg[lg["stand"] == "L"]
    print("WARNING: league_2026.csv not found -- using pooled player data as a rough "
          "baseline. Re-run after the league download finishes.")
    return pd.concat([hitter] + list(pitcher_frames.values()), ignore_index=True)


def main() -> None:
    hitter_all = prep(pd.read_csv(RAW / "schwarber_2026.csv"))
    pitcher_frames = {name: prep(pd.read_csv(RAW / f"{name}_vs_lhh_2026.csv"))
                      for name in PITCHERS}
    league_all = load_league(hitter_all, pitcher_frames)

    table_rows, input_rows = [], []

    for name, info in PITCHERS.items():
        hand = info["hand"]
        hitter = hitter_all[hitter_all["p_throws"] == hand]
        pitcher = pitcher_frames[name]
        league = league_all[league_all["p_throws"] == hand]

        for pt in info["pitches"]:
            for loc in LOCATIONS:
                def cell(df):
                    return counts(df[(df["pitch_type"] == pt) & (df["location"] == loc)])

                c_h, c_p, c_l = cell(hitter), cell(pitcher), cell(league)
                lg = raw_rates(c_l)
                if np.isnan(lg["swing"]):
                    raise ValueError(f"No league data for {pt} {loc} vs {hand}HP")

                r_h, r_p = shrunk_rates(c_h, lg), shrunk_rates(c_p, lg)
                combined = {
                    k: log5(r_h[k], r_p[k], lg[k]) for k in ["swing", "whiff", "foul", "cs"]
                }
                combined["bip_mix"] = log5_mix(r_h["bip_mix"], r_p["bip_mix"], lg["bip_mix"])

                input_rows.append({
                    "pitcher": name, "pitch_type": pt, "location": loc,
                    "n_hitter": c_h["n"], "n_pitcher": c_p["n"], "n_league": c_l["n"],
                    **{f"{k}_hitter": round(r_h[k], 3) for k in ["swing", "whiff", "foul", "cs"]},
                    **{f"{k}_pitcher": round(r_p[k], 3) for k in ["swing", "whiff", "foul", "cs"]},
                    **{f"{k}_league": round(lg[k], 3) for k in ["swing", "whiff", "foul", "cs"]},
                    **{f"{k}_combined": round(combined[k], 3) for k in ["swing", "whiff", "foul", "cs"]},
                })

                for action in ACTIONS:
                    probs = apply_action(combined, pt, action)
                    table_rows.append({"pitcher": name, "pitch_type": pt,
                                       "location": loc, "batter_action": action, **probs})

    table = pd.DataFrame(table_rows)
    prob_cols = [c for c in table.columns if c.startswith("p_")]
    table[prob_cols] = table[prob_cols].round(4)
    inputs = pd.DataFrame(input_rows)

    table.to_csv(OUT / "outcomes.csv", index=False)
    inputs.to_csv(OUT / "outcome_inputs.csv", index=False)

    # ---- checks ----
    sums = table[prob_cols].sum(axis=1)
    print(f"\nSaved {len(table)} rows -> data/outcomes.csv")
    print(f"Row sums: min {sums.min():.4f}, max {sums.max():.4f}  (should both be ~1.000)")
    print("\nSmallest samples (hitter / pitcher pitches per cell):")
    print(inputs.nsmallest(5, "n_pitcher")[["pitcher", "pitch_type", "location",
                                            "n_hitter", "n_pitcher"]].to_string(index=False))
    print("\nCombined rates (swing, whiff per swing, called strike per take):")
    print(inputs[["pitcher", "pitch_type", "location", "swing_combined",
                  "whiff_combined", "cs_combined"]].to_string(index=False))


if __name__ == "__main__":
    main()
