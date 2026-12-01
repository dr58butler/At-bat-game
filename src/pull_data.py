"""
pull_data.py
Download 2026 regular-season Statcast pitch data for the at-bat game.

Usage:
    python src/pull_data.py            # Schwarber + the three pitchers
    python src/pull_data.py --league   # also pull league-wide data (slow, 15-30 min)
"""

import argparse
from pathlib import Path

import pandas as pd
from pybaseball import cache, statcast, statcast_batter, statcast_pitcher

START = "2026-03-01"
END = "2026-10-05"

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

HITTER = {"name": "schwarber", "id": 656941}

PITCHERS = {
    "misiorowski": 694819,
    "eovaldi": 543135,
    "griffin": 656492,
}

KEEP_COLS = [
    "game_date", "game_type", "pitcher", "batter", "stand", "p_throws",
    "pitch_type", "zone", "plate_x", "plate_z", "balls", "strikes",
    "description", "events", "launch_speed", "launch_angle",
    "estimated_woba_using_speedangle",
]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Keep regular-season rows and the columns we use."""
    if df is None or df.empty:
        return pd.DataFrame(columns=KEEP_COLS)
    df = df[df["game_type"] == "R"].copy()
    missing = [c for c in KEEP_COLS if c not in df.columns]
    if missing:
        print(f"  WARNING: missing columns {missing}")
    return df[[c for c in KEEP_COLS if c in df.columns]]


def report(name: str, df: pd.DataFrame) -> None:
    """Print row count and pitch mix so we can sanity-check against Savant."""
    print(f"\n{name}: {len(df):,} pitches")
    if len(df):
        mix = df["pitch_type"].value_counts(normalize=True).mul(100).round(1)
        print(mix.to_string())


def save(df: pd.DataFrame, filename: str) -> None:
    path = RAW_DIR / filename
    df.to_csv(path, index=False)
    print(f"  saved -> {path}")


def pull_players() -> None:
    # Hitter: save everything; outcomes.py splits by pitcher handedness.
    print(f"Pulling {HITTER['name']} ...")
    hitter = clean(statcast_batter(START, END, HITTER["id"]))
    report(f"{HITTER['name']} (all pitchers)", hitter)
    if len(hitter):
        report(f"{HITTER['name']} vs RHP", hitter[hitter["p_throws"] == "R"])
        report(f"{HITTER['name']} vs LHP", hitter[hitter["p_throws"] == "L"])
    save(hitter, f"{HITTER['name']}_2026.csv")

    # Pitchers: keep only pitches to left-handed hitters.
    for name, pid in PITCHERS.items():
        print(f"\nPulling {name} ...")
        df = clean(statcast_pitcher(START, END, pid))
        vs_lhh = df[df["stand"] == "L"]
        report(f"{name} vs LHH", vs_lhh)
        save(vs_lhh, f"{name}_vs_lhh_2026.csv")


def pull_league() -> None:
    print("\nPulling league-wide data (this takes a while) ...")
    cache.enable()
    league = clean(statcast(start_dt=START, end_dt=END))
    report("league", league)
    save(league, "league_2026.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--league", action="store_true",
                        help="also download league-wide data (slow)")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    pull_players()
    if args.league:
        pull_league()

    print("\nDone.")


if __name__ == "__main__":
    main()
