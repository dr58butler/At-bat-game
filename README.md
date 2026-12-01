# At-Bat Game: Pitcher vs. Hitter as a Simultaneous Game

CSCI/CAM 688 – Game Theory & Mechanism Design, Final Project

## Summary

We model a single plate appearance as a two-player, zero-sum, simultaneous-move
game between a pitcher and a batter (Kyle Schwarber). On each pitch, the pitcher
chooses a pitch type and location, and the batter chooses what to look for. Neither
sees the other's choice. Payoff = the batter's expected run value. We solve each
count's matrix game for its mixed-strategy Nash equilibrium (LP) and use backward
induction across the 12 counts (0-0 through 3-2).

## Players

**Hitter:** Kyle Schwarber (PHI, bats L)

| Pitcher | Throws | Pitch types (Statcast codes) |
|---|---|---|
| Jacob Misiorowski (MIL) | R | FF, SL, CU  <!-- TODO: confirm top 3 by usage on Savant --> |
| Nathan Eovaldi (TEX) | R | FS, FF, FC  <!-- TODO: confirm --> |
| Foster Griffin (WSH) | L | FC, ?, ?  <!-- TODO: fill in top 3 --> |

Pitch codes: FF = four-seam, SI = sinker, FC = cutter, SL = slider, ST = sweeper,
CU = curveball, CH = changeup, FS = splitter

## Actions

**Pitcher:** pitch type × location
- `in_zone` = Statcast zones 1–9
- `chase` = Statcast zones 11–14
- (`edge` optional, add later if time allows)

**Batter:**
- `sit_fb`: looking fastball (FF, SI, FC)
- `sit_off`: looking offspeed (everything else)
- `take`: not swinging

## Outcomes per pitch

ball, called strike, whiff, foul, ball in play (out, 1B, 2B, 3B, HR)

- Probabilities are estimated from 2026 Statcast pitch-level data (`description` and `events` columns)
- Hitter and pitcher rates are combined with log5 / odds ratio
- Count rules: 4 balls = walk, 3 strikes = strikeout, a 2-strike foul leaves the count unchanged

## Assumptions (to test with sensitivity analysis)

- Correct guess: whiff rate × 0.7
- Wrong guess: whiff rate × 1.4
- `take`: no swing; in_zone → called strike, chase → ball (adjust with real called-strike rates)
- No pitch sequencing beyond the count; perfect command (pitch lands where intended)

## Run values (linear weights)

<!-- TODO: replace with 2026 values from FanGraphs Guts! page -->

| Event | Run value |
|---|---|
| Out / K | -0.27 |
| BB | 0.31 |
| HBP | 0.33 |
| 1B | 0.47 |
| 2B | 0.78 |
| 3B | 1.05 |
| HR | 1.40 |

## Data format (shared contract)

**Outcome table** (`data/outcomes.csv`), one row per combination:

```
pitcher, pitch_type, location, batter_action,
p_ball, p_called_strike, p_whiff, p_foul, p_out, p_1B, p_2B, p_3B, p_HR
```

Each row's probabilities must sum to 1.

**Solver output**, for each pitcher and count:
- pitcher mixed strategy (probability per pitch type × location)
- batter mixed strategy (probability per action)
- game value (expected runs for the batter)

## Repo structure

```
data/        raw + processed CSVs
src/
  pull_data.py   Statcast download (pybaseball)
  outcomes.py    builds outcome table
  solver.py      LP per count + backward induction
  simulate.py    at-bat simulator + experiments
  plots.py       demo frames + results charts
notebooks/   scratch work
figures/     images for slides
```

## Roles

- DB: `pull_data.py`, `outcomes.py`
- Partner: `solver.py`, `simulate.py`
- Both: `plots.py`, slides

## Setup

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
