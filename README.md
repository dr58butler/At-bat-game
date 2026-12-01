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

Each pitcher uses his 4 most-used pitches **vs. left-handed hitters** (2026, Baseball Savant).

| Pitcher | Throws | Pitch types | Usage vs. LHH (%) | Identity |
|---|---|---|---|---|
| Jacob Misiorowski (MIL) | R | FF, FC, CU, SL | 64 / 15 / 14 / 6 | Overpowering elite fastball |
| Nathan Eovaldi (TEX) | R | FS, FC, CU, FF | 41 / 23 / 22 / 14 | Offspeed first (splitter + curve) |
| Foster Griffin (CLE) | L | ST, FC, SI, FF | 28 / 25 / 20 / 16 | Three fastball shapes + sweeper |

Share of fastballs (FF/FC/SI) vs. LHH: Misiorowski 79%, Griffin 61%, Eovaldi 37%.

Pitch codes: FF = four-seam, SI = sinker, FC = cutter, SL = slider, ST = sweeper,
CU = curveball, CH = changeup, FS = splitter

### MLBAM IDs

| Player | ID |
|---|---|
| Kyle Schwarber | 656941 |
| Jacob Misiorowski | 694819 |
| Nathan Eovaldi | 543135 |
| Foster Griffin | 656492 |

### Validation targets (Schwarber's actual 2026)

Our model's simulated at-bats should land near these numbers.

| PA | HR | AVG / OBP / SLG | K% | BB% | Whiff% | Chase% | xwOBA |
|---|---|---|---|---|---|---|---|
| 701 | 45 | .232 / .354 / .503 | 31.4 | 15.0 | 33.1 | 26.1 | .364 |

## Actions

**Pitcher:** pitch type × location (4 pitches × 2 locations = 8 actions)
- `in_zone` = Statcast zones 1–9
- `chase` = Statcast zones 11–14
- (`edge` optional, add later if time allows)

**Batter (3 actions):**
- `sit_fb`: looking fastball (FF, SI, FC)
- `sit_off`: looking offspeed (SL, ST, CU, CH, FS)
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
- Pitch types outside each pitcher's top 4 vs. LHH are dropped

## Run values (2026 linear weights, relative to an out)

Computed as FanGraphs Guts! weight ÷ wOBAScale. Measuring everything relative to an
out shifts game values by a constant but doesn't change the equilibrium strategies,
because every at-bat ends in exactly one outcome.

| Event | Run value |
|---|---|
| Out / K | 0 |
| BB | 0.56 |
| HBP | 0.59 |
| 1B | 0.72 |
| 2B | 1.02 |
| 3B | 1.29 |
| HR | 1.66 |

Source: FanGraphs Guts! 2026 (wOBAScale = 1.238; e.g., BB = 0.698 / 1.238)

## Data format (shared contract)

**Outcome table** (`data/outcomes.csv`), one row per combination:

```
pitcher, pitch_type, location, batter_action,
p_ball, p_called_strike, p_whiff, p_foul, p_out, p_1B, p_2B, p_3B, p_HR
```

Each row's probabilities must sum to 1. Size: 3 pitchers × 4 pitches × 2 locations × 3 actions = 72 rows.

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
