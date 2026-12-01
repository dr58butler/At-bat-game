# At-Bat Game: Pitcher vs. Hitter as a Simultaneous Game

CSCI/CAM 688 – Game Theory & Mechanism Design, Final Project

## Summary

We model a plate appearance as a two-player, zero-sum, simultaneous-move game
between a pitcher bot and a batter bot (Kyle Schwarber). On every pitch, the pitcher
chooses a pitch type and where to aim it, and the batter chooses what to look for.
Neither sees the other's choice. Payoff = the batter's expected run value.

We solve each count's matrix game for its mixed-strategy Nash equilibrium with linear
programming, use backward induction across the 12 counts (0-0 through 3-2), and then
pit several pitcher bots and batter bots against each other, including a batter that
learns the pitcher's tendencies over time.

**Main finding:** equilibrium pitching can't be exploited, and real pitch-mix habits can.
How much mixing matters depends on the arsenal: Misiorowski's fastball is good enough
that being predictable barely hurts him, while Eovaldi and Griffin depend on keeping
Schwarber guessing.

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

### Schwarber's actual 2026 (reference)

| PA | HR | AVG / OBP / SLG | K% | BB% | Whiff% | Chase% | xwOBA |
|---|---|---|---|---|---|---|---|
| 701 | 45 | .232 / .354 / .503 | 31.4 | 15.0 | 33.1 | 26.1 | .364 |

## The game

**Pitcher actions (8):** 4 pitch types × where he aims
- `in_zone` = Statcast zones 1–9
- `chase` = Statcast zones 11–14

**Batter actions (3):**
- `sit_fb`: looking fastball (FF, SI, FC)
- `sit_off`: looking offspeed (SL, ST, CU, CH, FS)
- `take`: not swinging

**Information:** both bots see only the count when choosing. The batter sees the pitch
(type + where it landed) only after it's thrown.

**Pitch results:** ball, called strike, whiff, foul, ball in play (out, 1B, 2B, 3B, HR).
4 balls = walk, 3 strikes = strikeout, a 2-strike foul leaves the count unchanged.

## Run values (2026 linear weights, relative to an out)

FanGraphs Guts! weight ÷ wOBAScale (1.238). Measuring relative to an out shifts values by
a constant but doesn't change equilibrium strategies, because every PA ends in exactly one
outcome. Value × 1.238 = wOBA, which is what we report.

| Event | Run value |
|---|---|
| Out / K | 0 |
| BB | 0.56 |
| HBP | 0.59 |
| 1B | 0.72 |
| 2B | 1.02 |
| 3B | 1.29 |
| HR | 1.66 |

## Method

1. **Data** (`pull_data.py`): every 2026 regular-season pitch for Schwarber (3,026), each
   pitcher vs. LHH (Misiorowski 1,498, Eovaldi 1,273, Griffin 761), and league-wide data.
2. **Outcome probabilities** (`outcomes.py`): for each pitcher × pitch × location, compute
   swing, whiff-per-swing, foul-per-contact, called-strike-per-take, and ball-in-play mix from
   the hitter, pitcher, and league data; shrink small samples toward league (30 pseudo-pitches);
   combine hitter and pitcher with log5 / odds ratio; apply the batter's guess.
3. **Solver** (`solver.py`): each count is an 8 × 3 zero-sum matrix game solved by LP
   (pitcher minimizes, batter maximizes). Backward induction from 3-2 to 0-0; two-strike
   counts are solved by fixed-point iteration because a foul returns to the same count.
4. **Validation** (`validate.py`): each pitcher's real pitch mix produces realistic K/BB/wOBA,
   confirming the outcome model.
5. **Experiments** (`simulate.py`): equilibrium vs. real tendencies, exploiting real
   tendencies, predictable pitcher, and tipping (batter sees the pitch).
6. **Bots** (`bots.py`): pitcher bots (equilibrium, real tendencies, predictable) vs. batter
   bots (equilibrium, naive, learner). The learner uses fictitious play: it tracks what the
   pitcher throws at each count and best-responds.
7. **Figures** (`plots.py`): slide graphics saved to `figures/`.

## Assumptions (tested where possible)

- Correct guess: whiff rate × 0.7, hit probabilities × 1.15
- Wrong guess: whiff rate × 1.4, hit probabilities × 0.85
- `take`: no swing; ball/strike based on real called-strike rates by location
- **Command accuracy 70%:** an aimed pitch lands in the other location 30% of the time
  (sensitivity checked at 60/70/80/100%)
- Shrinkage of 30 league pseudo-pitches per cell
- Only each pitcher's top 4 pitches vs. LHH; HBP folded into balls
- No pitch sequencing beyond the count

## Results (70% command)

**wOBA allowed to Schwarber:**

| Scenario | Misiorowski | Eovaldi | Griffin |
|---|---|---|---|
| Real 2026 tendencies (by count) | .203 | .302 | .303 |
| Real tendencies, batter exploits them | .255 | .328 | .316 |
| **Equilibrium** | **.170** | **.249** | **.248** |
| Predictable (always top pitch in zone) | .180 | .302 | .310 |
| Tipping (batter sees pitch) | .179 | .285 | .281 |

**Command sensitivity (equilibrium wOBA):**

| Command | Misiorowski | Eovaldi | Griffin |
|---|---|---|---|
| 100% | .126 | .221 | .200 |
| 80% | .157 | .239 | .231 |
| 70% | .170 | .249 | .248 |
| 60% | .196 | .265 | .272 |

**Bot tournament:** the equilibrium pitcher bot holds every batter bot, including the learner
after 2,000 at-bats, to the Nash value. The learner beats the real-tendency and predictable
pitcher bots (up to .310 vs. predictable Griffin).

## Limitations

- Guess multipliers and command accuracy are assumed, not measured
- Two locations only (no edge vs. heart of the zone)
- No pitch sequencing / setup effects beyond the count
- One hitter; some small samples (Griffin especially)
- Perfect-command equilibrium is unrealistically strong (few walks), which is why we model command

## How to run

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python src/pull_data.py              # download data (add --league for league data, ~30 min)
python src/outcomes.py               # outcome table -> data/outcomes.csv
python src/solver.py --test          # LP sanity check (should PASS)
python src/solver.py --accuracy 0.7  # equilibrium at every count
python src/validate.py               # real-mix validation + command sensitivity
python src/simulate.py               # experiments
python src/simulate.py --demo misiorowski --seed 10   # demo at-bat
python src/bots.py                   # bot tournament + learning curves (~1 min)
python src/plots.py                  # all figures
python src/plots.py --demo data/demo_misiorowski_seed10.csv
```

The processed data in `data/` is committed, so steps after `outcomes.py` run without
re-downloading anything. `league_2026.csv` is not committed (too large).

## Repo structure

```
data/          outcome tables, equilibrium results, experiments, tournament
data/raw/      Statcast downloads (league file not committed)
src/
  pull_data.py   Statcast download
  outcomes.py    outcome probabilities
  solver.py      LP per count + backward induction + command accuracy
  validate.py    real-mix validation, command sensitivity
  simulate.py    experiments + demo at-bats
  bots.py        pitcher/batter bots, tournament, learning batter
  plots.py       slide figures
figures/       PNGs for slides (demo/ = demo at-bat frames)
```

## Next steps

- Partner review of code and results
- Slides (12 min): rules → information structure → data → one count's equilibrium →
  backward induction → bots & tournament → demo → lessons & limitations
- Rehearse; both of us speak
