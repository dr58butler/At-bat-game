"""
plots.py
Slide figures for the at-bat game. Saves PNGs to figures/.

    fig_count_values.png    value of every count (as wOBA), per pitcher
    fig_mix_by_count.png    equilibrium pitch-type mix at every count, per pitcher
    fig_tournament.png      bot tournament: pitcher bot x batter bot wOBA grids
    fig_learning_curve.png  learning batter's wOBA vs. at-bats, per pitcher bot
    fig_experiments.png     the five scenarios side by side
    fig_command.png         equilibrium value vs. command accuracy
    demo/pitch_N.png        one frame per pitch of a demo at-bat

Usage:
    python src/plots.py                                        # all figures
    python src/plots.py --demo data/demo_misiorowski_seed10.csv
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
WOBA_SCALE = 1.238

PITCHERS = ["misiorowski", "eovaldi", "griffin"]
NAMES = {"misiorowski": "Misiorowski", "eovaldi": "Eovaldi", "griffin": "Griffin"}

# Colors (validated reference palette, light mode)
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PITCH_COLORS = {"FF": SERIES[0], "FC": SERIES[1], "CU": SERIES[2], "SL": SERIES[3],
                "FS": SERIES[4], "ST": SERIES[5], "SI": SERIES[6]}
PITCH_NAMES = {"FF": "Four-seam", "FC": "Cutter", "CU": "Curveball", "SL": "Slider",
               "FS": "Splitter", "ST": "Sweeper", "SI": "Sinker"}
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
HIGHLIGHT = SERIES[0]
MUTED = "#c7c7c7"

plt.rcParams.update({
    "font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.dpi": 200,
    "axes.spines.top": False, "axes.spines.right": False,
})


def first_existing(*names):
    for n in names:
        if (DATA / n).exists():
            return DATA / n
    raise FileNotFoundError(f"None of {names} found in data/ -- run the earlier scripts first")


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved figures/{name}")


def dodge(ys, min_gap):
    """Spread label positions apart so stacked end-labels don't collide."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for k in range(1, len(order)):
        prev, cur = order[k - 1], order[k]
        if out[cur] - out[prev] < min_gap:
            out[cur] = out[prev] + min_gap
    return out


def text_on(value, vmin, vmax):
    """Dark text on light cells, white on dark cells."""
    return "white" if (value - vmin) / max(vmax - vmin, 1e-9) > 0.55 else TEXT


# ----------------------------------------------------------------------------
def fig_count_values():
    df = pd.read_csv(first_existing("count_values_acc70.csv", "count_values.csv"))
    df["woba"] = df["value"] * WOBA_SCALE
    vmin, vmax = df["woba"].min(), df["woba"].max()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, p in zip(axes, PITCHERS):
        grid = np.zeros((4, 3))
        for r in df[df["pitcher"] == p].itertuples():
            grid[r.balls, r.strikes] = r.woba
        ax.imshow(grid, cmap=BLUES, vmin=vmin, vmax=vmax)
        for b in range(4):
            for s in range(3):
                ax.text(s, b, f"{grid[b, s]:.3f}".lstrip("0"), ha="center", va="center",
                        fontsize=12, color=text_on(grid[b, s], vmin, vmax))
        ax.set_xticks(range(3), ["0", "1", "2"])
        ax.set_yticks(range(4), ["0", "1", "2", "3"])
        ax.set_xlabel("Strikes")
        ax.set_ylabel("Balls")
        ax.set_title(NAMES[p])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("What each count is worth to Schwarber (equilibrium wOBA from that count)",
                 fontsize=15, fontweight="bold", y=1.03)
    save(fig, "fig_count_values.png")


def fig_mix_by_count():
    df = pd.read_csv(first_existing("equilibrium_acc70.csv", "equilibrium.csv"))
    df = df[df["player"] == "pitcher"].copy()
    df["pitch_type"] = df["action"].str.split("_").str[0]
    order = [f"{b}-{s}" for s in range(3) for b in range(4)]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for ax, p in zip(axes, PITCHERS):
        mix = (df[df["pitcher"] == p].groupby(["count", "pitch_type"])["prob"].sum()
               .unstack(fill_value=0).reindex(order))
        mix = mix[mix.sum().sort_values(ascending=False).index]
        mix = mix.loc[:, mix.max() > 0.005]
        bottom = np.zeros(len(order))
        for pt in mix.columns:
            vals = mix[pt].to_numpy()
            ax.bar(range(len(order)), vals, bottom=bottom, width=0.72,
                   color=PITCH_COLORS.get(pt, MUTED), edgecolor=SURFACE, linewidth=2,
                   label=PITCH_NAMES.get(pt, pt))
            bottom += vals
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.set_title(NAMES[p], loc="left")
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=10)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[-1].set_xticks(range(len(order)), order)
    axes[-1].set_xlabel("Count (balls-strikes)")
    fig.suptitle("Equilibrium pitch mix at every count", fontsize=15, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_mix_by_count.png")


def fig_tournament():
    df = pd.read_csv(first_existing("tournament.csv"))
    rows = ["equilibrium", "real tendencies", "predictable"]
    cols = ["equilibrium", "naive", "learner (after training)"]
    vmin, vmax = df["woba"].min(), df["woba"].max()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"wspace": 0.08})
    for ax, p in zip(axes, PITCHERS):
        g = df[df["pitcher"] == p].pivot(index="pitcher_bot", columns="batter_bot",
                                         values="woba").loc[rows, cols].to_numpy()
        ax.imshow(g, cmap=BLUES, vmin=vmin, vmax=vmax)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{g[i, j]:.3f}".lstrip("0"), ha="center", va="center",
                        fontsize=13, color=text_on(g[i, j], vmin, vmax))
        ax.set_xticks(range(3), ["Equilibrium", "Naive", "Learner"])
        ax.set_yticks(range(3), ["Equilibrium", "Real tendencies", "Predictable"]
                      if p == PITCHERS[0] else [""] * 3)
        ax.set_xlabel("Batter bot")
        if p == PITCHERS[0]:
            ax.set_ylabel("Pitcher bot")
        ax.set_title(NAMES[p])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("Bot tournament: Schwarber's wOBA in every pitcher-bot vs. batter-bot matchup",
                 fontsize=15, fontweight="bold", y=1.03)
    save(fig, "fig_tournament.png")


def fig_learning_curve():
    df = pd.read_csv(first_existing("learning_curve.csv"))
    nash = pd.read_csv(first_existing("count_values_acc70.csv", "count_values.csv"))
    bots = ["equilibrium", "real tendencies", "predictable"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, p in zip(axes, PITCHERS):
        v0 = nash[(nash["pitcher"] == p) & (nash["count"] == "0-0")]["value"].iloc[0] * WOBA_SCALE
        ax.axhline(v0, color=TEXT2, linestyle="--", linewidth=1.2)
        ax.text(0, v0, " Nash value", va="bottom", ha="left", fontsize=10, color=TEXT2)
        ends = []
        for color, bot in zip(SERIES, bots):
            d = df[(df["pitcher"] == p) & (df["pitcher_bot"] == bot)]
            ax.plot(d["at_bats"], d["woba"], color=color, linewidth=2, label=bot)
            ends.append(d["woba"].iloc[-1])
        lo = min(df[df["pitcher"] == p]["woba"].min(), v0)
        hi = max(df[df["pitcher"] == p]["woba"].max(), v0)
        pad = (hi - lo) * 0.15 + 0.005
        ax.set_ylim(lo - pad, hi + pad)
        for y, bot in zip(dodge(ends, (hi - lo + 2 * pad) * 0.07), bots):
            ax.text(df["at_bats"].max() * 1.03, y, bot, color=TEXT, fontsize=10, va="center")
        ax.set_title(NAMES[p])
        ax.set_xlabel("At-bats the learner has seen")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_xlim(0, df["at_bats"].max() * 1.35)
    axes[0].set_ylabel("Learner's wOBA")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [f"vs. {l} pitcher bot" for l in labels], loc="upper center",
               ncol=3, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("A learning batter exploits habits, but can't beat the equilibrium pitcher",
                 fontsize=15, fontweight="bold", y=1.1)
    fig.tight_layout()
    save(fig, "fig_learning_curve.png")


def fig_experiments():
    df = pd.read_csv(first_existing("experiments.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True)
    for ax, p in zip(axes, PITCHERS):
        d = df[df["pitcher"] == p].iloc[::-1]
        labels = [s.replace("predictable (always ", "predictable (").replace(" in zone)", ")")
                  for s in d["scenario"]]
        colors = [HIGHLIGHT if s == "equilibrium" else MUTED for s in d["scenario"]]
        ax.barh(range(len(d)), d["woba"], color=colors, height=0.62)
        for i, v in enumerate(d["woba"]):
            ax.text(v + 0.004, i, f"{v:.3f}".lstrip("0"), va="center", fontsize=11)
        ax.set_yticks(range(len(d)), labels if p == PITCHERS[0] else [""] * len(d))
        ax.set_title(NAMES[p])
        ax.set_xlabel("Schwarber's wOBA")
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_xlim(0, df["woba"].max() * 1.15)
    fig.suptitle("Equilibrium (blue) vs. other strategies", fontsize=15, fontweight="bold", y=1.03)
    save(fig, "fig_experiments.png")


def fig_command():
    df = pd.read_csv(first_existing("validation.csv"))
    fig, ax = plt.subplots(figsize=(9, 5.2))
    labels = []
    for color, p in zip(SERIES, PITCHERS):
        d = df[(df["pitcher"] == p) & df["scenario"].str.startswith("equilibrium")].copy()
        d["acc"] = d["scenario"].str.extract(r"(\d+)%").astype(float)
        d = d.sort_values("acc")
        ax.plot(d["acc"], d["woba"], color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, label=f"{NAMES[p]}: equilibrium")
        real = df[(df["pitcher"] == p) & (df["scenario"] == "real mix")]["woba"].iloc[0]
        ax.hlines(real, 58, 100, color=color, linestyle=":", linewidth=1.5)
        labels += [(real, f"{NAMES[p]} real mix"), (d["woba"].iloc[-1], f"{NAMES[p]} equilibrium")]
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.08)
    ys = dodge([y for y, _ in labels], (hi - lo) * 0.06)
    for y, (_, t) in zip(ys, labels):
        ax.text(101.5, y, t, color=TEXT, fontsize=10, va="center")
    ax.set_xlim(58, 120)
    ax.set_xticks([60, 70, 80, 90, 100], ["60%", "70%", "80%", "90%", "100%"])
    ax.set_xlabel("Command accuracy (how often the pitch lands where aimed)")
    ax.set_ylabel("Schwarber's wOBA")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=3)
    ax.set_title("Better command makes game-theory pitching worth more\n"
                 "(solid = equilibrium, dotted = real pitch mix)", loc="left")
    save(fig, "fig_command.png")


# ----------------------------------------------------------------------------
# Demo frames
# ----------------------------------------------------------------------------
def draw_zone(ax, landed, pitch_type, rng):
    # strike zone 3x3 inside a larger chase area (catcher's view)
    ax.add_patch(Rectangle((-1.6, -1.6), 3.2, 3.2, fill=False, edgecolor=MUTED,
                           linestyle="--", linewidth=1.2))
    ax.add_patch(Rectangle((-1, -1), 2, 2, fill=False, edgecolor=TEXT2, linewidth=2))
    for t in (-1 / 3, 1 / 3):
        ax.plot([t, t], [-1, 1], color=GRID, linewidth=1)
        ax.plot([-1, 1], [t, t], color=GRID, linewidth=1)
    if landed == "in_zone":
        x, y = rng.uniform(-0.8, 0.8, 2)
    else:
        while True:
            x, y = rng.uniform(-1.45, 1.45, 2)
            if max(abs(x), abs(y)) > 1.15:
                break
    ax.add_patch(plt.Circle((x, y), 0.17, color=PITCH_COLORS.get(pitch_type, HIGHLIGHT),
                            ec=SURFACE, lw=2, zorder=5))
    ax.text(x, y, pitch_type, ha="center", va="center", color="white", fontsize=9,
            fontweight="bold", zorder=6)
    ax.text(0, -1.9, "catcher's view  ·  dashed = chase area", ha="center", fontsize=9, color=TEXT2)
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-2.05, 1.8)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_bars(ax, labels, probs, chosen, title):
    colors = [HIGHLIGHT if l == chosen else MUTED for l in labels]
    y = np.arange(len(labels))[::-1]
    ax.barh(y, probs, color=colors, height=0.6)
    for yi, p, l in zip(y, probs, labels):
        ax.text(p + 0.02, yi, f"{p:.0%}", va="center", fontsize=10,
                fontweight="bold" if l == chosen else "normal")
    ax.set_yticks(y, labels, fontsize=10)
    ax.set_xlim(0, 1.15)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc="left", fontsize=12)


def demo_frames(path: Path):
    df = pd.read_csv(path)
    out = FIG / "demo"
    out.mkdir(parents=True, exist_ok=True)
    pitcher = path.stem.split("_")[1]
    rng = np.random.default_rng(0)
    p_cols = [c for c in df.columns if c.startswith("P_")]
    b_cols = [c for c in df.columns if c.startswith("B_")]
    result_names = {"ball": "Ball", "called_strike": "Called strike", "whiff": "Swinging strike",
                    "foul": "Foul", "out": "Out", "1B": "Single", "2B": "Double",
                    "3B": "Triple", "HR": "Home run"}

    for r in df.itertuples():
        row = df.loc[r.Index]
        fig = plt.figure(figsize=(13, 6))
        gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.3], height_ratios=[1.6, 1],
                              wspace=0.35, hspace=0.45)
        draw_zone(fig.add_subplot(gs[:, 0]), row["landed"], row["pitch_type"], rng)

        p_labels = [c[2:].replace("_in_zone", " zone").replace("_chase", " chase") for c in p_cols]
        chosen_p = f"{row['pitch_type']} {'zone' if row['aimed'] == 'in_zone' else 'chase'}"
        draw_bars(fig.add_subplot(gs[0, 1]), p_labels, [row[c] for c in p_cols], chosen_p,
                  "Pitcher bot's mix at this count (blue = drawn)")
        b_labels = ["Sit fastball", "Sit offspeed", "Take"]
        chosen_b = {"sit_fb": "Sit fastball", "sit_off": "Sit offspeed", "take": "Take"}[row["batter_action"]]
        draw_bars(fig.add_subplot(gs[1, 1]), b_labels, [row[c] for c in b_cols], chosen_b,
                  "Batter bot's mix (blue = drawn)")

        miss = "  (aimed " + ("in zone" if row["aimed"] == "in_zone" else "out of zone") + \
               ", missed)" if row["aimed"] != row["landed"] else ""
        fig.suptitle(f"{NAMES.get(pitcher, pitcher)} vs. Schwarber   ·   Pitch {row['pitch_num']}"
                     f"   ·   Count {row['count']}", fontsize=16, fontweight="bold", x=0.05, ha="left")
        fig.text(0.05, 0.9, f"{PITCH_NAMES.get(row['pitch_type'], row['pitch_type'])}, "
                 f"{'in the zone' if row['landed'] == 'in_zone' else 'out of the zone'}{miss}"
                 f"   →   {result_names.get(row['result'], row['result'])}"
                 f"   →   {row['new_count'] if '-' in str(row['new_count']) else 'At-bat over: ' + result_names.get(row['new_count'], row['new_count'])}",
                 fontsize=13, color=TEXT2)
        name = f"pitch_{row['pitch_num']}.png"
        fig.savefig(out / name, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved figures/demo/{name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", help="demo CSV from simulate.py --demo")
    args = parser.parse_args()
    if args.demo:
        demo_frames(ROOT / args.demo)
        return
    print("Making figures ...")
    for f in [fig_count_values, fig_mix_by_count, fig_tournament, fig_learning_curve,
              fig_experiments, fig_command]:
        try:
            f()
        except FileNotFoundError as e:
            print(f"  skipped {f.__name__}: {e}")
    demos = sorted(DATA.glob("demo_*.csv"))
    if demos:
        demo_frames(demos[-1])


if __name__ == "__main__":
    main()
