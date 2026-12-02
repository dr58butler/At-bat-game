"""
visualize.py
Pygame visualization of the at-bat game.

For every pitch:
  1. The pitcher's pitch (type + aimed location) is drawn from his equilibrium mix at the count.
  2. The pitch is animated toward the plate (and may miss its aim: command accuracy).
  3. The batter's action (sit_fb / sit_off / take) is drawn at random from HIS equilibrium
     mix at the count, shown as a spinner over the probability bar.
  4. The pitch result is sampled from data/outcomes.csv and the count is updated.

Both players choose simultaneously, so the batter's draw does not depend on the pitch.

Inputs (already committed in the repo):
    data/equilibrium_acc70.csv   mixed-strategy Nash equilibrium for every count
    data/outcomes.csv            pitch outcome probabilities

Usage:
    pip install pygame pandas numpy
    python src/visualize.py                      # Misiorowski, 70% command
    python src/visualize.py --pitcher eovaldi --seed 3

Controls:
    SPACE / click   throw next pitch        A   toggle auto-play
    1 / 2 / 3       switch pitcher          R   new at-bat
    +  /  -         animation speed         ESC quit
"""

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pygame

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

BATTER_ACTIONS = ["sit_fb", "sit_off", "take"]
BATTER_LABEL = {"sit_fb": "Sit fastball", "sit_off": "Sit offspeed", "take": "Take"}
PROB_COLS = ["p_ball", "p_called_strike", "p_whiff", "p_foul",
             "p_out", "p_1B", "p_2B", "p_3B", "p_HR"]
RESULTS = ["ball", "called_strike", "whiff", "foul", "out", "1B", "2B", "3B", "HR"]
RESULT_LABEL = {"ball": "BALL", "called_strike": "CALLED STRIKE", "whiff": "SWING AND MISS",
                "foul": "FOUL BALL", "out": "BALL IN PLAY: OUT", "1B": "SINGLE",
                "2B": "DOUBLE", "3B": "TRIPLE", "HR": "HOME RUN!"}
FINAL_LABEL = {"BB": "WALK", "K": "STRIKEOUT", "out": "OUT IN PLAY", "1B": "SINGLE",
               "2B": "DOUBLE", "3B": "TRIPLE", "HR": "HOME RUN"}
PITCH_NAME = {"FF": "Four-seam", "SI": "Sinker", "FC": "Cutter", "SL": "Slider",
              "ST": "Sweeper", "CU": "Curveball", "CH": "Changeup", "FS": "Splitter"}
FASTBALLS = {"FF", "SI", "FC"}
PITCH_COLOR = {"FF": (230, 70, 70), "SI": (240, 140, 60), "FC": (230, 190, 60),
               "SL": (70, 170, 230), "ST": (90, 120, 240), "CU": (170, 100, 230),
               "CH": (80, 200, 140), "FS": (70, 210, 200)}
# approximate speeds (mph) and break (dx, dy in zone-widths) just for animation flavor
PITCH_SPEED = {"FF": 97, "SI": 94, "FC": 91, "SL": 86, "ST": 82, "CU": 80, "CH": 85, "FS": 87}
PITCH_BREAK = {"FF": (0.0, -0.08), "SI": (0.15, 0.10), "FC": (-0.12, 0.05), "SL": (-0.35, 0.20),
               "ST": (-0.6, 0.12), "CU": (-0.12, 0.65), "CH": (0.2, 0.30), "FS": (0.08, 0.45)}
PITCHER_INFO = {"misiorowski": ("Jacob Misiorowski", "MIL"), "eovaldi": ("Nathan Eovaldi", "TEX"),
                "griffin": ("Foster Griffin", "CLE")}

# colours
BG = (18, 24, 38)
PANEL = (28, 36, 56)
INK = (235, 240, 250)
DIM = (140, 152, 175)
GRASS = (34, 80, 52)
ACCENT = (255, 205, 80)
GOOD = (90, 210, 130)
BAD = (240, 90, 90)

W, H = 1180, 720


# ----------------------------------------------------------------------------
# Game model: equilibrium strategies + outcome sampling
# ----------------------------------------------------------------------------
class Model:
    def __init__(self, pitcher: str, accuracy: float, rng):
        self.pitcher = pitcher
        self.accuracy = accuracy
        self.rng = rng
        eq = pd.read_csv(DATA / "equilibrium_acc70.csv")
        eq = eq[eq["pitcher"] == pitcher]
        out = pd.read_csv(DATA / "outcomes.csv")
        out = out[out["pitcher"] == pitcher]
        self.table = out.set_index(["pitch_type", "location", "batter_action"])
        self.strat = {}
        for count, g in eq.groupby("count"):
            p = g[g["player"] == "pitcher"]
            b = g[g["player"] == "batter"].set_index("action")["prob"]
            actions = [tuple(a.split("_", 1)) for a in p["action"]]   # (pitch, "in_zone"/"chase")
            self.strat[count] = (actions, p["prob"].to_numpy(float),
                                 np.array([b[a] for a in BATTER_ACTIONS], float))

    def mix(self, count):
        return self.strat[count]

    def draw_pitch(self, count):
        actions, x, _ = self.strat[count]
        i = self.rng.choice(len(actions), p=x / x.sum())
        pt, aim = actions[i]
        other = "chase" if aim == "in_zone" else "in_zone"
        landed = aim if self.rng.random() < self.accuracy else other
        return pt, aim, landed

    def draw_batter(self, count):
        _, _, y = self.strat[count]
        u = self.rng.random()
        j = int(np.searchsorted(np.cumsum(y / y.sum()), u, side="right"))
        return BATTER_ACTIONS[min(j, 2)], u

    def draw_result(self, pt, landed, act):
        probs = self.table.loc[(pt, landed, act), PROB_COLS].to_numpy(float)
        return RESULTS[self.rng.choice(len(RESULTS), p=probs / probs.sum())]


# ----------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------
def txt(surf, font, s, pos, color=INK, anchor="topleft"):
    img = font.render(s, True, color)
    r = img.get_rect(**{anchor: pos})
    surf.blit(img, r)
    return r


def lerp(a, b, t):
    return a + (b - a) * t


def ease(t):
    return t * t * (3 - 2 * t)


class App:
    # strike-zone geometry (catcher's view)
    ZX, ZY, ZW, ZH = 330, 330, 150, 190      # zone rect (x, y, w, h)
    RELEASE = (405, 135)                     # where the pitch starts on screen

    def __init__(self, pitcher, accuracy, seed, auto=False, speed=1.0):
        pygame.init()
        self.screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("At-Bat Game: Nash equilibrium visualizer")
        self.clock = pygame.time.Clock()
        self.f_s = pygame.font.SysFont("dejavusans,arial", 14)
        self.f_m = pygame.font.SysFont("dejavusans,arial", 18)
        self.f_b = pygame.font.SysFont("dejavusans,arial", 26, bold=True)
        self.f_xl = pygame.font.SysFont("dejavusans,arial", 44, bold=True)
        self.rng = np.random.default_rng(seed)
        self.accuracy = accuracy
        self.auto = auto
        self.speed = speed
        self.history = []       # list of (count, pitch, landed, batter, result)
        self.tally = {}         # final outcomes across at-bats
        self.set_pitcher(pitcher)

    # ---- state --------------------------------------------------------
    def set_pitcher(self, pitcher):
        self.pitcher = pitcher
        self.model = Model(pitcher, self.accuracy, self.rng)
        self.tally = {}
        self.new_at_bat()

    def new_at_bat(self):
        self.balls = self.strikes = 0
        self.history = []
        self.final = None
        self.phase = "ready"    # ready -> pitch -> spin -> result -> (ready | done)
        self.t = 0.0
        self.cur = None
        self.banner = ""
        self.timer = 0.0

    @property
    def count(self):
        return f"{self.balls}-{self.strikes}"

    def throw(self):
        pt, aim, landed = self.model.draw_pitch(self.count)
        act, u = self.model.draw_batter(self.count)
        self.cur = {"count": self.count, "pt": pt, "aim": aim, "landed": landed,
                    "act": act, "u": u, "result": None, "end": None}
        # target point inside / outside the zone (relative coordinates, zone = [0,1]^2)
        r = self.rng
        if landed == "in_zone":
            tx, ty = r.uniform(0.12, 0.88), r.uniform(0.12, 0.88)
        else:
            while True:
                tx, ty = r.uniform(-0.35, 1.35), r.uniform(-0.3, 1.4)
                if not (0 <= tx <= 1 and 0 <= ty <= 1):
                    break
        self.cur["target"] = (tx, ty)
        if aim == "in_zone":
            self.cur["aim_pt"] = (r.uniform(0.2, 0.8), r.uniform(0.2, 0.8))
        else:
            self.cur["aim_pt"] = (float(r.choice([-0.18, 1.18])), r.uniform(0.1, 0.9))
        self.phase, self.t = "pitch", 0.0

    def resolve(self):
        c = self.cur
        c["result"] = self.model.draw_result(c["pt"], c["landed"], c["act"])
        res, end = c["result"], None
        if res == "ball":
            self.balls += 1
            end = "BB" if self.balls == 4 else None
        elif res in ("called_strike", "whiff"):
            self.strikes += 1
            end = "K" if self.strikes == 3 else None
        elif res == "foul":
            self.strikes = min(self.strikes + 1, 2)
        else:
            end = res
        c["end"] = end
        self.history.append(c)
        if end:
            self.final = end
            self.tally[end] = self.tally.get(end, 0) + 1

    # ---- update -------------------------------------------------------
    def update(self, dt):
        dt *= self.speed
        self.t += dt
        if self.phase == "ready":
            if self.auto and self.t > 0.5:
                self.throw()
        elif self.phase == "pitch":
            if self.t >= 0.95:
                self.phase, self.t = "spin", 0.0
        elif self.phase == "spin":
            if self.t >= 1.6:
                self.resolve()
                self.phase, self.t = "result", 0.0
        elif self.phase == "result":
            if self.t >= (1.8 if self.final else 1.1) and self.auto:
                if self.final:
                    self.new_at_bat()
                else:
                    self.phase, self.t = "ready", 0.0
        # in manual mode the user advances with SPACE

    def advance(self):
        if self.phase == "ready":
            self.throw()
        elif self.phase == "result" and self.t > 0.25:
            if self.final:
                self.new_at_bat()
            else:
                self.phase, self.t = "ready", 0.0

    # ---- drawing ------------------------------------------------------
    def zone_pt(self, rel):
        return (self.ZX + rel[0] * self.ZW, self.ZY + rel[1] * self.ZH)

    def draw_field(self, s):
        pygame.draw.rect(s, GRASS, (30, 90, 750, 600), border_radius=14)
        # mound-to-plate perspective stripe
        pygame.draw.polygon(s, (150, 112, 70), [(380, 120), (430, 120), (560, 640), (250, 640)])
        pygame.draw.ellipse(s, (176, 134, 88), (370, 112, 70, 22))
        # plate
        pygame.draw.polygon(s, (240, 240, 240), [(355, 600), (455, 600), (465, 620), (405, 640), (345, 620)])
        # batter (lefty stands on the right side of the plate from catcher's view = 3rd-base side)
        bx = 565
        pygame.draw.circle(s, (230, 190, 150), (bx, 300), 17)
        pygame.draw.rect(s, (200, 40, 50), (bx - 22, 318, 44, 80), border_radius=8)
        pygame.draw.rect(s, (60, 60, 80), (bx - 20, 398, 18, 84), border_radius=4)
        pygame.draw.rect(s, (60, 60, 80), (bx + 2, 398, 18, 84), border_radius=4)
        pygame.draw.line(s, (200, 160, 100), (bx - 18, 330), (bx - 70, 262), 7)
        txt(s, self.f_s, "Schwarber (L)", (bx, 490), INK, "midtop")
        # strike zone
        zr = pygame.Rect(self.ZX, self.ZY, self.ZW, self.ZH)
        pygame.draw.rect(s, (255, 255, 255), zr, 2)
        for i in (1, 2):
            pygame.draw.line(s, (255, 255, 255, 80), (zr.x + i * zr.w / 3, zr.y), (zr.x + i * zr.w / 3, zr.bottom), 1)
            pygame.draw.line(s, (255, 255, 255, 80), (zr.x, zr.y + i * zr.h / 3), (zr.right, zr.y + i * zr.h / 3), 1)
        # pitcher
        name, team = PITCHER_INFO[self.pitcher]
        pygame.draw.circle(s, (230, 190, 150), (405, 96), 14)
        txt(s, self.f_s, f"{name} ({team})", (428, 96), INK, "midleft")

    def ball_position(self, c, t):
        """Ball center and radius at normalised flight time t in [0,1]."""
        tx, ty = c["target"]
        bx, by = PITCH_BREAK[c["pt"]]
        # movement builds late in the flight
        end = self.zone_pt((tx, ty))
        # path starts from release, ends at target; break adds a deviation that vanishes at t=1
        x = lerp(self.RELEASE[0], end[0], t) + bx * 60 * math.sin(math.pi * t) * (1 - t) * 2
        y = lerp(self.RELEASE[1], end[1], t ** 1.6) + by * 60 * math.sin(math.pi * t) * (1 - t) * 2
        r = lerp(4, 12, t ** 1.4)
        return x, y, r

    def draw_pitch(self, s):
        c = self.cur
        if not c:
            return
        col = PITCH_COLOR[c["pt"]]
        # aim marker
        ap = self.zone_pt(c["aim_pt"])
        if self.phase in ("pitch", "spin", "result"):
            pygame.draw.line(s, ACCENT, (ap[0] - 8, ap[1] - 8), (ap[0] + 8, ap[1] + 8), 2)
            pygame.draw.line(s, ACCENT, (ap[0] - 8, ap[1] + 8), (ap[0] + 8, ap[1] - 8), 2)
        if self.phase == "pitch":
            t = min(self.t / 0.9, 1.0)
            for k in range(1, 6):         # motion trail
                tk = max(t - 0.03 * k, 0)
                x, y, r = self.ball_position(c, tk)
                pygame.draw.circle(s, tuple(int(v * (1 - 0.15 * k)) for v in col), (x, y), max(int(r * 0.8), 2))
            x, y, r = self.ball_position(c, t)
            pygame.draw.circle(s, (250, 250, 250), (x, y), r)
            pygame.draw.circle(s, col, (x, y), r, 3)
        elif self.phase in ("spin", "result"):
            x, y, r = self.ball_position(c, 1.0)
            if c["result"] in ("out", "1B", "2B", "3B", "HR"):
                tt = min(self.t / 0.8, 1.0) if self.phase == "result" else 0
                x += tt * 150
                y -= tt * 230 * (1 if c["result"] == "HR" else 0.5)
                r *= max(1 - 0.4 * tt, 0.5)
            pygame.draw.circle(s, (250, 250, 250), (x, y), r)
            pygame.draw.circle(s, col, (x, y), r, 3)
            if c["landed"] != c["aim"]:
                txt(s, self.f_s, "MISSED LOCATION", (self.ZX + self.ZW / 2, self.ZY + self.ZH + 18), BAD, "midtop")

    def draw_bars(self, s):
        """Right panel: both mixed strategies at the current count."""
        px = 800
        pygame.draw.rect(s, PANEL, (px, 90, 350, 600), border_radius=14)
        actions, x, y = self.model.mix(self.count)
        c = self.cur
        txt(s, self.f_b, f"Equilibrium @ {self.count}", (px + 18, 102), ACCENT)

        # pitcher mix (only actions with positive probability)
        txt(s, self.f_m, "Pitcher mix", (px + 18, 148), DIM)
        order = sorted(range(len(actions)), key=lambda i: -x[i])
        yy = 176
        shown = 0
        for i in order:
            if x[i] < 0.0005:
                continue
            pt, loc = actions[i]
            chosen = c and self.phase != "ready" and c["pt"] == pt and c["aim"] == loc
            self.bar(s, px + 18, yy, 314, x[i], PITCH_COLOR[pt],
                     f"{pt} {PITCH_NAME[pt]} ({'zone' if loc == 'in_zone' else 'chase'})", chosen)
            yy += 40
            shown += 1

        # batter mix
        yy = max(yy + 16, 300)
        txt(s, self.f_m, "Batter mix (his draw)", (px + 18, yy), DIM)
        yy += 28
        cols = {"sit_fb": (230, 90, 90), "sit_off": (80, 170, 230), "take": (170, 170, 190)}
        for j, a in enumerate(BATTER_ACTIONS):
            chosen = c and self.phase in ("result",) and c["act"] == a
            self.bar(s, px + 18, yy, 314, y[j], cols[a], BATTER_LABEL[a], chosen)
            yy += 40

        # spinner: one bar split by probability, marker sweeps to the drawn u
        yy += 8
        txt(s, self.f_s, "Random draw u over the batter mix", (px + 18, yy), DIM)
        yy += 24
        bx0, bw = px + 18, 314
        pos = bx0
        for j, a in enumerate(BATTER_ACTIONS):
            w = bw * y[j]
            if w > 0.5:
                pygame.draw.rect(s, cols[a], (pos, yy, w, 26))
                if w > 44:
                    txt(s, self.f_s, f"{y[j]:.0%}", (pos + w / 2, yy + 13), (15, 20, 30), "center")
            pos += w
        pygame.draw.rect(s, INK, (bx0, yy, bw, 26), 2)
        if c and self.phase in ("spin", "result"):
            tt = ease(min(self.t / 1.3, 1.0)) if self.phase == "spin" else 1.0
            # wobble back and forth, settling on u
            sweep = c["u"] + (1 - tt) * 0.5 * math.cos(tt * 14) * (1 - tt)
            sweep = min(max(sweep, 0), 1) if self.phase == "spin" else c["u"]
            mx = bx0 + bw * sweep
            pygame.draw.polygon(s, ACCENT, [(mx, yy - 4), (mx - 7, yy - 16), (mx + 7, yy - 16)])
            pygame.draw.line(s, ACCENT, (mx, yy - 4), (mx, yy + 30), 2)
            if self.phase == "result" or tt >= 1:
                txt(s, self.f_s, f"u = {c['u']:.3f}  ->  {BATTER_LABEL[c['act']]}", (bx0, yy + 38), ACCENT)
        yy += 78
        txt(s, self.f_s, "Simultaneous game: batter never sees the pitch.", (px + 18, yy), DIM)

    def bar(self, s, x, y, w, p, color, label, chosen):
        pygame.draw.rect(s, (14, 18, 30), (x, y, w, 30), border_radius=6)
        dark = tuple(int(v * 0.62) for v in color)
        pygame.draw.rect(s, dark, (x, y, max(w * p, 0), 30), border_radius=6)
        txt(s, self.f_s, label, (x + 8, y + 15), INK, "midleft")
        txt(s, self.f_s, f"{p:.1%}", (x + w - 8, y + 15), INK, "midright")
        if chosen:
            pygame.draw.rect(s, ACCENT, (x - 3, y - 3, w + 6, 36), 3, border_radius=8)

    def draw_hud(self, s):
        name, team = PITCHER_INFO[self.pitcher]
        txt(s, self.f_b, "AT-BAT GAME  |  Mixed-strategy Nash equilibrium", (30, 24), INK)
        txt(s, self.f_s, f"{name} vs Kyle Schwarber   command {self.accuracy:.0%}   speed x{self.speed:.1f}"
                         f"   {'AUTO' if self.auto else 'MANUAL'}", (30, 58), DIM)
        # count box
        pygame.draw.rect(s, PANEL, (46, 108, 170, 120), border_radius=10)
        txt(s, self.f_m, "COUNT", (131, 112), DIM, "midtop")
        txt(s, self.f_xl, self.count, (131, 132), INK, "midtop")
        for i in range(4):
            pygame.draw.circle(s, GOOD if i < self.balls else (50, 60, 80), (84 + i * 22, 190), 7)
        for i in range(3):
            pygame.draw.circle(s, BAD if i < self.strikes else (50, 60, 80), (84 + i * 22, 212), 7)
        txt(s, self.f_s, "B", (56, 190), DIM, "midleft")
        txt(s, self.f_s, "S", (56, 212), DIM, "midleft")
        # pitch info
        c = self.cur
        if c and self.phase != "ready":
            col = PITCH_COLOR[c["pt"]]
            pygame.draw.rect(s, PANEL, (46, 244, 230, 96), border_radius=10)
            txt(s, self.f_b, f"{c['pt']}  {PITCH_NAME[c['pt']]}", (58, 248), col)
            txt(s, self.f_m, f"{PITCH_SPEED[c['pt']]} mph", (58, 284), INK)
            txt(s, self.f_s, f"aimed {c['aim'].replace('_', ' ')}  /  landed {c['landed'].replace('_', ' ')}",
                (58, 312), DIM)
        # result banner
        if self.phase == "result" and c:
            msg = RESULT_LABEL[c["result"]]
            col = GOOD if c["result"] in ("ball", "1B", "2B", "3B", "HR") else BAD
            txt(s, self.f_b, msg, (405, 560), col, "midtop")
            txt(s, self.f_m, f"Batter chose: {BATTER_LABEL[c['act']]}", (405, 592), INK, "midtop")
            if self.final:
                txt(s, self.f_xl, FINAL_LABEL[self.final], (405, 440), ACCENT, "center")
        if self.phase == "ready" and not self.auto:
            txt(s, self.f_m, "Press SPACE to throw the pitch", (405, 560), ACCENT, "midtop")
        # pitch log
        yy = 360
        txt(s, self.f_s, "Pitch log", (46, yy), DIM)
        for e in self.history[-6:]:
            yy += 20
            txt(s, self.f_s, f"{e['count']}  {e['pt']}  {BATTER_LABEL[e['act']][:10]:10s} {e['result']}",
                (46, yy), PITCH_COLOR[e["pt"]])
        # tally
        if self.tally:
            tl = "  ".join(f"{k}:{v}" for k, v in sorted(self.tally.items()))
            txt(s, self.f_s, f"At-bat results: {tl}", (30, 696), DIM)
        txt(s, self.f_s, "SPACE next  A auto  1/2/3 pitcher  R reset  +/- speed", (1150, 696), DIM, "topright")

    def draw(self):
        s = self.screen
        s.fill(BG)
        self.draw_field(s)
        self.draw_pitch(s)
        self.draw_hud(s)
        self.draw_bars(s)
        pygame.display.flip()

    # ---- main loop ----------------------------------------------------
    def run(self):
        order = ["misiorowski", "eovaldi", "griffin"]
        while True:
            dt = self.clock.tick(60) / 1000
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    return
                if ev.type == pygame.MOUSEBUTTONDOWN:
                    self.advance()
                if ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        return
                    if ev.key == pygame.K_SPACE:
                        self.advance()
                    elif ev.key == pygame.K_a:
                        self.auto = not self.auto
                    elif ev.key == pygame.K_r:
                        self.new_at_bat()
                    elif ev.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                        self.set_pitcher(order[ev.key - pygame.K_1])
                    elif ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        self.speed = min(self.speed * 1.25, 4)
                    elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        self.speed = max(self.speed / 1.25, 0.25)
            self.update(dt)
            self.draw()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pitcher", default="misiorowski", choices=list(PITCHER_INFO))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--auto", action="store_true", help="start in auto-play")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--accuracy", type=float, default=0.7,
                    help="must match the equilibrium file (data/equilibrium_acc70.csv = 0.7)")
    ap.add_argument("--screenshots", metavar="DIR",
                    help="headless: play one at-bat and save frames to DIR, then exit")
    a = ap.parse_args()

    if a.screenshots:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    app = App(a.pitcher, a.accuracy, a.seed, a.auto, a.speed)

    if a.screenshots:
        out = Path(a.screenshots)
        out.mkdir(parents=True, exist_ok=True)
        n, last = 0, None
        while True:
            app.update(1 / 30)
            if app.phase == "ready":
                app.throw()
            if app.phase == "result" and app.t > 0.9:
                if app.final:
                    app.draw()
                    pygame.image.save(app.screen, str(out / f"frame_{n:03d}.png"))
                    break
                app.phase, app.t = "ready", 0.0
            # save a frame in the flight, in the spin, and at the result of each pitch
            key = (len(app.history), app.phase)
            if key != last and app.phase in ("pitch", "spin", "result"):
                pass
            if app.phase in ("pitch", "spin", "result") and abs((app.t * 30) % 12) < 1 and key != last:
                app.draw()
                pygame.image.save(app.screen, str(out / f"frame_{n:03d}.png"))
                n += 1
                last = key
        print(f"saved {n + 1} frames to {out}")
        return
    app.run()


if __name__ == "__main__":
    main()
