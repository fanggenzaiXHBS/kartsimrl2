"""Render a top-down replay video (MP4) from the dumped .ksv trace."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
FPS = 15
SCALE = 2.0
CENTER_X, CENTER_Y = W * 0.42, H * 0.60
BG = (14, 20, 16)
GRASS = (28, 48, 32)
ROAD = (62, 66, 72)
ROAD_EDGE = (196, 202, 210)
CYAN = (110, 231, 168)
BLUE = (90, 170, 255)
ORANGE = (255, 170, 70)
PURPLE = (200, 130, 255)
TEXT = (238, 244, 250)
DIM = (120, 138, 156)


def font(path, size, index=0):
    try:
        return ImageFont.truetype(path, size, index=index)
    except Exception:
        return ImageFont.load_default()


F_CN = font("/System/Library/Fonts/PingFang.ttc", 20)
F_CN_S = font("/System/Library/Fonts/PingFang.ttc", 15)
F_BOLD = font("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 54)
F_BOLD_S = font("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
F_BOLD_XS = font("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 16)
F_TIME = font("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 30)
F_BIG = font("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 92)

STATE_CODE = {1: 3, 2: 4, 3: 2, 4: 18, 5: 13, 6: 14, 7: 1}


def lerp(a, b, t):
    return a + (b - a) * t


class Trace:
    def __init__(self, data):
        self.meta = data["meta"]
        self.samples = data["samples"]
        self.frames = data["frames"]
        self.lap = self.meta["lapLength"]
        self.lead = self.meta["leadInMs"]
        self.best = self.meta["bestTimeMs"]
        self.end = self.frames[-1]["t"]
        self.times = [f["t"] for f in self.frames]
        xs = [s["x"] for s in self.samples]
        zs = [s["z"] for s in self.samples]
        self.mm = (min(xs), min(zs), max(xs), max(zs))

    def at(self, t):
        frames = self.frames
        lo, hi = 0, len(frames) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if frames[mid]["t"] < t:
                lo = mid + 1
            else:
                hi = mid
        b = frames[lo]
        if lo == 0 or b["t"] == t:
            a = b
            f = 0.0
        else:
            a = frames[lo - 1]
            f = (t - a["t"]) / max(1, b["t"] - a["t"])
        state = STATE_CODE.get(b["status"] & 7, 0)
        return {
            "x": lerp(a["x"], b["x"], f), "z": lerp(a["z"], b["z"], f),
            "y": lerp(a["y"], b["y"], f), "speed": lerp(a["speed"], b["speed"], f),
            "progress": lerp(a["progress"], b["progress"], f),
            "drift": b["drift"], "instant": b["instant"], "dual": b["dual"],
            "state": state,
            "boosting": state in (3, 4) or b["dual"],
        }


def road_polygon(trace, camx, camz, scale):
    samples = trace.samples
    pts_l, pts_r = [], []
    limit_x = W / scale * 0.9 + 80
    limit_z = H / scale * 0.9 + 80
    for i in range(1, len(samples) - 1):
        p = samples[i]
        x, z = p["x"], p["z"]
        if abs(x - camx) > limit_x or abs(z - camz) > limit_z:
            continue
        a, b = samples[i - 1], samples[i + 1]
        tx, tz = b["x"] - a["x"], b["z"] - a["z"]
        length = math.hypot(tx, tz) or 1.0
        nx, nz = -tz / length, tx / length
        l = p.get("l", 15.0)
        r = p.get("r", 15.0)
        sx = CENTER_X + (x - camx) * scale
        sy = CENTER_Y + (z - camz) * scale
        pts_l.append((sx + nx * l * scale, sy + nz * l * scale))
        pts_r.append((sx - nx * r * scale, sy - nz * r * scale))
    return pts_l, pts_r


def draw_arrow(draw, x, y, angle, size=17):
    pts = [(0, -size), (-size * 0.62, size * 0.72), (0, size * 0.34), (size * 0.62, size * 0.72)]
    ca, sa = math.cos(angle), math.sin(angle)
    out = []
    for px, py in pts:
        out.append((x + px * ca - py * sa, y + px * sa + py * ca))
    draw.polygon(out, fill=(255, 214, 64), outline=(30, 24, 10))
    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(20, 18, 12))


def fmt_time(ms):
    ms = max(0, int(ms))
    m, rest = divmod(ms, 60000)
    s, cs = divmod(rest, 1000)
    return f"{m}:{s:02d}.{cs // 10:02d}"


def render(data, out_dir, only=None):
    trace = Trace(data)
    os.makedirs(out_dir, exist_ok=True)
    total = int((trace.end + 2000) / 1000 * FPS)
    samples = trace.samples
    # Precompute minimap transform.
    mx0, mz0, mx1, mz1 = trace.mm
    mm_w, mm_h = 220, 150
    mm_scale = min(mm_w / max(1, mx1 - mx0), mm_h / max(1, mz1 - mz0))
    mm_ox = W - 24 - mm_w
    mm_oy = 74
    cam = [trace.frames[0]["x"], trace.frames[0]["z"]]
    last_angle = 0.0
    previous = None
    frames = []
    for index in range(total):
        t = index * 1000 / FPS
        fs = trace.at(min(t, trace.end))
        cam[0] = lerp(cam[0], fs["x"], 0.22)
        cam[1] = lerp(cam[1], fs["z"], 0.22)
        if only is not None and index not in only:
            continue
        img = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, W, H), fill=GRASS)
        pts_l, pts_r = road_polygon(trace, cam[0], cam[1], SCALE)
        if len(pts_l) > 2:
            draw.polygon(pts_l + list(reversed(pts_r)), fill=ROAD)
            draw.line(pts_l, fill=ROAD_EDGE, width=3, joint="curve")
            draw.line(pts_r, fill=ROAD_EDGE, width=3, joint="curve")
        # centre dashes and start line
        for i in range(1, len(samples) - 1):
            p = samples[i]
            if abs(p["x"] - cam[0]) > W / SCALE * 0.55 or abs(p["z"] - cam[1]) > H / SCALE * 0.55:
                continue
            if p["s"] % 16 < 2:
                a, b = samples[i - 1], samples[i + 1]
                sx = CENTER_X + (p["x"] - cam[0]) * SCALE
                sy = CENTER_Y + (p["z"] - cam[1]) * SCALE
                draw.line((sx, sy, sx + (b["x"] - a["x"]) * 0.35 * SCALE,
                           sy + (b["z"] - a["z"]) * 0.35 * SCALE), fill=(210, 214, 220), width=2)
        # start/finish checker at s = 0
        p0 = samples[0]
        p1 = samples[1]
        sx = CENTER_X + (p0["x"] - cam[0]) * SCALE
        sy = CENTER_Y + (p0["z"] - cam[1]) * SCALE
        tx, tz = p1["x"] - p0["x"], p1["z"] - p0["z"]
        ln = math.hypot(tx, tz) or 1
        nx, nz = -tz / ln, tx / ln
        if abs(sx - W / 2) < W and abs(sy - H / 2) < H:
            for k in range(-5, 5):
                a = (sx + nx * k * 2.8 * SCALE, sy + nz * k * 2.8 * SCALE)
                b = (sx + nx * (k + 1) * 2.8 * SCALE, sy + nz * (k + 1) * 2.8 * SCALE)
                draw.line((a[0], a[1], b[0], b[1]), fill=(240, 240, 240) if k % 2 == 0 else (20, 20, 20), width=4)
        # trail (last 12 s)
        pts = []
        for j in range(max(0, int(t / 100) - 120), min(len(trace.frames), int(t / 100) + 1)):
            q = trace.frames[j]
            pts.append((CENTER_X + (q["x"] - cam[0]) * SCALE, CENTER_Y + (q["z"] - cam[1]) * SCALE))
        if len(pts) > 1:
            draw.line(pts, fill=(40, 120, 100), width=3)
        # car
        cx = CENTER_X + (fs["x"] - cam[0]) * SCALE
        cy = CENTER_Y + (fs["z"] - cam[1]) * SCALE
        ahead = trace.at(min(trace.end, t + 120))
        dx, dz = ahead["x"] - fs["x"], ahead["z"] - fs["z"]
        if math.hypot(dx, dz) > 0.4:
            last_angle = math.atan2(dx, -dz)
        draw.ellipse((cx - 20, cy - 20, cx + 20, cy + 20), fill=(60, 66, 60))
        draw_arrow(draw, cx, cy, -last_angle)
        # HUD
        draw.rectangle((0, 0, W, 58), fill=(8, 12, 10))
        draw.text((24, 16), "KartSim · 城镇高速公路", font=F_CN, fill=TEXT)
        draw.text((24, 38), "PPO 双圈回放 · 疾影迅 #1587", font=F_CN_S, fill=DIM)
        race = max(0, t - trace.lead)
        draw.text((W / 2, 14), fmt_time(min(race, trace.best)), font=F_TIME, fill=TEXT, anchor="ma")
        draw.text((W / 2, 46), "RACE TIME", font=F_BOLD_XS, fill=DIM, anchor="ma")
        # minimap
        draw.rectangle((mm_ox - 8, mm_oy - 8, mm_ox + mm_w + 8, mm_oy + mm_h + 8), fill=(8, 12, 10), outline=(40, 60, 50))
        mm_pts = [(mm_ox + (p["x"] - mx0) * mm_scale, mm_oy + (p["z"] - mz0) * mm_scale) for p in samples[::4]]
        if len(mm_pts) > 1:
            draw.line(mm_pts, fill=(140, 160, 150), width=2)
        mx = mm_ox + (fs["x"] - mx0) * mm_scale
        my = mm_oy + (fs["z"] - mz0) * mm_scale
        draw.ellipse((mx - 5, my - 5, mx + 5, my + 5), fill=(255, 214, 64))
        # bottom bar
        draw.rectangle((0, H - 116, W, H), fill=(8, 12, 10))
        lap = min(2, int(fs["progress"] / trace.lap) + 1)
        draw.text((24, H - 98), f"LAP {lap}/2", font=F_BOLD_S, fill=TEXT)
        draw.text((24, H - 66), "DRIFT" if fs["drift"] else "GRIP", font=F_BOLD_XS,
                  fill=ORANGE if fs["drift"] else DIM)
        draw.text((104, H - 66), "NITRO" if fs["boosting"] else "-----", font=F_BOLD_XS,
                  fill=BLUE if fs["boosting"] else DIM)
        draw.text((184, H - 66), "EX" if fs["instant"] else "--", font=F_BOLD_XS,
                  fill=PURPLE if fs["instant"] else DIM)
        # speed
        draw.text((W - 28, H - 112), f"{int(fs['speed'])}", font=F_BOLD, fill=CYAN, anchor="ra")
        draw.text((W - 30, H - 58), "km/h", font=F_BOLD_S, fill=DIM, anchor="ra")
        # progress
        pbar = (40, H - 24, W - 40, H - 16)
        draw.rectangle(pbar, fill=(30, 40, 34))
        frac = min(1.0, max(0.0, fs["progress"] / (trace.lap * 2)))
        draw.rectangle((pbar[0], pbar[1], pbar[0] + (pbar[2] - pbar[0]) * frac, pbar[3]), fill=CYAN)
        # countdown / finish overlays
        if t < trace.lead:
            n = "3" if t >= 4000 else "2" if t >= 5000 else "1" if t >= 6000 else "READY"
            if t < 4000:
                n = "READY"
            draw.ellipse((W / 2 - 90, H / 2 - 90, W / 2 + 90, H / 2 + 90), fill=(10, 14, 12), outline=(60, 90, 70))
            draw.text((W / 2, H / 2), n, font=F_BIG, fill=TEXT, anchor="mm")
        elif t < trace.lead + 900:
            draw.text((W / 2, H / 2 - 40), "GO!", font=F_BIG, fill=(255, 214, 64), anchor="mm")
        if race >= trace.best:
            draw.rectangle((W / 2 - 230, H / 2 - 60, W / 2 + 230, H / 2 + 70), fill=(8, 12, 10), outline=CYAN, width=2)
            draw.text((W / 2, H / 2 - 34), "完赛", font=F_CN, fill=TEXT, anchor="mm")
            draw.text((W / 2, H / 2 + 26), fmt_time(trace.best), font=F_TIME, fill=CYAN, anchor="mm")
        path = os.path.join(out_dir, f"frame_{index:05d}.jpg")
        img.save(path, quality=88)
        frames.append(index)
        if index % 300 == 0:
            print(f"frame {index}/{total}", flush=True)
    return total


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "/tmp/replay.json"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "/tmp/replayframes"
    data = json.load(open(src))
    total = render(data, out_dir)
    print("RENDERED", total)
