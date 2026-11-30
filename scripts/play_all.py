# scripts/play_all.py
#
# 모든 클래스(곡)의 3D 모션을 브라우저에서 동시에 재생
#
#   python scripts/play_all.py            # 후처리 결과(_target.npy) 재생
#   python scripts/play_all.py --raw      # RAW도 뒤쪽 줄에 같이 표시
#
# 실행 후 브라우저에서 http://localhost:8080 접속 (Ctrl+C로 종료)
# 왼쪽 GUI 패널: 재생/일시정지, 속도, 처음부터, RAW 표시 켜기/끄기
#
# 먼저 p1_2_post_processing.py 를 실행해 data/processed/<클래스>/ 가 있어야 함.

import os
import time
import argparse
from glob import glob

import numpy as np
import viser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")

CONNECTIONS = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),   # 팔
    (16, 18), (16, 20), (18, 20), (15, 17), (15, 19), (17, 19),  # 손
    (11, 23), (12, 24), (23, 24),                       # 몸통
    (23, 25), (25, 27), (24, 26), (26, 28),             # 다리
    (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32),  # 발
    (0, 2), (0, 5), (2, 7), (5, 8),                     # 얼굴
]
# 곡별 색 (후처리), RAW는 공통 회색-파랑
COLORS = [(0.95, 0.45, 0.20), (0.20, 0.65, 0.35), (0.60, 0.35, 0.85),
          (0.85, 0.25, 0.45), (0.15, 0.55, 0.85)]
RAW_COLOR = (0.35, 0.55, 0.85)


def find_motions():
    """[(클래스, target_seq, raw_seq)] — 클래스마다 첫 번째 영상"""
    out = []
    for cls_dir in sorted(p for p in glob(os.path.join(PROCESSED_DIR, "*")) if os.path.isdir(p)):
        targets = sorted(glob(os.path.join(cls_dir, "*_target.npy")))
        if not targets:
            continue
        tgt = np.load(targets[0])
        raw = np.load(targets[0].replace("_target.npy", "_raw.npy"))
        out.append((os.path.basename(cls_dir), tgt, raw))
    return out


class Skeleton:
    def __init__(self, server, name, color, offset):
        self.offset = np.asarray(offset, dtype=float)
        n = len(CONNECTIONS)
        self.points = server.scene.add_point_cloud(
            f"/{name}/points", points=np.zeros((33, 3)),
            colors=np.tile(np.array(color), (33, 1)), point_size=0.025)
        self.lines = server.scene.add_line_segments(
            f"/{name}/lines", points=np.zeros((n, 2, 3)),
            colors=np.tile(np.array(color), (n, 2, 1)), line_width=4.0)

    def update(self, pts):
        p = pts + self.offset
        self.points.points = p
        self.lines.points = np.array([[p[a], p[b]] for a, b in CONNECTIONS])

    def set_visible(self, v):
        self.points.visible = v
        self.lines.visible = v


def add_ground(server, half_w, half_d, spacing=0.25):
    xs = np.arange(-half_w, half_w + 1e-6, spacing)
    zs = np.arange(-half_d, half_d + 1e-6, spacing)
    seg = [[[x, 0, -half_d], [x, 0, half_d]] for x in xs] + \
          [[[-half_w, 0, z], [half_w, 0, z]] for z in zs]
    seg = np.array(seg)
    server.scene.add_line_segments("/ground", points=seg,
                                   colors=np.full((len(seg), 2, 3), 0.8), line_width=1.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true", help="RAW 스켈레톤도 뒤쪽 줄에 표시")
    ap.add_argument("--fps", type=float, default=60)
    ap.add_argument("--gap", type=float, default=1.6, help="곡 사이 간격(m)")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    motions = find_motions()
    if not motions:
        raise SystemExit("❌ data/processed/<클래스>/*_target.npy 없음. p1_2_post_processing.py 먼저 실행")

    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction("+y")          # 데이터는 y가 위쪽

    n = len(motions)
    xs = (np.arange(n) - (n - 1) / 2) * args.gap
    add_ground(server, half_w=xs[-1] + 1.0 if n > 1 else 1.0, half_d=2.6)

    skels, raw_skels, raw_labels = [], [], []
    for i, (cls, tgt, raw) in enumerate(motions):
        color = COLORS[i % len(COLORS)]
        skels.append(Skeleton(server, f"processed/{cls}", color, (xs[i], 0, 0)))
        raw_skels.append(Skeleton(server, f"raw/{cls}", RAW_COLOR, (xs[i], 0, -1.6)))
        server.scene.add_label(f"/label/{cls}", text=f"{cls} ({len(tgt)}f)",
                               position=(xs[i], 2.0, 0))
        raw_labels.append(server.scene.add_label(f"/label_raw/{cls}", text=f"{cls} RAW",
                                                 position=(xs[i], 1.0, -1.6)))

    # ---------------- GUI ----------------
    with server.gui.add_folder("재생"):
        g_play = server.gui.add_checkbox("재생", initial_value=True)
        g_speed = server.gui.add_slider("속도", min=0.1, max=2.0, step=0.1, initial_value=1.0)
        g_reset = server.gui.add_button("처음부터")
        g_raw = server.gui.add_checkbox("RAW 같이 보기", initial_value=args.raw)
    g_info = server.gui.add_markdown("")

    state = {"t": 0.0}

    @g_reset.on_click
    def _(_):
        state["t"] = 0.0

    def apply_raw_visibility():
        for s, lb in zip(raw_skels, raw_labels):
            s.set_visible(g_raw.value)
            lb.visible = g_raw.value

    @g_raw.on_update
    def _(_):
        apply_raw_visibility()

    apply_raw_visibility()

    print(f"▶ {n}곡 재생 중: " + ", ".join(m[0] for m in motions))
    print(f"   브라우저에서 http://localhost:{args.port} 접속  (Ctrl+C로 종료)")

    dt = 1.0 / args.fps
    try:
        while True:
            t0 = time.time()
            f = int(state["t"])
            for (cls, tgt, raw), s, rs in zip(motions, skels, raw_skels):
                k = f % len(tgt)                 # 곡마다 길이가 달라 각자 반복
                s.update(tgt[k])
                if g_raw.value:
                    rs.update(raw[k])
            g_info.content = f"**시간** {f / args.fps:6.1f}초 (frame {f})"
            if g_play.value:
                state["t"] += g_speed.value
            time.sleep(max(0.0, dt - (time.time() - t0)))
    except KeyboardInterrupt:
        print("🛑 Stopped.")


if __name__ == "__main__":
    main()
