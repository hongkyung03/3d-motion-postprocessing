# scripts/visualize_motion.py
#
# 3D 모션 데이터 시각화 / 후처리 전후 비교
#
#   python scripts/visualize_motion.py --list                       # 파일 목록
#   python scripts/visualize_motion.py raw     --cls pretty_girl    # [슬라이드2] raw 재생 (브라우저)
#   python scripts/visualize_motion.py compare --cls pretty_girl    # [슬라이드4] raw(왼) vs 후처리(오) 재생
#   python scripts/visualize_motion.py plot    --cls pretty_girl    # [슬라이드2,4] 그래프 PNG 저장
#   python scripts/visualize_motion.py snapshot --cls pretty_girl   # [슬라이드2,4] 스켈레톤 전후 이미지 PNG
#   python scripts/visualize_motion.py metrics                      # [슬라이드2,4] 전후 수치 비교표 (+ metrics.csv)
#
# --cls  : 클래스 폴더 이름 (생략하면 전체)
# --name : 파일 이름 일부 (같은 클래스에 영상이 여러 개일 때 선택)
#
# raw/compare/plot는 data/processed/<클래스>/<이름>_raw.npy, _target.npy 를 사용하므로
# 먼저 p1_2_post_processing.py 를 실행해야 함.

import os
import sys
import argparse
from glob import glob

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(ROOT, "data", "figures")

# BlazePose landmark index
JOINT_NAMES = {
    0: "nose", 11: "L_shoulder", 12: "R_shoulder", 13: "L_elbow", 14: "R_elbow",
    15: "L_wrist", 16: "R_wrist", 17: "L_pinky", 18: "R_pinky", 19: "L_index",
    20: "R_index", 21: "L_thumb", 22: "R_thumb", 23: "L_hip", 24: "R_hip", 25: "L_knee",
    26: "R_knee", 27: "L_ankle", 28: "R_ankle", 29: "L_heel", 30: "R_heel",
    31: "L_foot", 32: "R_foot",
}
BONES = {
    "L_upper_arm": (11, 13), "L_forearm": (13, 15),
    "R_upper_arm": (12, 14), "R_forearm": (14, 16),
    "L_thigh": (23, 25), "L_shin": (25, 27),
    "R_thigh": (24, 26), "R_shin": (26, 28),
}
FEET = [29, 30, 31, 32]


# ------------------------------------------------------------
# 파일 찾기
# ------------------------------------------------------------
def find_pairs(cls=None, name=None):
    """(클래스, 이름, raw.npy 경로, target.npy 경로) 목록"""
    pattern = os.path.join(PROCESSED_DIR, cls if cls else "**", "*_raw.npy")
    pairs = []
    for raw_path in sorted(glob(pattern, recursive=True)):
        base = os.path.basename(raw_path)[: -len("_raw.npy")]
        if name and name not in base:
            continue
        target_path = raw_path[: -len("_raw.npy")] + "_target.npy"
        rel = os.path.relpath(os.path.dirname(raw_path), PROCESSED_DIR)
        c = "" if rel == "." else rel
        pairs.append((c, base, raw_path, target_path if os.path.exists(target_path) else None))
    return pairs


def pick_one(args):
    pairs = find_pairs(args.cls, args.name)
    if not pairs:
        sys.exit("❌ 파일 없음. p1_2_post_processing.py 를 먼저 실행했는지, --cls/--name 을 확인하세요. (--list)")
    if len(pairs) > 1:
        print(f"ℹ️  {len(pairs)}개 중 첫 번째 파일 사용 (--name 으로 선택 가능)")
    return pairs[0]


# ------------------------------------------------------------
# 지표 계산
# ------------------------------------------------------------
def compute_metrics(seq, fps):
    """seq: (T,33,3), 단위 m"""
    vel = np.linalg.norm(np.diff(seq, axis=0), axis=2)          # (T-1,33) m/frame
    acc = np.linalg.norm(np.diff(seq, n=2, axis=0), axis=2)     # (T-2,33)
    bl = np.stack([np.linalg.norm(seq[:, a] - seq[:, b], axis=1) for a, b in BONES.values()], 1)
    bone_cv = bl.std(0) / bl.mean(0)
    ground = seq[:, FEET, 1].min(axis=1)                         # 프레임별 가장 낮은 발 높이
    return {
        "max joint jump (cm/frame)": vel.max() * 100,
        "p99 joint speed (cm/frame)": np.percentile(vel, 99) * 100,
        "jitter: mean accel (cm/frame^2)": acc.mean() * 100,
        "jitter: p99 accel (cm/frame^2)": np.percentile(acc, 99) * 100,
        "bone length CV avg (%)": bone_cv.mean() * 100,
        "bone length CV worst (%)": bone_cv.max() * 100,
        "lowest foot height mean (cm)": ground.mean() * 100,
        "lowest foot height std (cm)": ground.std() * 100,
        "frames w/ joint below ground (%)": (seq[:, :, 1].min(axis=1) < -1e-6).mean() * 100,
    }


def cmd_metrics(args):
    pairs = find_pairs(args.cls, args.name)
    if not pairs:
        sys.exit("❌ 파일 없음 (--list 로 확인)")
    rows = []
    for c, base, raw_path, target_path in pairs:
        raw = np.load(raw_path)
        m_raw = compute_metrics(raw, args.fps)
        m_tgt = compute_metrics(np.load(target_path), args.fps) if target_path else None
        for k, v in m_raw.items():
            rows.append({"class": c, "file": base, "metric": k, "raw": round(v, 3),
                         "processed": round(m_tgt[k], 3) if m_tgt else None})
        print("=" * 78)
        print(f"[{c}] {base}   ({raw.shape[0]} frames)")
        print(f"{'metric':<36}{'raw':>12}{'processed':>14}{'change':>14}")
        print("-" * 78)
        for k, v in m_raw.items():
            if m_tgt is None:
                print(f"{k:<36}{v:>12.2f}")
                continue
            t = m_tgt[k]
            diff = t - v
            print(f"{k:<36}{v:>12.2f}{t:>14.2f}{diff:>+14.2f}")
    print("=" * 78)

    # 보고서용 CSV 저장 (엑셀에서 열면 한글 깨지지 않도록 utf-8-sig)
    import pandas as pd
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "metrics.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"📄 Saved → {out}")


# ------------------------------------------------------------
# 스켈레톤 스냅샷 (matplotlib 3D → PNG, 슬라이드에 바로 붙이기용)
# ------------------------------------------------------------
def _draw_skeleton(ax, pts, color, title):
    from utils.viser_test import POSE_CONNECTIONS
    # 화면: 가로=x, 깊이=z, 세로=y (y가 위쪽)
    for a, b in POSE_CONNECTIONS:
        ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 2], pts[b, 2]], [pts[a, 1], pts[b, 1]],
                color=color, lw=2)
    ax.scatter(pts[11:, 0], pts[11:, 2], pts[11:, 1], color=color, s=8)
    # 바닥(y=0) 격자
    g = np.linspace(-1, 1, 5)
    for v in g:
        ax.plot([v, v], [-1, 1], [0, 0], color="0.8", lw=0.6)
        ax.plot([-1, 1], [v, v], [0, 0], color="0.8", lw=0.6)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 2)
    ax.set_box_aspect((2, 2, 3))
    ax.view_init(elev=10, azim=-90)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_zlabel("y (m)")
    ax.set_title(title, fontsize=9)


def cmd_snapshot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c, base, raw_path, target_path = pick_one(args)
    raw = np.load(raw_path)
    tgt = np.load(target_path) if target_path else None

    # 가장 크게 튄 프레임(관절 튐 문제)을 중심으로 앞뒤 프레임 + 평범한 프레임 1장
    vel = np.linalg.norm(np.diff(raw, axis=0), axis=2)      # (T-1,33)
    t_jump, j_jump = np.unravel_index(vel.argmax(), vel.shape)
    t_jump += 1
    frames = [t_jump - 1, t_jump, min(t_jump + 1, len(raw) - 1), len(raw) // 4]
    labels = ["before jump", f"JUMP ({JOINT_NAMES.get(j_jump, j_jump)} "
              f"{vel.max() * 100:.0f}cm)", "after jump", "normal frame"]

    rows = 2 if tgt is not None else 1
    fig = plt.figure(figsize=(4 * len(frames), 4.5 * rows))
    for i, (f, lb) in enumerate(zip(frames, labels)):
        ax = fig.add_subplot(rows, len(frames), i + 1, projection="3d")
        _draw_skeleton(ax, raw[f], "tab:blue", f"RAW  frame {f}\n{lb}")
        if tgt is not None:
            ax = fig.add_subplot(rows, len(frames), len(frames) + i + 1, projection="3d")
            _draw_skeleton(ax, tgt[f], "tab:orange", f"PROCESSED  frame {f}\n{lb}")
    fig.suptitle("Gray grid = ground (y=0).  RAW: feet below ground.  PROCESSED: feet on ground.")
    fig.tight_layout()

    out_dir = os.path.join(FIG_DIR, c) if c else FIG_DIR
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{base}_snapshot.png")
    fig.savefig(out, dpi=110)
    print(f"🖼️  Saved → {out}")


# ------------------------------------------------------------
# 그래프 (matplotlib → PNG)
# ------------------------------------------------------------
def cmd_plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c, base, raw_path, target_path = pick_one(args)
    raw = np.load(raw_path)
    tgt = np.load(target_path) if target_path else None
    t = np.arange(raw.shape[0]) / args.fps
    j = args.joint
    jn = JOINT_NAMES.get(j, str(j))

    fig, axes = plt.subplots(4, 1, figsize=(12, 13), sharex=True)

    # 1) 선택 관절의 y (높이)
    ax = axes[0]
    ax.plot(t, raw[:, j, 1], label="raw", lw=1)
    if tgt is not None:
        ax.plot(t, tgt[:, j, 1], label="processed", lw=1)
    ax.set_ylabel("y (m)")
    ax.set_title(f"{jn} height over time")
    ax.legend()

    # 2) 발 높이 (바닥 문제)
    ax = axes[1]
    ax.plot(t, raw[:, FEET, 1].min(1), label="raw: lowest foot", lw=1)
    if tgt is not None:
        ax.plot(t, tgt[:, FEET, 1].min(1), label="processed: lowest foot", lw=1)
    ax.axhline(0, color="k", ls="--", lw=0.8)
    ax.set_ylabel("y (m)")
    ax.set_title("Ground contact: lowest foot height (should stay at 0)")
    ax.legend()

    # 3) 프레임 간 이동량 (튐 / 떨림)
    ax = axes[2]
    sp = np.linalg.norm(np.diff(raw[:, j], axis=0), axis=1) * 100
    ax.plot(t[1:], sp, label="raw", lw=1)
    if tgt is not None:
        ax.plot(t[1:], np.linalg.norm(np.diff(tgt[:, j], axis=0), axis=1) * 100,
                label="processed", lw=1, alpha=0.8)
    ax.set_ylabel("cm / frame")
    ax.set_title(f"{jn} per-frame displacement (spikes = jumps / jitter)")
    ax.legend()

    # 4) 뼈 길이 (일정해야 정상)
    ax = axes[3]
    for bname, (a, b) in BONES.items():
        ax.plot(t, np.linalg.norm(raw[:, a] - raw[:, b], axis=1) * 100, label=bname, lw=0.8)
    ax.set_ylabel("cm")
    ax.set_xlabel("time (s)")
    ax.set_title("Bone lengths (raw) - should be constant")
    ax.legend(ncol=4, fontsize=8)

    fig.tight_layout()
    out_dir = os.path.join(FIG_DIR, c) if c else FIG_DIR
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{base}_{jn}.png")
    fig.savefig(out, dpi=120)
    print(f"📈 Saved → {out}")


# ------------------------------------------------------------
# 3D 재생 (viser, 브라우저)
# ------------------------------------------------------------
def cmd_play(args, compare):
    from utils.viser_test import PoseViser

    c, base, raw_path, target_path = pick_one(args)
    raw = np.load(raw_path)
    print(f"▶ [{c}] {base}  {raw.shape}")

    vis = PoseViser(fps=args.fps)
    print("※ 콘솔에 viser가 출력한 주소(http://localhost:xxxx)를 브라우저로 여세요. Ctrl+C로 종료")

    if not compare:
        # raw: 원점이 골반이라 발이 바닥 격자(y=0) 아래로 내려가는 것이 보임
        vis.play_sequence(raw)
        return

    if target_path is None:
        sys.exit("❌ _target.npy 없음. p1_2_post_processing.py 를 먼저 실행하세요.")
    vis.pose_points.visible = False   # 단일 스켈레톤 핸들 숨김
    vis.pose_lines.visible = False
    vis.play_two_sequences(raw, np.load(target_path), offset=args.offset)


# ------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="3D motion visualization / before-after comparison")
    p.add_argument("mode", nargs="?", choices=["raw", "compare", "plot", "snapshot", "metrics"],
                   default="metrics")
    p.add_argument("--list", action="store_true", help="처리된 파일 목록 출력")
    p.add_argument("--cls", help="클래스 폴더 이름 (예: pretty_girl)")
    p.add_argument("--name", help="파일 이름 일부")
    p.add_argument("--fps", type=float, default=60)
    p.add_argument("--joint", type=int, default=16, help="plot 대상 관절 번호 (기본 16=R_wrist)")
    p.add_argument("--offset", type=float, default=1.5, help="compare에서 두 스켈레톤 간격(m)")
    args = p.parse_args()

    if args.list:
        for c, base, _, tp in find_pairs(args.cls, args.name):
            print(f"[{c}] {base}" + ("" if tp else "   (target 없음)"))
        return

    if args.mode == "metrics":
        cmd_metrics(args)
    elif args.mode == "plot":
        cmd_plot(args)
    elif args.mode == "snapshot":
        cmd_snapshot(args)
    else:
        cmd_play(args, compare=(args.mode == "compare"))


if __name__ == "__main__":
    main()
