# scripts/download_and_extract.py

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def safe_filename(title):
    # 공백 → "_", Windows에서 파일명에 쓸 수 없는 문자(\ / : * ? " < > |) → "_"
    name = title.replace(" ", "_")
    for ch in '\\/:*?"<>|':
        name = name.replace(ch, "_")
    return name


def download_youtube(url, video_dir=RAW_VIDEO_DIR):
    os.makedirs(video_dir, exist_ok=True)
    yt = YouTube(url)
    name = safe_filename(yt.title)
    filepath = os.path.join(video_dir, f"{name}.mp4")

    # 이미 받은 영상은 다시 받지 않음
    if os.path.exists(filepath):
        print(f"🎬 Already downloaded → {filepath}")
        return filepath, name

    yt.streams.filter(file_extension='mp4').first().download(
        output_path=video_dir,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    os.makedirs(dir_path, exist_ok=True)
    out_path = os.path.join(dir_path, f"{name}.npz")
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")

def main():
    # url_list=["https://youtube.com/shorts/fNvA0dU5fZM?si=FFBbj_IprAQ4S_fs",
    # "https://youtube.com/shorts/rCECyHdKGnA?si=CQ_qbTmh2p0k3oJ3",
    # "https://youtube.com/shorts/GX6Tl9KtQgE?si=hNApdx7ZNOY_U0su",
    # 'https://youtube.com/shorts/Xuzazm0VAik?si=2ugZmNk6XtKHCkxe',
    # "https://youtube.com/shorts/Z5IKezdRTKU?si=n7hRZHvkP2Z809hy",
    # "https://youtube.com/shorts/-XgnHvuScP8?si=yxnOz7JfpsjHnv7q"]
    # url_list = ["https://youtube.com/shorts/vl8sBA0oIYU?si=4qZn3gt-5u2hs2YY",
    #             "https://youtube.com/shorts/xXNFSn_GU7Y?si=xh9T-XFXJxbsSA5I",
    #             "https://youtube.com/shorts/cakv_6_PTBA?si=gqxtP8QKsfpJGsoY",
    #             "https://youtube.com/shorts/N62KmR7zN0A?si=vstkCnOmTsC60D1x",
    #             "https://youtube.com/shorts/3tvVRaFbKKE?si=afZR4ymGQJWGhvRQ"
    #             ]
    #url_list=["https://youtube.com/shorts/ogufY7Ak7dU?si=QnjmZOwAR0nAhRn-"]
    # url_list=["https://youtube.com/shorts/-5LhNSMBrEs?si=2QPPzJ2rRr5jDduz",
    #           "https://youtube.com/shorts/bT2iY8IjEU0?si=oeAC9nITvjEihN4N",
    #           "https://youtube.com/shorts/pILmKQe5V94?si=NxizuiMq1_wAk0oW"]
    # url_list=["https://youtube.com/shorts/636IhyuvN-4?si=mbA9cwv1UcDXlG-_",
    #           "https://youtube.com/shorts/4Ntle88WdKU?si=CaS2ZVKJzPsHAEHr",
    #           "https://youtube.com/shorts/p8eMhRdeX4g?si=Rn84gSdaR0aLualY",]
    # url_list=["https://youtube.com/shorts/ATYX9LAbpdY?si=ZYhnxaaltSJROsCA"]

    # { 클래스 이름(= 폴더 이름) : [해당 동작의 영상 URL들] }
    # → data/raw_keypoints/<클래스>/<영상제목>.npz 로 저장됨 (p2가 폴더 이름을 라벨로 사용)
    # 클래스마다 최소 2개 이상의 영상 필요 (p2에서 train/val을 영상 단위로 나눔)
    class_urls = {
        "pretty_girl": [
            "https://www.youtube.com/shorts/TUoete6WEmc",
        ],
        "quit_job": [
            "https://www.youtube.com/shorts/9-ddvvpFnQY",
        ],
        "love_condition": [
            "https://www.youtube.com/shorts/sjRoOjrQ7no",
        ],
    }

    for class_name, url_list in class_urls.items():
        video_dir = os.path.join(RAW_VIDEO_DIR, class_name)
        keypoint_dir = os.path.join(RAW_KEYPOINT_DIR, class_name)

        for url in url_list:
            video_path, name = download_youtube(url, video_dir)

            out_path = os.path.join(keypoint_dir, f"{name}.npz")
            if os.path.exists(out_path):
                print(f"⏭️  Skip (already extracted) → {out_path}")
                continue

            extract_3d_keypoints(video_path, keypoint_dir, name)
            # Optional : Diverse Types of Data

if __name__ == "__main__":
    main()
