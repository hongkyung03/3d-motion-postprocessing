# 3D Motion Data Post-Processing

- 학번: 20224862
- 이름: 김홍경

유튜브 안무 영상에서 MediaPipe BlazePose로 3D 관절 데이터를 뽑고, 바닥 높이 보정 후처리를 적용한 뒤 전/후를 비교한 과제 코드입니다.

사용한 영상(클래스)

| 클래스 | 곡 | URL |
|---|---|---|
| pretty_girl | 리센느 - Pretty Girl | https://www.youtube.com/shorts/TUoete6WEmc |
| quit_job | 퇴사할게여 | https://www.youtube.com/shorts/9-ddvvpFnQY |
| love_condition | 연애의조건 | https://www.youtube.com/shorts/sjRoOjrQ7no |

## 폴더 구조

```
scripts/
  p1_create_raw_keypoints.py   # 영상 다운로드 + 3D 관절 추출 → data/raw_keypoints/<클래스>/
  p1_2_post_processing.py      # 바닥 높이 보정 → data/processed/<클래스>/
  visualize_motion.py          # 그래프, 스냅샷, 전/후 수치 비교, 브라우저 재생
  play_all.py                  # 모든 곡을 브라우저에서 동시에 재생
utils/
  viser_test.py                # 브라우저 3D 뷰어 (viser)
```

`data/` 폴더는 실행하면 자동으로 만들어집니다. 영상과 추출 데이터는 저장소에 포함하지 않았습니다.

## 환경 설정

Python 3.10 기준입니다.

```bash
conda env create -f environment.yml
conda activate ai_ml_final
```

conda 없이 설치할 때는 `pip install -r requirements.txt`를 쓰면 됩니다.

> pytubefix 10.x 버전은 YouTube 봇 차단에 걸려 다운로드가 안 돼서 11.4.0으로 올렸습니다.

## 실행 순서

저장소 최상위 폴더에서 실행합니다.

```bash
# 1. 영상 다운로드 + 3D 관절 추출 (URL은 p1 안의 class_urls에서 수정)
python scripts/p1_create_raw_keypoints.py

# 2. 후처리 (바닥 높이 보정). --no-vis를 빼면 마지막 파일을 브라우저로 재생
python scripts/p1_2_post_processing.py --no-vis

# 3. 결과 확인
python scripts/visualize_motion.py metrics                     # 전/후 수치 비교 (+ data/figures/metrics.csv)
python scripts/visualize_motion.py plot --cls pretty_girl      # 그래프 PNG
python scripts/visualize_motion.py snapshot --cls quit_job     # 스켈레톤 전/후 이미지
python scripts/visualize_motion.py compare --cls pretty_girl   # 브라우저: RAW vs 후처리
python scripts/play_all.py                                     # 브라우저: 세 곡 동시 재생 (--raw로 RAW도 표시)
```

브라우저 재생은 실행 후 http://localhost:8080 으로 접속합니다. (`viser_test.py`의 4242 안내 문구와 달리 실제 포트는 8080입니다.) 터미널에서 Ctrl+C를 누르면 종료됩니다.

## 결과 요약

| 곡 | 바닥 아래 프레임 비율 | 최대 관절 튕김 | 떨림 (가속도 평균) | 뼈 길이 변화율 |
|---|---|---|---|---|
| Pretty Girl | 100% → 0% | 47.2 → 47.6 cm | 1.40 → 1.52 | 9.5% → 9.5% |
| 퇴사할게여 | 100% → 0% | 101.4 → 101.7 cm | 1.88 → 2.02 | 10.3% → 10.3% |
| 연애의조건 | 100% → 0% | 64.5 → 64.7 cm | 1.75 → 1.88 | 9.4% → 9.4% |

바닥 높이 문제는 해결됐지만 관절 튕김, 떨림, 뼈 길이 변화는 남아 있습니다.
