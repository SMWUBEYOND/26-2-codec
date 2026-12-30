"""해상도별 MV 를 원본 영상의 광류(OpenCV DIS)와 비교한다. HM 과 무관한 독립 기준이다 (정답은 아님).

    python compare_motion_flow.py <원본 영상> <출력 json> <인코딩 폴더> [...]

바로 옆 프레임을 참조한 블록만 쓴다: MV(현재→참조) 와 광류(현재→참조) 를 직접 비교할 수 있다.
모든 해상도에 유효한 같은 칸(56x56 격자)만 비교한다. 단위는 원본 화소.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from check_codec_env import read
from compare_resolutions import GRID, SRC_H, SRC_W, pool

FW, FH = 960, 540


def mv_fields(folder):
    out = {}
    for i, f in enumerate(read(Path(folder) / "video.bin", skip=("residual", "residual_y", "motion_vector"))):
        h4, w4 = f["ref_idx"].shape[:2]
        scale = np.array([SRC_W / (w4 * 4), SRC_H / (h4 * 4)])
        for d in (-1, 1):
            for li in (0, 1):
                v = (f["ref_idx"][..., li] >= 0) & (f["ref_poc"][..., li] - f["poc"] == d)
                if v.any() and (i, d) not in out:
                    out[i, d] = pool(f["motion_vector_qpel"][..., 2 * li:2 * li + 2] / 4 * scale, v)
    return out


def main():
    video, out, folders = sys.argv[1], sys.argv[2], sys.argv[3:]
    cap, gray = cv2.VideoCapture(video), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        gray.append(cv2.cvtColor(cv2.resize(fr, (FW, FH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
    fields = {Path(f).name: mv_fields(f) for f in folders}
    keys = sorted(set.intersection(*(set(x) for x in fields.values())))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    full = np.ones((FH, FW), bool)
    flow, mask = [], []
    for i, d in keys:
        flow.append(pool(dis.calc(gray[i], gray[i + d], None).astype(np.float64) * [SRC_W / FW, SRC_H / FH], full)[0])
        mask.append(np.logical_and.reduce([x[i, d][1] for x in fields.values()]))
    flow, mask = np.array(flow), np.array(mask)
    g = flow[mask]
    mag = np.linalg.norm(g, axis=-1)
    mov = mag >= 2
    rep = dict(frame_pairs=len(keys), cells=int(mask.sum()), moving_cells=int(mov.sum()),
               moving_flow_median=round(float(np.median(mag[mov])), 2), result={})
    for name, x in fields.items():
        m = np.array([x[k][0] for k in keys])[mask]
        e, mm = np.linalg.norm(m - g, axis=-1), np.linalg.norm(m, axis=-1)
        cos = (m * g).sum(-1) / np.maximum(mm * mag, 1e-6)
        rep["result"][name] = dict(err_median_all=round(float(np.median(e)), 3),
                                   err_median_moving=round(float(np.median(e[mov])), 3),
                                   err_mean_moving=round(float(e[mov].mean()), 3),
                                   same_direction_moving=round(float((cos[mov] > .866).mean()), 3),
                                   zero_mv_moving=round(float((mm[mov] < .25).mean()), 3))
    Path(out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
