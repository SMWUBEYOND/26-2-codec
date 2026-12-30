"""같은 영상을 여러 해상도로 인코딩한 결과를 비교한다.

    python compare_resolutions.py <출력 json> <인코딩 폴더> [<인코딩 폴더> ...]   # 마지막 폴더가 비교 기준

구조  : TemporalId, 참조 edge, intra 블록 비율
신호  : 원본 화소 단위로 바꾼 프레임당 움직임, Residual 분포(잘린 비율 포함)
기준 비교: 56x56 격자(224 입력의 4x4 블록)에 맞춘 프레임당 움직임을 기준 해상도와 비교
프레임당 움직임 = MV(화소) / (현재 POC - 참조 POC). 참조 거리가 달라도 비교할 수 있다. L0 우선, 없으면 L1.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from cv_reader import api

GRID = 56
SRC_W, SRC_H = 1920, 1080


def pool(x, valid):
    """[h, w, 2] 을 GRID x GRID 로: 각 칸 안의 유효 블록 평균, 유효 블록이 절반 미만이면 무효"""
    h, w = valid.shape
    yi = np.minimum((np.arange(h) + .5) * GRID / h, GRID - 1).astype(int)
    xi = np.minimum((np.arange(w) + .5) * GRID / w, GRID - 1).astype(int)
    cell = (yi[:, None] * GRID + xi[None]).ravel()
    v = valid.ravel()
    tot = np.bincount(cell, minlength=GRID * GRID)
    cnt = np.bincount(cell[v], minlength=GRID * GRID)
    s = np.stack([np.bincount(cell[v], x.reshape(-1, 2)[v][:, k], GRID * GRID) for k in range(2)], -1)
    return (s / np.maximum(cnt, 1)[:, None]).reshape(GRID, GRID, 2), (cnt * 2 >= tot).reshape(GRID, GRID)


def analyse(folder):
    folder = Path(folder)
    info = json.loads((folder / "encode_info.json").read_text())
    w, h = info["width"], info["height"]
    scale = np.array([SRC_W / w, SRC_H / h])
    st = dict(intra=[], zero=[], res_nz=[], res_abs=[], clip=[], i_res_nz=[], i_clip=[], speed=[], edges=0)
    motion, mask, hist = [], [], np.zeros(256, np.int64)
    t_cb = 0.0

    def cb(f):
        nonlocal t_cb
        t = time.time()
        idx, y = f["ref_idx"], f["residual_y"]
        nz, clip = float((y != 128).mean()), float(((y == 0) | (y == 255)).mean())
        if f["pict_type"] == "I":
            st["i_res_nz"].append(nz)
            st["i_clip"].append(clip)
            motion.append(np.zeros((GRID, GRID, 2)))
            mask.append(np.zeros((GRID, GRID), bool))
        else:
            v = idx >= 0
            any_v = v.any(-1)
            use_l1 = ~v[..., 0]
            mv = np.where(use_l1[..., None], f["motion_vector_qpel"][..., 2:], f["motion_vector_qpel"][..., :2]) / 4
            ref = np.where(use_l1, f["ref_poc"][..., 1], f["ref_poc"][..., 0])
            dist = np.where(any_v, f["poc"] - ref, 1)
            vel = mv / dist[..., None] * scale
            st["intra"].append(float((~any_v).mean()))
            st["zero"].append(float((~f["motion_vector_qpel"].any(-1) & any_v).mean()))
            st["res_nz"].append(nz)
            st["res_abs"].append(float(np.abs(y.astype(np.int16) - 128).mean()))
            st["clip"].append(clip)
            st["speed"].append(float(np.linalg.norm(vel[any_v], axis=-1).mean()) if any_v.any() else 0.0)
            st["edges"] += len({int(p) for p in np.unique(f["ref_poc"][v])})
            hist[:] += np.bincount(y.ravel(), minlength=256)
            m, k = pool(vel, any_v)
            motion.append(m)
            mask.append(k)
        t_cb += time.time() - t

    t0 = time.time()
    api.read_video_cb(str(folder / "video.bin"), cb, 0)
    extract = time.time() - t0 - t_cb
    c = np.cumsum(hist) / hist.sum()
    row = {k: info[k] for k in ("width", "height", "frames", "bytes", "kbps", "psnr_y", "cpu_seconds", "wall_seconds", "workers")}
    row.update(extract_seconds=round(extract, 1), edges=st["edges"],
               **{k: round(float(np.mean(st[k])), 5) for k in st if k != "edges"},
               residual_p01_p99=[int(np.searchsorted(c, .01)) - 128, int(np.searchsorted(c, .99)) - 128],
               residual_min_max=[int(np.nonzero(hist)[0][0]) - 128, int(np.nonzero(hist)[0][-1]) - 128])
    return row, np.array(motion), np.array(mask)


def main():
    out, folders = sys.argv[1], sys.argv[2:]
    res = {Path(f).name: analyse(f) for f in folders}
    base = Path(folders[-1]).name
    _, bm, bk = res[base]
    for name, (row, m, k) in res.items():
        both = k & bk
        err = np.linalg.norm(m[both] - bm[both], axis=-1)
        mag = np.linalg.norm(bm[both], axis=-1)
        moving = mag >= 2  # 기준에서 프레임당 2화소 이상 움직인 칸
        cos = (m[both][moving] * bm[both][moving]).sum(-1) / np.maximum(
            np.linalg.norm(m[both][moving], axis=-1) * mag[moving], 1e-6)
        row["vs_base"] = dict(base=base, cells=int(both.sum()), err_median=round(float(np.median(err)), 3),
                              err_p90=round(float(np.percentile(err, 90)), 3), moving_cells=int(moving.sum()),
                              moving_err_median=round(float(np.median(err[moving])), 3),
                              moving_mag_median=round(float(np.median(mag[moving])), 3),
                              moving_same_direction=round(float((cos > .866).mean()), 3))  # 30도 이내
    rep = {n: r[0] for n, r in res.items()}
    Path(out).write_text(json.dumps(rep, indent=1))
    keys = list(next(iter(rep.values())))
    for k in keys:
        print(f"{k:18}", " | ".join(str(rep[n][k]) for n in rep))


if __name__ == "__main__":
    main()
