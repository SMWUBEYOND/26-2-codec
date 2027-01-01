"""MV·Residual 값 자체를 정답과 비교한다 (Docker 이미지 beyond-codec 안에서 실행, 1~2분).

    python check_signals.py <영상> <작업 폴더>

A. 알고 있는 움직임: 같은 장면을 224x224, 448x448, 896x448 로 만들어 인코딩하고, to_input 결과가
   모두 224 기준 (1.5, -0.75) 화소 x 참조 거리 인지 본다 (단위, 부호, 가로·세로 보정).
B. 실제 영상: 루프 필터를 끄고 인코딩하면 "복원 화면 = 예측 + Residual" 이 그대로 성립한다.
   MV 가 정수 화소인 블록은 HM 복원 화면에서 예측을 직접 읽어 올 수 있으므로,
   HM 복원 화면 - 예측 과 cv_reader 의 residual_y - 128 을 화소마다 비교한다.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from check_codec_env import check, read, results, run
from codec_signals import to_input
from hm_encode import BASE_CFG, TEAM_CFG, to_yuv

MOVE = (1.5, -0.75)  # 224 기준 프레임당 움직임 (MV 부호 기준)
SIZES = [(224, 224), (448, 448), (896, 448)]


def encode(w, name, yuv, width, height, n, *extra):
    run(["TAppEncoder", "-c", BASE_CFG, "-c", TEAM_CFG, f"--InputFile={yuv}", f"--BitstreamFile={w}/{name}.bin",
         "--ReconFile=/dev/null", f"--SourceWidth={width}", f"--SourceHeight={height}", "--FrameRate=25",
         f"--FramesToBeEncoded={n}", "--DecodingRefreshType=2", *extra])
    dec = run(["TAppDecoder", "-b", f"{w}/{name}.bin", "-o", f"{w}/{name}_rec.yuv", "-d", "8"])
    if dec.count("(OK)") != n:
        sys.exit(f"{name}: 복원 화면 해시 확인 실패")


def make_scene(path, width, height, n):
    """큰 무늬 위의 창을 옮겨 가며 읽는다. 창이 +로 가면 내용은 -로 가고, MV(현재->과거 참조)는 + 가 된다."""
    k, pad = 8, 200  # 224 기준 1화소 = 무늬 8칸
    big = cv2.GaussianBlur(np.random.default_rng(1).normal(size=(224 * k + 2 * pad,) * 2).astype(np.float32), (0, 0), 20)
    big = np.clip(128 + big / big.std() * 40, 16, 235)
    gx, gy = np.meshgrid((np.arange(width) + .5) * 224 * k / width, (np.arange(height) + .5) * 224 * k / height)
    with open(path, "wb") as f:
        for t in range(n):
            y = cv2.remap(big, (gx + pad + MOVE[0] * k * t).astype(np.float32),
                          (gy + pad + MOVE[1] * k * t).astype(np.float32), cv2.INTER_LINEAR)
            f.write(np.round(y).astype(np.uint8).tobytes() + bytes([128]) * (width * height // 2))


def known_motion(w, width, height, n=9):
    name = f"scene_{width}x{height}"
    make_scene(w / f"{name}.yuv", width, height, n)
    encode(w, name, w / f"{name}.yuv", width, height, n)
    hit = tot = 0
    raw = []
    for f in read(w / f"{name}.bin"):
        mv, mask, _ = to_input(f)
        yi = ((np.arange(224) + .5) * f["ref_idx"].shape[0] / 224).astype(int)[:, None]
        xi = ((np.arange(224) + .5) * f["ref_idx"].shape[1] / 224).astype(int)[None]
        for li in (0, 1):
            m = mask[li]
            d = (f["poc"] - f["ref_poc"][yi, xi, li])[m]
            e = np.abs(mv[2 * li:2 * li + 2][:, m] - np.outer(MOVE, d))
            hit += int((e < 1e-4).all(0).sum())
            tot += int(m.sum())
            raw.append(f["motion_vector_qpel"][yi, xi, 2 * li:2 * li + 2][m] / 4 / d[:, None])
    return name, hit, tot, np.median(np.concatenate(raw), 0)


def residual_truth(w, video, n=33, size=224):
    to_yuv(video, w / "real.yuv", size, size, n)
    encode(w, "real", w / "real.yuv", size, size, n, "--LoopFilterDisable=1", "--SAO=0")
    rec = np.fromfile(w / "real_rec.yuv", np.uint8).reshape(n, -1)[:, :size * size].reshape(n, size, size).astype(int)
    px = np.arange(size)
    same = tot = nz = nz_same = 0
    worst, intra_ok, intra_n, neg_same = 0, 0, 0, 0
    for i, f in enumerate(read(w / "real.bin")):
        res = f["residual_y"].astype(int) - 128
        up = lambda a: a.repeat(4, 0).repeat(4, 1)
        v = f["ref_idx"] >= 0
        intra = up(~v.any(-1))
        p = rec[i] - res                       # 인트라: 예측이 0~255 안이어야 한다
        intra_ok += int(((p >= 0) & (p <= 255))[intra].sum())
        intra_n += int(intra.sum())
        q = f["motion_vector_qpel"]
        whole = v.any(-1) & (q % 4 == 0).all(-1)
        pred, cnt, flip = np.zeros((size, size), int), np.zeros((size, size), int), np.zeros((size, size), int)
        for li in (0, 1):
            m = up(v[..., li] & whole)
            mx, my = up(q[..., 2 * li] >> 2), up(q[..., 2 * li + 1] >> 2)
            ref = np.where(m, up(f["ref_poc"][..., li]) + i - f["poc"], 0)
            pred += np.where(m, rec[ref, np.clip(px[:, None] + my, 0, size - 1), np.clip(px + mx, 0, size - 1)], 0)
            flip += np.where(m, rec[ref, np.clip(px[:, None] - my, 0, size - 1), np.clip(px - mx, 0, size - 1)], 0)
            cnt += m
        m = cnt > 0
        pred, flip = [np.where(cnt == 2, (x + 1) >> 1, x) for x in (pred, flip)]
        ok = np.clip(pred + res, 0, 255) == rec[i]
        moved = m & up((q != 0).any(-1))
        same += int(ok[m].sum())
        tot += int(m.sum())
        nz += int((m & (res != 0)).sum())
        nz_same += int((ok & m & (res != 0)).sum())
        neg_same += int((np.clip(flip + res, 0, 255) == rec[i])[moved].sum())
        worst += int(moved.sum())
    return dict(pixels=tot, same=same, nonzero=nz, nonzero_same=nz_same, moved=worst, flipped_same=neg_same,
                intra_pixels=intra_n, intra_in_range=intra_ok)


def main():
    video, w = sys.argv[1], Path(sys.argv[2])
    w.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        truth = ex.submit(residual_truth, w, video)
        scenes = [ex.submit(known_motion, w, *s) for s in SIZES]
        for s in scenes:
            name, hit, tot, raw = s.result()
            check(f"A {name}: 224 기준 MV 정답 일치 (95% 이상)", tot and hit / tot >= .95,
                  f"{hit}/{tot} = {hit / max(tot, 1):.4f}, 보정 전 프레임당 {raw.tolist()}")
        t = truth.result()
    print("  ", t)
    check("B 정수 MV 블록: 복원 = 예측 + Residual (전 화소)", t["pixels"] and t["same"] == t["pixels"],
          f"{t['same']}/{t['pixels']}")
    check("B 그중 Residual 이 0 이 아닌 화소", t["nonzero"] and t["nonzero_same"] == t["nonzero"],
          f"{t['nonzero_same']}/{t['nonzero']}")
    check("B MV 부호를 뒤집으면 맞지 않음", t["flipped_same"] < .9 * t["moved"],
          f"{t['flipped_same']}/{t['moved']}")
    check("B 인트라 블록: 복원 - Residual 이 0~255 안", t["intra_in_range"] == t["intra_pixels"],
          f"{t['intra_in_range']}/{t['intra_pixels']}")
    for p in w.glob("*.yuv"):
        p.unlink()
    print(f"\n{sum(r[1] for r in results)}/{len(results)} PASS")
    sys.exit(not all(r[1] for r in results))


if __name__ == "__main__":
    main()
