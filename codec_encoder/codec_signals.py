"""cv_reader 프레임을 Codec Encoder 입력 크기(224x224)로 바꾼다. 정규화 전까지의 공통 단계와 정규화 후보를 둔다.

MV       : 1/4 화소 MV -> 224 화면 기준 화소. x, y 를 각각 224/W, 224/H 배 한다.
           4x4 블록 값을 그 자리에 복사한다 (평균을 내지 않으므로 참조가 다른 블록이 섞이지 않는다).
           값의 뜻: 현재 위치 + MV = 참조 프레임에서의 위치.
mv_mask  : L0, L1 참조가 있는 자리. 참조가 없는 자리의 MV 는 0 이며 "움직임 0" 과 구별된다.
Residual : residual_y - 128. 줄일 때는 면적 평균 (= 줄인 원본 - 줄인 예측).
"""
import cv2
import numpy as np

SIZE = 224


def to_input(f, size=SIZE):
    """cv_reader 프레임 dict -> mv [4,size,size], mv_mask [2,size,size], residual [1,size,size]"""
    res = f["residual_y"].astype(np.float32) - 128
    h, w = res.shape
    bh, bw = f["ref_idx"].shape[:2]
    yi = ((np.arange(size) + .5) * bh / size).astype(int)[:, None]
    xi = ((np.arange(size) + .5) * bw / size).astype(int)[None]
    mask = f["ref_idx"][yi, xi] >= 0
    unit = np.array([size / w, size / h] * 2, np.float32) / 4
    mv = f["motion_vector_qpel"][yi, xi].astype(np.float32) * unit * np.repeat(mask, 2, -1)
    if (h, w) != (size, size):
        res = cv2.resize(res, (size, size), interpolation=cv2.INTER_AREA)
    return mv.transpose(2, 0, 1), mask.transpose(2, 0, 1), res[None]


def mv_fixed(mv, scale=16):
    """고정 배율. 0 은 항상 0. scale=224 면 회의 후보 A(화면 크기), 16 이면 1.0 = 인코더 패치 한 칸 이동."""
    return mv / scale


def mv_minmax(mv):
    """후보 B: 프레임(4채널 전체)의 최소~최대를 [-1, 1] 로. cope_delta_encoder.minmax_to_unit 과 같은 식."""
    lo, hi = mv.min(), mv.max()
    return 2 * (mv - lo) / (hi - lo) - 1 if hi - lo > 1e-6 else np.zeros_like(mv)


def residual_unit(res):
    """Residual 후보 A: 128 로 나눈다 (-1 ~ 약 1)."""
    return res / 128
