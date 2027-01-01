"""run_encoder.py 결과가 명세서 5.2 와 맞는지 확인한다.

    python check_encoder.py <run_encoder 출력 폴더> <signals.npz> <Metadata 폴더>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from run_encoder import build, encode

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def main():
    out, meta = Path(sys.argv[1]), torch.load(Path(sys.argv[3]) / "codec_metadata.pt", weights_only=True)
    feat = torch.load(out / "codec_features.pt", weights_only=True)
    mask = torch.load(out / "codec_valid_mask.pt", weights_only=True)
    rep = json.loads((out / "encoder_report.json").read_text())
    with np.load(sys.argv[2]) as z:
        sig = {k: z[k] for k in z.files}
    F, D = len(meta["frame_ids"]), rep["config"]["d"]
    check("features [F,8,D] bfloat16 CPU", feat.shape == (F, 8, D) and feat.dtype == torch.bfloat16 and feat.device.type == "cpu",
          (tuple(feat.shape), str(feat.dtype)))
    check("mask [F,8] bool CPU", mask.shape == (F, 8) and mask.dtype == torch.bool and mask.device.type == "cpu", tuple(mask.shape))
    check("NaN/Inf 없음", feat.isfinite().all())
    I = meta["frame_types"] == 0
    check("I-frame 은 Motion 만 무효", not mask[I, :4].any() and mask[I, 4:].all(), f"I {int(I.sum())}개")
    has_ref = torch.zeros(F, dtype=torch.bool)
    has_ref[meta["reference_edges"][0]] = True
    check("Motion 유효 = Metadata 에 참조 edge 가 있는 프레임", torch.equal(mask[:, 0], has_ref), f"유효 토큰 {int(mask.sum())}")
    check("무효 자리는 0, 유효 자리는 0 이 아님", not feat[~mask].any() and feat[mask].any(-1).all())

    # 프레임 순서: 섞인 순서로 한 프레임씩 다시 계산해도 같은 행과 가장 가까운가
    enc = build(D, rep["seed"], "cpu", torch.float32, rep["config"]["mv_norm"])
    with torch.inference_mode():
        full = encode(enc, sig, mask, 32, "cpu")
        perm = np.random.default_rng(0).permutation(F)[:24]
        one = torch.stack([encode(enc, {k: sig[k][i:i + 1] for k in ("mv", "residual")}, mask[i:i + 1], 1, "cpu")[0] for i in perm])
    near = torch.cdist(one.flatten(1), full.flatten(1)).argmin(1)
    gap = (full[perm] - one).abs().max()
    check("행 번호 = frame_id (24개를 한 프레임씩 재계산)", torch.equal(near, torch.from_numpy(perm)), f"최대 차이 {float(gap):.1e}")
    check("BF16 과 FP32 결과 차이 2% 이하", rel(feat, full) < .02, f"{rel(feat, full):.4f}")

    # 전달 규격: 무효 토큰을 빼고 Projector(D -> 2048) 에 넣을 수 있는가
    with torch.inference_mode():
        y = torch.nn.Linear(D, 2048).to(torch.bfloat16)(feat[mask])
    check("유효 토큰 -> Linear(D, 2048) BF16", y.shape == (int(mask.sum()), 2048) and y.isfinite().all(), tuple(y.shape))

    # 참고: 학습 전 인코더가 프레임을 얼마나 구별하는가, Motion 분기가 위치를 구별하는가
    def spread(x):
        return float((x - x.mean(0)).flatten(1).norm(dim=1).mean() / x.mean(0).norm())
    print(f"   프레임 사이 토큰 차이(학습 전): Motion {spread(full[~I][:, :4]):.4f}, Residual {spread(full[:, 4:]):.4f}")
    i = int(np.abs(sig["mv"]).mean((1, 2, 3)).argmax())
    mv, mv2 = torch.from_numpy(sig["mv"][i:i + 1]), torch.from_numpy(sig["mv"][i:i + 1, :, ::-1].copy())
    flip = mv2.unfold(2, 16, 16).flip(-1).permute(0, 1, 2, 4, 3).reshape(1, 4, 224, 224)  # 패치 줄만 위아래로, 패치 안은 그대로
    with torch.inference_mode():
        a, b, z = enc.motion(mv), enc.motion(flip), enc.motion(torch.zeros_like(mv))
    print(f"   화면의 패치 줄을 위아래로 뒤집었을 때 Motion 토큰 변화 {rel(b, a):.1e} (MV 를 모두 0 으로 하면 {rel(z, a):.1e})")
    print(f"\n{sum(results)}/{len(results)} PASS")
    sys.exit(not all(results))


if __name__ == "__main__":
    main()
