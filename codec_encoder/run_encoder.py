"""실제 Pilot 신호 전체를 Codec Encoder 에 넣어 codec_features, codec_valid_mask 를 만든다.

    python run_encoder.py <인코딩 폴더> <Metadata 폴더> <출력 폴더> [--dim 512] [--device cpu|cuda] [--train-frames 32 64]
    python run_encoder.py --signals signals.npz <출력 폴더> ...       # cv_reader 가 없는 PC (예: 3060)

출력 (명세서 5.2, CPU Tensor, 행 번호 = frame_id)
  codec_features.pt   [F, 8, D] bfloat16   토큰 0~3 Motion, 4~7 Residual
  codec_valid_mask.pt [F, 8] bool          참조가 하나도 없는 프레임(I-frame)의 Motion 은 False, 그 자리 특징은 0
  encoder_report.json 설정, 처리 시간, GPU 메모리
주의: 가중치는 학습 전 임의 초기값(--seed)이다. 연결 확인용이며 의미 있는 특징이 아니다.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from cope_delta_encoder import DeltaEncoder, config_codec, count_params


def extract(encoded, metadata, out):
    """cv_reader -> 224 신호. Metadata 의 프레임 순서(poc, 유형)와 같은지 확인하고 signals.npz 로 저장한다."""
    from check_codec_env import read
    from codec_signals import to_input
    meta = torch.load(Path(metadata) / "codec_metadata.pt", weights_only=True)
    t = time.time()
    frames = read(Path(encoded) / "video.bin", skip=("residual", "motion_vector"))
    t_read = time.time() - t
    kind = {"I": 0, "P": 1, "B": 2}
    if [f["poc"] for f in frames] != meta["poc"].tolist() or \
            [kind[f["pict_type"]] for f in frames] != meta["frame_types"].tolist():
        raise RuntimeError("신호와 Metadata 의 프레임 순서가 다름")
    t = time.time()
    x = [to_input(f) for f in frames]
    sig = dict(mv=np.stack([a[0] for a in x]).astype(np.float32), mv_mask=np.stack([a[1] for a in x]),
               residual=np.stack([a[2] for a in x]).astype(np.float32),
               frame_ids=meta["frame_ids"].numpy(), frame_types=meta["frame_types"].numpy())
    sec = dict(cv_reader=round(t_read, 2), resize=round(time.time() - t, 2))
    np.savez_compressed(Path(out) / "signals.npz", **sig)
    return sig, sec


def valid_mask(sig):
    """[F, 8]. Motion = 프레임 안에 참조가 하나라도 있으면 유효. Residual = 추출된 모든 프레임에서 유효."""
    m = torch.ones(len(sig["frame_ids"]), 8, dtype=torch.bool)
    m[:, :4] = torch.from_numpy(sig["mv_mask"].any((1, 2, 3)))[:, None]
    return m


def build(dim, seed, device, dtype, mv_norm="fixed"):
    torch.manual_seed(seed)
    return DeltaEncoder(config_codec(dim, mv_norm)).eval().to(device=device, dtype=dtype)


@torch.inference_mode()
def encode(enc, sig, mask, batch, device):
    out = []
    for i in range(0, len(mask), batch):
        y = enc(torch.from_numpy(sig["mv"][i:i + batch]).to(device), torch.from_numpy(sig["residual"][i:i + batch]).to(device))
        out.append(y * mask[i:i + batch, :, None].to(device))
    return torch.cat(out)


def train_probe(dim, seed, device, dtype, sig, n):
    """n 프레임을 한 번에 넣어 forward + backward 했을 때의 메모리 (인코더만, optimizer 상태 제외)"""
    enc = build(dim, seed, device, dtype).train()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    try:
        t = time.time()
        enc(torch.from_numpy(sig["mv"][:n]).to(device), torch.from_numpy(sig["residual"][:n]).to(device)).float().pow(2).mean().backward()
        if device == "cuda":
            torch.cuda.synchronize()
        bad = [k for k, p in enc.named_parameters() if p.grad is None or not p.grad.isfinite().all()]
        return dict(frames=n, seconds=round(time.time() - t, 3), bad_gradients=len(bad),
                    peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3) if device == "cuda" else None)
    except torch.cuda.OutOfMemoryError:
        return dict(frames=n, out_of_memory=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--signals")
    ap.add_argument("--dim", type=int, default=512, choices=(512, 2048))
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=1, help="시간 측정 반복 (중앙값). GPU 는 준비 실행 1회를 따로 한다")
    ap.add_argument("--train-frames", type=int, nargs="*", default=[])
    a = ap.parse_args()
    if len(a.paths) != (1 if a.signals else 3):
        ap.error("경로는 <인코딩 폴더> <Metadata 폴더> <출력 폴더>, --signals 를 쓰면 <출력 폴더> 하나")
    if a.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA 를 쓸 수 없음")
    out = Path(a.paths[-1])
    out.mkdir(parents=True, exist_ok=True)
    if a.signals:
        with np.load(a.signals) as z:
            sig, sec = {k: z[k] for k in z.files}, {}
    else:
        sig, sec = extract(a.paths[0], a.paths[1], out)
    dtype = getattr(torch, a.dtype)
    enc, mask = build(a.dim, a.seed, a.device, dtype), valid_mask(sig)
    gpu = a.device == "cuda"
    if gpu:
        encode(enc, sig, mask, a.batch, a.device)
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(a.repeat):
        t = time.time()
        feat = encode(enc, sig, mask, a.batch, a.device)
        if gpu:
            torch.cuda.synchronize()
        times.append(time.time() - t)
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 3) if gpu else None
    feat = feat.cpu().contiguous()
    if not feat.isfinite().all():
        raise RuntimeError("NaN 또는 Inf 가 있음")
    torch.save(feat, out / "codec_features.pt")
    torch.save(mask, out / "codec_valid_mask.pt")
    s = float(np.median(times))
    rep = dict(untrained_weights=True, seed=a.seed, shape=list(feat.shape), dtype=str(feat.dtype), valid_tokens=int(mask.sum()),
               parameters=count_params(enc), config=vars(enc.cfg), device=torch.cuda.get_device_name() if gpu else platform.machine() + " CPU",
               torch=torch.__version__, batch=a.batch, seconds=dict(sec, encoder=round(s, 3)),
               encoder_ms_per_frame=round(s / len(mask) * 1000, 2), peak_gib_inference=peak)
    del enc
    rep["train_forward_backward"] = [train_probe(a.dim, a.seed, a.device, dtype, sig, n) for n in a.train_frames]
    (out / "encoder_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
