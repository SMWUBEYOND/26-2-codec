"""hm_encode.py 결과에서 공통 Metadata 를 뽑는다 (Docker 이미지 beyond-codec 안에서 실행).

    python extract_metadata.py <인코딩 폴더> <원본 영상> <출력 폴더> --video-id ID

출력 (형식 설명: docs/METADATA_FORMAT.md)
  codec_metadata.json : 프레임별 원본 Metadata 와 L0/L1 참조
  codec_metadata.pt   : 공통 Interface 4.1 Tensor (CPU)
  block_refs.npz      : 4x4 블록별 L0/L1 참조
출처: TemporalId = NAL 헤더, QP·참조 목록 = HM 디코더 로그, 블록 참조 = cv_reader, timestamp = 원본 영상
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from check_codec_env import parse_dec, read
from check_hevc_inputs import parse_pictures
from hm_encode import run

TYPE_ID = {"I": 0, "P": 1, "B": 2}


def source_timestamps(video, n):
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
               "frame=best_effort_timestamp_time", "-of", "csv=p=0", video])
    ts = [float(x.strip().strip(",")) for x in out.splitlines() if x.strip().strip(",")]
    if len(ts) < n or any(b <= a for a, b in zip(ts, ts[1:])):
        raise RuntimeError("원본 timestamp 가 모자라거나 증가하지 않음")
    return ts[:n]


def build(enc, video, video_id):
    enc = Path(enc)
    info = json.loads((enc / "encode_info.json").read_text())
    if info["mode"] != "segment":
        raise RuntimeError("segment 방식(GOP 별 인코딩)만 지원한다")
    n = info["frames"]
    ts = source_timestamps(video, n)
    pics, _ = parse_pictures(str(enc / "video.bin"))
    rows = parse_dec((enc / "dec.log").read_text())
    blocks = read(enc / "video.bin", skip=("residual", "residual_y", "motion_vector", "motion_vector_qpel"))
    if not len(pics) == len(rows) == len(blocks) == n:
        raise RuntimeError(f"프레임 수 불일치: NAL {len(pics)}, HM {len(rows)}, cv_reader {len(blocks)}, 기대 {n}")

    # 디코딩 순서로 읽으며 화면 번호(frame_id)를 정한다: GOP 첫 화면 번호 + POC
    by_id, gop, start = {}, -1, 0
    for order, (p, r) in enumerate(zip(pics, rows)):
        if p["nal_type"].startswith("IDR"):
            gop, start = gop + 1, order  # GOP 가 닫혀 있어 IDR 앞의 프레임 수 = IDR 의 화면 번호
        if p["temporal_id"] != r["tid"]:
            raise RuntimeError(f"TemporalId 불일치 (decode {order})")
        by_id[start + r["poc"]] = dict(r, decode_order=order, gop_id=gop, start=start, nal=p["nal_type"])
    if sorted(by_id) != list(range(n)):
        raise RuntimeError("화면 번호가 연속이 아님")

    h4, w4 = blocks[0]["ref_idx"].shape[:2]
    ref_idx = np.full((n, h4, w4, 2), -1, np.int8)
    ref_poc = np.full((n, h4, w4, 2), -1, np.int32)
    ref_fid = np.full((n, h4, w4, 2), -1, np.int32)
    frames, edges, ratio = [], [], []
    for i, f in enumerate(blocks):
        r = by_id[i]
        if f["poc"] != r["poc"] or f["pict_type"] != r["type"]:
            raise RuntimeError(f"cv_reader 와 HM 의 프레임이 다름: {i}")
        v = f["ref_idx"] >= 0
        ref_idx[i], ref_poc[i][v] = f["ref_idx"], f["ref_poc"][v]
        ref_fid[i][v] = f["ref_poc"][v] + r["start"]
        refs = {}
        for li, name in enumerate(("L0", "L1")):
            lst = r["refs"][li] if li < len(r["refs"]) else []
            refs[name] = [dict(ref_idx=k, ref_poc=poc, ref_frame_id=r["start"] + poc,
                               used_blocks=int((f["ref_idx"][..., li] == k).sum())) for k, poc in enumerate(lst)]
        for j in np.unique(ref_fid[i][v]):
            edges.append((i, int(j)))
            ratio.append(float((ref_fid[i] == j).any(-1).mean()))
        frames.append(dict(frame_id=i, poc=r["poc"], timestamp=ts[i], frame_type=TYPE_ID[r["type"]],
                           frame_type_name=r["type"], temporal_id=r["tid"], gop_id=r["gop_id"], qp=r["qp"],
                           decode_order=r["decode_order"], nal_type=r["nal"], references=refs))
    referenced = {j for _, j in edges}
    for f in frames:
        f["is_reference"] = f["frame_id"] in referenced

    meta = dict(video_id=video_id, format_version="1.0", num_frames=n, width=info["width"], height=info["height"],
                fps=info["fps"], block_size=4, blocks_per_frame=h4 * w4,
                frame_type_map=dict(TYPE_ID, pad=-1), missing_reference=-1,
                i_frame_ids=[f["frame_id"] for f in frames if f["frame_type"] == 0],
                num_reference_edges=len(edges), encode={k: info[k] for k in ("mode", "bytes", "kbps", "psnr_y")},
                frames=frames)

    def col(k, t=torch.int64):
        return torch.tensor([f[k] for f in frames], dtype=t)

    tensors = dict(frame_ids=col("frame_id"), poc=col("poc"), timestamps=col("timestamp", torch.float32),
                   temporal_ids=col("temporal_id"), frame_types=col("frame_type"), gop_ids=col("gop_id"),
                   frame_valid_mask=torch.ones(n, dtype=torch.bool),
                   reference_edges=torch.tensor(edges, dtype=torch.int64).reshape(-1, 2).T.contiguous(),
                   reference_valid_mask=torch.ones(len(edges), dtype=torch.bool),
                   qp=col("qp"), decode_order=col("decode_order"), is_reference=col("is_reference", torch.bool),
                   reference_block_ratio=torch.tensor(ratio, dtype=torch.float32))
    return meta, tensors, dict(ref_idx=ref_idx, ref_poc=ref_poc, ref_frame_id=ref_fid)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("encoded")
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--video-id", required=True)
    a = ap.parse_args()
    meta, tensors, blocks = build(a.encoded, a.video, a.video_id)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "codec_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    torch.save(tensors, out / "codec_metadata.pt")
    np.savez_compressed(out / "block_refs.npz", **blocks)
    print(f"프레임 {meta['num_frames']}, I-frame {meta['i_frame_ids']}, 참조 edge {meta['num_reference_edges']}")


if __name__ == "__main__":
    main()
