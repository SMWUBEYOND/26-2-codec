"""Closed GOP 방식 비교: open / idr / segment 를 같은 영상으로 인코딩해 GOP 경계를 넘는 참조를 센다.

    python compare_gop_modes.py <영상> <작업 폴더> [--frames 96] [--size 224x224]

GOP = 화면 순서로 I-frame 부터 다음 I-frame 직전까지 (gop_id = 화면 번호 // 32).
IDR 마다 POC 가 다시 시작되므로 참조의 화면 번호는 frame_idx + (ref_poc - poc) 로 구한다.
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from check_codec_env import parse_dec, read
from check_hevc_inputs import parse_pictures
from hm_encode import INTRA_PERIOD, encode_yuv, probe, to_yuv


def analyse(out, n):
    pics, nal = parse_pictures(str(out / "video.bin"))
    rows = parse_dec((out / "dec.log").read_text())
    assert len(rows) == len(pics) == n and [p["temporal_id"] for p in pics] == [r["tid"] for r in rows]
    # 디코딩 순서 → 화면 번호: IDR 의 화면 번호 + POC
    base, idr = 0, -1
    for p, r in zip(pics, rows):
        if p["nal_type"].startswith("IDR"):
            idr += 1
            base = idr * INTRA_PERIOD
        r["disp"], r["nal"] = base + r["poc"], p["nal_type"]
        r["ref_disp"] = [base + x for lst in r["refs"] for x in lst]
    d = {r["disp"]: r for r in rows}
    fr = read(out / "video.bin")
    order_ok = sorted(d) == list(range(n)) and len(fr) == n and all(
        f["poc"] == d[i]["poc"] and f["pict_type"] == d[i]["type"] for i, f in enumerate(fr))
    cross_list, cross_used, one_side, edges = [], [], [], 0
    for i, f in enumerate(fr):
        g = i // INTRA_PERIOD
        if any(x // INTRA_PERIOD != g for x in d[i]["ref_disp"]):
            cross_list.append(i)
        v = f["ref_idx"] >= 0
        used = {int(x) for x in np.unique(i + f["ref_poc"][v] - f["poc"])}
        assert used <= set(d[i]["ref_disp"]), i
        edges += len(used)
        if any(x // INTRA_PERIOD != g for x in used):
            cross_used.append(i)
        if used and not any(x // INTRA_PERIOD == g for x in used):
            one_side.append(i)
    return dict(order_ok=bool(order_ok), types=dict(Counter(r["type"] for r in rows)),
                temporal_ids={t: c for t, c in sorted(Counter(r["tid"] for r in rows).items())},
                poc_range=[min(r["poc"] for r in rows), max(r["poc"] for r in rows)], nal=nal,
                frames_crossing_list=cross_list, frames_crossing_used=cross_used,
                frames_only_other_gop=one_side, edges=edges,
                tail=[dict(frame=i, tid=d[i]["tid"], qp=d[i]["qp"], refs=sorted(set(d[i]["ref_disp"])))
                      for i in range(24, min(33, n))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--size", default="224x224")
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = probe(a.video)
    to_yuv(a.video, out / "input.yuv", w, h, a.frames)
    modes = ["open", "idr", "segment"]
    with ThreadPoolExecutor(3) as ex:
        info = list(ex.map(lambda m: encode_yuv(out / "input.yuv", out / m, w, h, src["fps"], a.frames, m), modes))
    rep = {}
    for m, i in zip(modes, info):
        rep[m] = {**i, **analyse(out / m, a.frames)}
        print(f"== {m}")
        for k, v in rep[m].items():
            if k == "tail":
                for t in v:
                    print("    ", t)
            else:
                print(f"   {k}: {v}")
    (out / "gop_modes.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
