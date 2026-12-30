"""extract_metadata.py 결과 검사. 저장된 파일만 다시 읽어 규칙을 확인한다.

    python check_metadata.py <Metadata 폴더> [--encoded <인코딩 폴더> --video <원본 영상>]

--encoded, --video 를 주면 HM 복원 화면을 원본과 비교해 프레임 번호가 밀리지 않았는지도 확인한다.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

I64, F32, BOOL = torch.int64, torch.float32, torch.bool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--encoded")
    ap.add_argument("--video")
    a = ap.parse_args()
    d = Path(a.folder)
    m = json.loads((d / "codec_metadata.json").read_text(encoding="utf-8"))
    t = torch.load(d / "codec_metadata.pt", weights_only=True)
    b = np.load(d / "block_refs.npz")
    fr, n, E = m["frames"], m["num_frames"], m["num_reference_edges"]
    bad = 0

    def check(name, ok, detail=""):
        nonlocal bad
        bad += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")

    spec = dict(frame_ids=((n,), I64), poc=((n,), I64), timestamps=((n,), F32), temporal_ids=((n,), I64),
                frame_types=((n,), I64), gop_ids=((n,), I64), frame_valid_mask=((n,), BOOL),
                reference_edges=((2, E), I64), reference_valid_mask=((E,), BOOL))
    check("Tensor shape·dtype = Interface 4.1",
          all(tuple(t[k].shape) == s and t[k].dtype == dt and t[k].device.type == "cpu" for k, (s, dt) in spec.items()))
    check("frame_id 가 0부터 연속 (Display Order)", t["frame_ids"].tolist() == list(range(n)), n)
    check("timestamp 증가", bool((t["timestamps"].diff() > 0).all()), f"{t['timestamps'][0]:.2f}~{t['timestamps'][-1]:.2f}초")
    check("decode_order 는 0~F-1 을 한 번씩", sorted(t["decode_order"].tolist()) == list(range(n)))
    keys = [(f["gop_id"], f["poc"]) for f in fr]
    check("(gop_id, poc) 중복 없음", len(set(keys)) == n, f"poc 만 쓰면 {n - len({k[1] for k in keys})}개 겹침")
    gop0 = {g: min(f["frame_id"] for f in fr if f["gop_id"] == g) for g in {f["gop_id"] for f in fr}}
    check("I-frame = 각 GOP 첫 프레임", m["i_frame_ids"] == sorted(gop0.values()), m["i_frame_ids"])

    cur, ref = t["reference_edges"]
    check("edge 번호 범위·중복 없음", 0 <= int(ref.min()) and int(ref.max()) < n
          and len(set(map(tuple, t["reference_edges"].T.tolist()))) == E, E)
    check("I-frame 은 참조하지 않음", not bool((t["frame_types"][cur] == 0).any()))
    check("B-frame 은 모두 참조가 있음", set(cur.tolist()) == set(torch.nonzero(t["frame_types"]).flatten().tolist()))
    check("GOP 를 넘는 참조 없음", bool((t["gop_ids"][cur] == t["gop_ids"][ref]).all()))
    check("참조 프레임이 먼저 디코딩됨", bool((t["decode_order"][ref] < t["decode_order"][cur]).all()))
    check("더 높은 TemporalId 를 참조하지 않음", bool((t["temporal_ids"][ref] <= t["temporal_ids"][cur]).all()))
    check("is_reference = edge 의 참조 대상", torch.equal(torch.nonzero(t["is_reference"]).flatten(), ref.unique()))

    # 블록 파일, HM 참조 목록, edge 가 서로 맞는지
    fid, idx, poc = b["ref_frame_id"], b["ref_idx"], b["ref_poc"]
    v = idx >= 0
    check("없는 참조는 ref_idx·ref_poc·ref_frame_id 모두 -1", bool((fid[~v] == -1).all() and (poc[~v] == -1).all()))
    start = np.array([gop0[f["gop_id"]] for f in fr])[:, None, None, None]
    check("ref_frame_id = GOP 시작 + ref_poc", bool((fid == poc + start)[v].all()))
    from_blocks = {(i, int(j)) for i in range(n) for j in np.unique(fid[i][v[i]])}
    check("블록 집계 = edge", from_blocks == set(map(tuple, t["reference_edges"].T.tolist())))
    ok, unused = True, 0
    for f in fr:
        for li, name in enumerate(("L0", "L1")):
            for r in f["references"][name]:
                sel = idx[f["frame_id"], ..., li] == r["ref_idx"]
                ok &= int(sel.sum()) == r["used_blocks"] and bool((fid[f["frame_id"], ..., li][sel] == r["ref_frame_id"]).all())
        listed = {r["ref_frame_id"] for lst in f["references"].values() for r in lst}
        used = {int(j) for i, j in zip(cur, ref) if int(i) == f["frame_id"]}
        ok &= used <= listed
        unused += len(listed - used)
    check("블록 참조 = HM 참조 목록", ok, f"목록에만 있고 안 쓰인 참조 {unused}개")
    same = all(torch.equal(t[k], torch.tensor([f[j] for f in fr], dtype=t[k].dtype)) for k, j in
               dict(poc="poc", temporal_ids="temporal_id", frame_types="frame_type", gop_ids="gop_id", qp="qp",
                    decode_order="decode_order", timestamps="timestamp", is_reference="is_reference").items())
    check("JSON = PT", same)

    if a.encoded and a.video:
        import subprocess
        w, h = m["width"], m["height"]

        def gray(src, vf):
            raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", src, "-vf", vf, "-fps_mode", "passthrough",
                                  "-frames:v", str(n), "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"],
                                 stdout=subprocess.PIPE, check=True).stdout
            return np.frombuffer(raw, np.uint8).reshape(-1, h * 3 // 2, w)[:, :h].astype(np.float32)

        if max(w, h) > 448:  # 원본 해상도는 메모리를 넘으므로 둘 다 줄여서 비교
            w, h = 448, 252
        s, r = (gray(x, f"scale={w}:{h}:flags=bicubic") for x in (a.video, str(Path(a.encoded) / "video.bin")))
        dup = [i for i in range(1, n) if float(((s[i] - s[i - 1]) ** 2).mean()) < 1.0]

        def shifted(rec):
            """앞뒤 2장 안에서 원본 i 보다 다른 장과 더 비슷한 프레임. 두 원본이 사실상 같으면(MSE < 1) 제외."""
            bad_ids = []
            for i in range(n):
                j = min(range(max(0, i - 2), min(n, i + 3)), key=lambda k: float(((rec[i] - s[k]) ** 2).mean()))
                if j != i and float(((s[i] - s[j]) ** 2).mean()) >= 1.0:
                    bad_ids.append(i)
            return bad_ids

        wrong = shifted(r) if len(r) == n else ["프레임 수 다름"]
        check("복원 화면 i = 원본 i", not wrong, f"어긋남 {wrong}, 원본의 반복 프레임 {len(dup)}개 {dup}")
        caught = len(shifted(np.concatenate([r[1:], r[-1:]])))
        check("검사 자체 확인: 한 칸 민 영상은 잡아냄", caught > n * 0.8, f"{caught}/{n}")

    print("TemporalId:", dict(sorted(Counter(t["temporal_ids"].tolist()).items())),
          "| 유형:", dict(Counter(f["frame_type_name"] for f in fr)),
          "| QP:", {k: sorted({f["qp"] for f in fr if f["temporal_id"] == k and f["frame_type"]}) for k in range(4)},
          "| 참조되는 프레임:", int(t["is_reference"].sum()))
    past = int((ref < cur).sum())
    print(f"edge {E}: 과거 {past}, 미래 {E - past}")
    print("전체 통과" if not bad else f"실패 {bad}개")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
