"""temporal_attention 폴더에서 실행

    python -m tests.test_reference_graph                       # 더미만
    python -m tests.test_reference_graph <Metadata 폴더>       # 실제 HM 결과도 확인

폴더에 codec_metadata.json 이 필요하다. codec_metadata.pt 와 block_refs.npz 가 있으면 함께 비교한다.
"""
import json
import sys
from pathlib import Path

import torch

from modules.metadata import (check_features, load_metadata, make_dummy_metadata, pad_metadata, select_frames,
                              to_device)
from modules.reference_graph import build_reference_graph, edges_from_blocks, future_mask, same_gop_mask


def dummy_blocks(m, h=4, w=4):
    """더미 edge 와 같은 결과가 나와야 하는 블록 참조. 첫 줄 블록은 참조가 없다."""
    F = len(m["frame_ids"])
    idx = torch.full((F, h, w, 2), -1, dtype=torch.int8)
    poc = torch.full((F, h, w, 2), -1, dtype=torch.int32)
    for (i, j), lists in zip(m["reference_edges"].T.tolist(), m["reference_lists"].T.tolist()):
        for k in (0, 1):
            if lists[k]:
                idx[i, 1:, :, k] = 0
                poc[i, 1:, :, k] = m["poc"][j].int()
    return idx, poc


def test_dummy():
    m = make_dummy_metadata(65)
    A = build_reference_graph(m)
    assert A.shape == (65, 65) and A.dtype == torch.bool
    rows = {0: [], 8: [0], 4: [0, 8], 1: [0, 2], 28: [24], 31: [30], 32: [], 33: [32, 34], 64: []}
    for i, expected in rows.items():
        assert A[i].nonzero().flatten().tolist() == expected, i
    assert not A.diagonal().any()
    assert future_mask(m).any() and not future_mask(m).all()
    print("그래프 방향, I-frame, 구간 끝: PASS")

    idx, poc = dummy_blocks(m)
    e, missing = edges_from_blocks(m, idx, poc)
    assert not missing
    assert torch.equal(e["reference_edges"], m["reference_edges"])  # 48 블록이 edge 하나로 합쳐짐
    assert torch.equal(e["reference_lists"], m["reference_lists"])
    assert (e["reference_block_ratio"] == 0.75).all()
    print("블록 집계, POC 변환, 중복 제거, L0/L1 보존: PASS")

    bad = poc.clone()
    bad[1, 1, 0, 0] = 99  # GOP 에 없는 POC
    e2, missing = edges_from_blocks(m, idx, bad)
    assert missing == [(1, 0, 99)] and torch.equal(e2["reference_edges"], m["reference_edges"])
    print("없는 참조 처리: PASS")

    off = {**m, "reference_valid_mask": m["reference_valid_mask"].clone()}
    off["reference_valid_mask"][0] = False
    i, j = m["reference_edges"][:, 0]
    assert not build_reference_graph(off)[i, j] and build_reference_graph(off).sum() == A.sum() - 1
    P = build_reference_graph(pad_metadata(m, 70))
    assert torch.equal(P[:65, :65], A) and not P[65:].any() and not P[:, 65:].any()
    print("Validity Mask, Padding: PASS")

    assert same_gop_mask(m).all()
    cross = {**m, "reference_edges": torch.tensor([[33, 33], [32, 31]])}
    assert same_gop_mask(cross).tolist() == [True, False]
    print("GOP 내부·경계 구분: PASS")


def test_gpu():
    if not torch.cuda.is_available():
        print("GPU: 건너뜀 (CUDA 없음)")
        return

    def check(gpu, cpu, name):
        """gpu 가 GPU 에 있고 dtype, shape, 값이 cpu 와 같은지 확인한다."""
        assert gpu.device.type == "cuda", f"{name}: {gpu.device}"
        assert cpu.device.type == "cpu", f"{name}: {cpu.device}"
        assert gpu.dtype == cpu.dtype, f"{name}: {gpu.dtype} != {cpu.dtype}"
        assert torch.equal(gpu.cpu(), cpu), name

    def check_dict(gpu, cpu):
        assert gpu.keys() == cpu.keys()
        for k in cpu:
            check(gpu[k], cpu[k], k)

    m = make_dummy_metadata(65)
    g = to_device(m, "cuda")
    check_dict(g, m)
    print("GPU 이동, dtype 유지: PASS")

    for f in (build_reference_graph, future_mask, same_gop_mask):
        check(f(g), f(m), f.__name__)
    print("GPU 그래프, 미래·GOP 구분 = CPU: PASS")

    # GOP 하나, 띄엄띄엄 고르기, 순서 섞기. 행 번호는 list 와 GPU Tensor 둘 다 받는다
    shuffled = torch.randperm(65, generator=torch.Generator().manual_seed(0)).tolist()
    for rows in (list(range(32, 64)), list(range(0, 65, 2)), shuffled):
        expected = select_frames(m, rows)
        assert expected["reference_edges"].shape[1] > 0
        check_dict(select_frames(g, rows), expected)
        check_dict(select_frames(g, torch.tensor(rows, device="cuda")), expected)
    check_dict(pad_metadata(g, 70), pad_metadata(m, 70))
    print("GPU 프레임 선택, Padding = CPU: PASS")

    x = torch.zeros(65, 8, 512)
    valid = torch.ones(65, 8, dtype=torch.bool)
    check_features(g, x.cuda(), valid.cuda())
    # Metadata, Feature, Mask 중 하나만 다른 장치에 있는 경우
    for args in ((g, x), (m, x.cuda()), (g, x.cuda(), valid), (m, x, valid.cuda())):
        try:
            check_features(*args)
        except ValueError as e:
            assert "장치" in str(e), e  # 다른 검사가 아니라 장치 검사에서 걸려야 함
        else:
            raise AssertionError("장치가 다른데 통과함")
    print("GPU Codec Feature 장치 확인: PASS")


def test_real(folder):
    folder = Path(folder)
    data = json.loads((folder / "codec_metadata.json").read_text(encoding="utf-8"))
    m = load_metadata(folder / "codec_metadata.json")
    A = build_reference_graph(m)
    E = m["reference_edges"].shape[1]
    assert len(m["frame_ids"]) == data["num_frames"]
    assert E == data["num_reference_edges"] == int(A.sum())
    assert (m["frame_types"] == 0).nonzero().flatten().tolist() == data["i_frame_ids"]
    assert not A[m["frame_types"] == 0].any() and A[m["frame_types"] != 0].any(1).all()
    assert torch.equal(A.any(0), m["is_reference"])
    d, t = m["decode_order"], m["temporal_ids"]
    i, j = m["reference_edges"]
    assert (d[j] < d[i]).all() and (t[j] <= t[i]).all()
    inside = same_gop_mask(m)
    future = int(future_mask(m).sum())
    print(f"실제 JSON: PASS  프레임 {len(t)}, edge {E} (과거 {E - future}, 미래 {future}), "
          f"GOP 경계 참조 {int((~inside).sum())}")

    if (folder / "codec_metadata.pt").exists():
        pt = load_metadata(folder / "codec_metadata.pt")
        assert all(torch.equal(pt[k], m[k]) for k in pt if k in m)
        print("JSON = PT: PASS")
    else:
        print("JSON = PT: 건너뜀 (codec_metadata.pt 없음)")
    if (folder / "block_refs.npz").exists():
        import numpy as np
        b = np.load(folder / "block_refs.npz")
        e, missing = edges_from_blocks(m, b["ref_idx"], b["ref_poc"])
        assert not missing
        assert torch.equal(e["reference_edges"], m["reference_edges"])
        assert torch.equal(e["reference_lists"], m["reference_lists"])
        print("실제 블록 집계 = JSON: PASS")
    else:
        print("실제 블록 집계: 건너뜀 (block_refs.npz 없음)")


if __name__ == "__main__":
    test_dummy()
    test_gpu()
    if len(sys.argv) > 1:
        test_real(sys.argv[1])
    else:
        print("실제 Metadata: 건너뜀 (폴더를 지정하지 않음)")
