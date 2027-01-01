"""temporal_attention 폴더에서 실행: python -m tests.test_metadata"""
import tempfile
from pathlib import Path

import torch

from modules.metadata import (check_features, frame_index, gop_slices, load_metadata, make_dummy_metadata,
                              pad_metadata, select_frames, sort_by_display_order, to_device, validate_metadata)


def raises(f, *args):
    try:
        f(*args)
    except ValueError:
        return True
    return False


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a)


def main():
    m = make_dummy_metadata(65)
    assert m["temporal_ids"][:9].tolist() == [0, 3, 2, 3, 1, 3, 2, 3, 0]
    assert m["frame_types"].unique().tolist() == [0, 2]
    assert (m["frame_types"] == 0).nonzero().flatten().tolist() == [0, 32, 64]
    print("더미 생성, Frame Type, TemporalId: PASS")

    index = frame_index(m)
    assert index[0, 5] == 5 and index[1, 5] == 37
    assert [(g, s.start, s.stop) for g, s in gop_slices(m).items()] == [(0, 0, 32), (1, 32, 64), (2, 64, 65)]
    print("Frame ID·POC 대응, GOP 구분: PASS")

    # 디코딩 순서처럼 섞인 입력도 원래대로 돌아오고 edge 도 따라온다
    shuffled = select_frames(m, torch.randperm(65, generator=torch.Generator().manual_seed(0)))
    assert not torch.equal(shuffled["frame_ids"], m["frame_ids"])
    assert same(sort_by_display_order(shuffled), m)
    with tempfile.TemporaryDirectory() as d:
        torch.save(shuffled, Path(d) / "codec_metadata.pt")
        assert same(load_metadata(Path(d) / "codec_metadata.pt"), m)
    print("Display Order 정렬, .pt 읽기: PASS")

    # 두 번째 GOP 만 자르면 edge 가 새 행 번호로 바뀐다
    part = select_frames(m, range(32, 64))
    validate_metadata(part)
    assert part["frame_ids"][0] == 32 and part["reference_edges"].max() < 32
    first = m["reference_edges"][:, m["reference_edges"][0] < 32]
    assert torch.equal(part["reference_edges"], first)
    print("프레임 선택: PASS")

    p = pad_metadata(m, 70)
    validate_metadata(p)
    assert p["frame_valid_mask"].sum() == 65 and (p["frame_types"][65:] == -1).all()
    print("Padding, Validity Mask: PASS")

    check_features(m, torch.zeros(65, 8, 512), torch.ones(65, 8, dtype=torch.bool))
    assert raises(check_features, m, torch.zeros(64, 8, 512))
    assert raises(check_features, p, torch.zeros(70, 8, 512), torch.ones(70, 8, dtype=torch.bool))
    print("Codec Feature 프레임 수: PASS")

    for key, value in (("temporal_ids", 4), ("frame_types", 3), ("frame_ids", 0), ("poc", 0)):
        bad = {k: v.clone() for k, v in m.items()}
        bad[key][1] = value
        assert raises(validate_metadata, bad), key
    assert raises(validate_metadata, {**m, "poc": m["poc"].float()})
    print("잘못된 입력 거부: PASS")

    if torch.cuda.is_available():
        g = to_device(m, "cuda")
        validate_metadata(g)
        assert same(to_device(sort_by_display_order(to_device(shuffled, "cuda")), "cpu"), m)
        print("GPU: PASS")
    else:
        print("GPU: 건너뜀 (CUDA 없음)")


if __name__ == "__main__":
    main()
