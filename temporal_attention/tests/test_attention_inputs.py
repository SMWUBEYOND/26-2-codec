"""temporal_attention 폴더에서 실행

    python -m tests.test_attention_inputs                                   # 더미
    python -m tests.test_attention_inputs <codec_metadata.json 또는 .pt>    # 실제 Metadata + 더미 Feature
"""
import sys

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from modules.attention_inputs import (check_attention_inputs, flatten_tokens, make_codec_valid_mask,
                                      make_dummy_features, token_attention_mask)
from modules.metadata import load_metadata, make_dummy_metadata, pad_metadata, select_frames, to_device
from modules.reference_graph import build_reference_graph


def rejected(*args):
    try:
        check_attention_inputs(*args)
    except ValueError:
        return True
    return False


def check(meta, name):
    F = len(meta["frame_ids"])
    x, mask, A = make_dummy_features(meta), make_codec_valid_mask(meta), build_reference_graph(meta)
    assert x.shape == (F, 8, 512) and x.dtype == torch.bfloat16 and mask.shape == (F, 8)
    check_attention_inputs(meta, x, mask, A)

    is_i, valid = meta["frame_types"] == 0, meta["frame_valid_mask"]
    assert not mask[is_i, :4].any() and mask[is_i, 4:].all() and mask[valid & ~is_i].all()
    M = int(valid.sum()) * 8 - int(is_i.sum()) * 4
    assert int(mask.sum()) == M

    # Feature 에 frame_id 를 적어 두고, 모은 뒤에도 토큰과 프레임 번호가 맞는지 본다
    tagged = meta["frame_ids"][:, None, None].expand(F, 8, 1)
    tokens, rows = flatten_tokens(tagged, mask)
    assert torch.equal(tokens[:, 0], meta["frame_ids"][rows]) and (rows.diff() >= 0).all()

    # 토큰마다 볼 수 있는 프레임 = 자기 프레임 + 참조한 프레임
    T = token_attention_mask(A, rows)
    assert T.shape == (M, M) and T.any(1).all()
    refs = {}
    for i, j in meta["frame_ids"][meta["reference_edges"]].T.tolist():
        refs.setdefault(i, set()).add(j)
    ids = meta["frame_ids"][rows]
    for m in range(M):
        f = int(ids[m])
        assert set(ids[T[m]].tolist()) == refs.get(f, set()) | {f}

    # 참조하지 않는 프레임을 바꿔도 결과가 같아야 한다
    q, rows = flatten_tokens(x.float(), mask)
    out = sdpa(q[None], q[None], q[None], attn_mask=T[None])[0]
    assert out.isfinite().all()
    last = int(rows[-1])
    changed = q.clone()
    changed[rows == last] += 1
    out2 = sdpa(changed[None], changed[None], changed[None], attn_mask=T[None])[0]
    sees = T[:, rows == last].any(1)
    assert torch.allclose(out[~sees], out2[~sees], atol=1e-5) and not torch.allclose(out[sees], out2[sees], atol=1e-2)
    print(f"{name}: PASS  프레임 {F}, 유효 토큰 {M}, 볼 수 있는 토큰 쌍 {T.float().mean():.1%}")
    return x, mask, A


def main():
    m = make_dummy_metadata(65)
    x, mask, A = check(m, "더미")
    check(pad_metadata(m, 70), "Padding")
    check(select_frames(m, range(32, 64)), "두 번째 GOP 만 선택")

    wrong = mask.clone()
    wrong[0, 0] = True
    assert rejected(m, x, wrong, A)               # I-frame Motion 이 유효
    assert rejected(m, x[:64], mask[:64], A)      # 프레임 수가 다름
    assert rejected(m, x, mask, A[:64, :64])      # 그래프 크기가 다름
    assert rejected(m, x[..., :256], mask, A)     # 차원이 다름
    print("잘못된 입력 거부: PASS")

    if torch.cuda.is_available():
        g = to_device(m, "cuda")
        gx, gmask, gA = check(g, "GPU")
        assert rejected(g, gx, mask, gA)          # Mask 만 CPU
        assert rejected(g, gx, gmask, A)          # 그래프만 CPU
        print("GPU 장치가 다른 입력 거부: PASS")
    else:
        print("GPU: 건너뜀 (CUDA 없음)")
    if len(sys.argv) > 1:
        check(load_metadata(sys.argv[1]), "실제 Metadata + 더미 Feature")


if __name__ == "__main__":
    main()
