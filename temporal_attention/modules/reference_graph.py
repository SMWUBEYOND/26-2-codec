"""프레임 참조 그래프. A[i, j] = True 는 프레임 i 가 프레임 j 를 참조한다는 뜻이다.

self-loop 는 넣지 않는다. I-frame 행은 모두 False 이므로 Attention Mask 로 쓸 때 자기 프레임을 추가해야 한다.
"""
import torch

from modules.metadata import frame_index


def edges_from_lists(frames):
    """codec_metadata.json 의 L0/L1 목록을 프레임 단위 edge 로 모은다.

    블록이 실제로 쓴 참조(used_blocks > 0)만 넣고, 같은 프레임 쌍은 하나로 합친다.
    어느 목록에서 왔는지는 reference_lists [2, E] 에 남긴다.
    edge 번호는 frames 안의 순서다.
    """
    row = {f["frame_id"]: i for i, f in enumerate(frames)}
    found = {}
    for i, f in enumerate(frames):
        for k, name in enumerate(("L0", "L1")):
            for r in f["references"][name]:
                if r["used_blocks"] == 0:
                    continue
                if r["ref_frame_id"] not in row:
                    raise ValueError(f"{f['frame_id']}번이 참조한 {r['ref_frame_id']}번 프레임이 없음")
                found.setdefault((i, row[r["ref_frame_id"]]), [False, False])[k] = True
    return _pack(found)


def edges_from_blocks(meta, ref_idx, ref_poc):
    """block_refs.npz 의 블록 참조를 프레임 단위 edge 로 모은다.

    ref_idx, ref_poc: [F, H/4, W/4, 2], 마지막 축은 L0, L1.
    참조가 없는 블록은 ref_idx == -1 로 판단한다. ref_poc 는 같은 GOP 안에서 행 번호로 바꾼다.
    돌려주는 값: (edge dict, 찾지 못한 참조 목록 [(행, 목록 번호, POC)])
    """
    ref_idx, ref_poc = torch.as_tensor(ref_idx), torch.as_tensor(ref_poc)
    F = len(meta["frame_ids"])
    if ref_idx.shape != ref_poc.shape or ref_idx.ndim != 4 or ref_idx.shape[0] != F or ref_idx.shape[-1] != 2:
        raise ValueError(f"블록 참조는 [{F}, H/4, W/4, 2] 여야 함")
    index, gops = frame_index(meta), meta["gop_ids"].tolist()
    blocks = ref_idx.shape[1] * ref_idx.shape[2]
    found, ratio, missing = {}, {}, []
    for i in meta["frame_valid_mask"].nonzero().flatten().tolist():
        used = ref_idx[i] >= 0
        for p in ref_poc[i][used].unique().tolist():
            hit = used & (ref_poc[i] == p)
            lists = hit.flatten(0, 1).any(0).tolist()
            j = index.get((gops[i], p))
            if j is None:
                missing += [(i, k, p) for k in (0, 1) if lists[k]]
                continue
            found[i, j] = lists
            ratio[i, j] = hit.any(-1).sum().item() / blocks
    out = _pack(found)
    out["reference_block_ratio"] = torch.tensor([ratio[e] for e in sorted(ratio)], dtype=torch.float32)
    return out, missing


def _pack(found):
    keys = sorted(found)
    return {
        "reference_edges": torch.tensor(keys, dtype=torch.int64).reshape(-1, 2).T.contiguous(),
        "reference_valid_mask": torch.ones(len(keys), dtype=torch.bool),
        "reference_lists": torch.tensor([found[k] for k in keys], dtype=torch.bool).reshape(-1, 2).T.contiguous(),
    }


def build_reference_graph(meta):
    """[F, F] bool. 유효한 edge 만 넣는다. 같은 edge 가 여러 번 있어도 결과는 같다."""
    F = len(meta["frame_ids"])
    i, j = meta["reference_edges"][:, meta["reference_valid_mask"]]
    A = torch.zeros(F, F, dtype=torch.bool, device=i.device)
    A[i, j] = True
    return A


def same_gop_mask(meta):
    """[E] bool. True 는 GOP 내부 참조, False 는 GOP 경계를 넘는 참조다. reference_valid_mask 와 함께 쓴다."""
    i, j = meta["reference_edges"]
    return meta["gop_ids"][i] == meta["gop_ids"][j]


def future_mask(meta):
    """[E] bool. True 는 미래 프레임 참조다. L0/L1 이 아니라 행 번호로 판단한다. reference_valid_mask 와 함께 쓴다."""
    i, j = meta["reference_edges"]
    return j > i
