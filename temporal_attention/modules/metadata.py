"""공통 Metadata 읽기와 전처리 (형식: codec_encoder/docs/METADATA_FORMAT.md)

Metadata 는 Tensor dict 다. 프레임 Tensor 는 Display Order 로 정렬한다.
reference_edges 의 번호는 frame_id 가 아니라 이 dict 의 행 번호다. 자르지 않은 영상에서는 둘이 같다.
"""
import json
from pathlib import Path

import torch

# 공통 Interface 의 값. HEVC 표준의 slice_type 번호와 다르다.
FRAME_TYPE = {"I": 0, "P": 1, "B": 2, "pad": -1}
MAX_TEMPORAL_ID = 3

# 이름: (dtype, padding 값)
FRAME_KEYS = {
    "frame_ids": (torch.int64, -1),
    "poc": (torch.int64, -1),
    "timestamps": (torch.float32, 0.0),
    "temporal_ids": (torch.int64, -1),
    "frame_types": (torch.int64, FRAME_TYPE["pad"]),
    "gop_ids": (torch.int64, -1),
    "frame_valid_mask": (torch.bool, False),
}
OPTIONAL_FRAME_KEYS = {
    "qp": (torch.int64, -1),
    "decode_order": (torch.int64, -1),
    "is_reference": (torch.bool, False),
}
ALL_FRAME_KEYS = {**FRAME_KEYS, **OPTIONAL_FRAME_KEYS}
EDGE_KEYS = {
    "reference_edges": torch.int64,        # [2, E] 0행 current, 1행 reference
    "reference_valid_mask": torch.bool,    # [E]
    "reference_lists": torch.bool,         # [2, E] 선택. 0행 L0, 1행 L1 에서 참조했는지
    "reference_block_ratio": torch.float32,  # [E] 선택
}


def load_metadata(path, device="cpu"):
    """codec_metadata.pt 또는 .json 을 읽어 정렬하고 검사한다."""
    path = Path(path)
    if path.suffix == ".json":
        meta = metadata_from_json(json.loads(path.read_text(encoding="utf-8")))
    else:
        meta = torch.load(path, map_location="cpu", weights_only=True)
    meta = sort_by_display_order(set_dtypes(meta))
    validate_metadata(meta)
    return to_device(meta, device)


def metadata_from_json(data):
    """JSON 을 Tensor dict 로 바꾼다. 참조는 실제로 쓴 블록이 있는 것만 넣는다."""
    from modules.reference_graph import edges_from_lists

    frames = data["frames"]
    meta = {
        "frame_ids": [f["frame_id"] for f in frames],
        "poc": [f["poc"] for f in frames],
        "timestamps": [f["timestamp"] for f in frames],
        "temporal_ids": [f["temporal_id"] for f in frames],
        "frame_types": [FRAME_TYPE[f["frame_type_name"]] for f in frames],
        "gop_ids": [f["gop_id"] for f in frames],
        "frame_valid_mask": [True] * len(frames),
        "qp": [f["qp"] for f in frames],
        "decode_order": [f["decode_order"] for f in frames],
        "is_reference": [f["is_reference"] for f in frames],
    }
    return {**meta, **edges_from_lists(frames)}


def set_dtypes(meta):
    """정해진 dtype 으로 맞춘다."""
    dtypes = {**{k: v[0] for k, v in ALL_FRAME_KEYS.items()}, **EDGE_KEYS}
    missing = (set(FRAME_KEYS) | {"reference_edges", "reference_valid_mask"}) - set(meta)
    if missing:
        raise ValueError(f"Metadata 에 없는 항목: {sorted(missing)}")
    return {k: torch.as_tensor(v, dtype=dtypes.get(k)) for k, v in meta.items()}


def to_device(meta, device):
    return {k: v.to(device) for k, v in meta.items()}


def select_frames(meta, rows):
    """rows 순서대로 프레임을 고르고 reference_edges 를 새 행 번호로 바꾼다.

    고르지 않은 프레임이 들어간 edge 와 유효하지 않은 edge 는 제거한다.
    """
    F = len(meta["frame_ids"])
    rows = torch.as_tensor(rows, dtype=torch.int64, device=meta["frame_ids"].device)
    if len(rows.unique()) != len(rows):
        raise ValueError("같은 프레임을 두 번 고를 수 없음")
    new_row = torch.full((F,), -1, dtype=torch.int64, device=rows.device)
    new_row[rows] = torch.arange(len(rows), device=rows.device)
    out = {k: v[rows] if k in ALL_FRAME_KEYS else v for k, v in meta.items()}
    valid = meta["reference_valid_mask"]
    edges = new_row[meta["reference_edges"].masked_fill(~valid, 0)]
    keep = valid & (edges >= 0).all(0)
    for k in EDGE_KEYS:
        if k in meta:
            out[k] = (edges if k == "reference_edges" else meta[k])[..., keep]
    return out


def sort_by_display_order(meta):
    """timestamp 가 아니라 frame_id 기준으로 정렬한다. padding 은 맨 뒤로 보낸다."""
    key = meta["frame_ids"].masked_fill(~meta["frame_valid_mask"], torch.iinfo(torch.int64).max)
    order = torch.argsort(key, stable=True)
    if torch.equal(order, torch.arange(len(order), device=order.device)):
        return meta
    return select_frames(meta, order)


def validate_metadata(meta):
    """형식이 틀리면 ValueError 를 낸다."""
    def need(ok, message):
        if not bool(ok):
            raise ValueError(message)

    F, E = len(meta["frame_ids"]), meta["reference_edges"].shape[-1]
    for k, (dtype, _) in ALL_FRAME_KEYS.items():
        if k in meta:
            need(meta[k].shape == (F,) and meta[k].dtype == dtype, f"{k}: [{F}] {dtype} 이어야 함")
    for k, dtype in EDGE_KEYS.items():
        if k in meta:
            shape = (2, E) if k in ("reference_edges", "reference_lists") else (E,)
            need(meta[k].shape == shape and meta[k].dtype == dtype, f"{k}: {list(shape)} {dtype} 이어야 함")

    v = meta["frame_valid_mask"]
    need(not (v[1:] & ~v[:-1]).any(), "padding 은 맨 뒤에 있어야 함")
    need((meta["frame_types"][~v] == FRAME_TYPE["pad"]).all(), "padding 의 frame_types 는 -1 이어야 함")
    t, tid = meta["frame_types"][v], meta["temporal_ids"][v]
    need(((t >= 0) & (t <= 2)).all(), "frame_types 는 0, 1, 2 중 하나여야 함")
    need(((tid >= 0) & (tid <= MAX_TEMPORAL_ID)).all(), f"temporal_ids 는 0~{MAX_TEMPORAL_ID} 이어야 함")
    need((meta["frame_ids"][v].diff() > 0).all(), "frame_ids 가 증가하지 않거나 중복됨")
    need((meta["timestamps"][v].diff() > 0).all(), "timestamps 가 증가하지 않음")
    need((meta["gop_ids"][v].diff() >= 0).all(), "gop_ids 가 Display Order 와 맞지 않음")
    frame_index(meta)  # (gop_id, poc) 중복 검사

    edges = meta["reference_edges"][:, meta["reference_valid_mask"]]
    need(((edges >= 0) & (edges < F)).all(), "reference_edges 가 프레임 범위를 벗어남")
    need(v[edges].all(), "reference_edges 가 padding 을 가리킴")


def frame_index(meta):
    """(gop_id, poc) → 행 번호. POC 는 GOP 마다 0부터 다시 시작해서 혼자 쓸 수 없다."""
    v = meta["frame_valid_mask"]
    keys = list(zip(meta["gop_ids"][v].tolist(), meta["poc"][v].tolist()))
    index = {k: i for i, k in enumerate(keys)}
    if len(index) != len(keys):
        raise ValueError("같은 GOP 안에 같은 POC 가 있음")
    return index


def gop_slices(meta):
    """{gop_id: slice}. GOP 는 I-frame 부터 다음 I-frame 직전까지다."""
    ids, counts = meta["gop_ids"][meta["frame_valid_mask"]].unique_consecutive(return_counts=True)
    out, start = {}, 0
    for g, c in zip(ids.tolist(), counts.tolist()):
        out[g] = slice(start, start + c)
        start += c
    return out


def pad_metadata(meta, length):
    """프레임 수를 length 로 맞춘다. 추가한 프레임은 frame_valid_mask 가 False 다."""
    n = length - len(meta["frame_ids"])
    if n < 0:
        raise ValueError("length 가 현재 프레임 수보다 작음")
    out = dict(meta)
    for k, (_, value) in ALL_FRAME_KEYS.items():
        if k in meta:
            out[k] = torch.cat([meta[k], meta[k].new_full((n,), value)])
    return out


def check_features(meta, codec_features, codec_valid_mask=None):
    """Codec Feature [F, 8, D] 의 프레임 수와 장치가 Metadata 와 맞는지 확인한다."""
    F = len(meta["frame_ids"])
    if codec_features.ndim != 3 or codec_features.shape[1] != 8:
        raise ValueError(f"codec_features 는 [F, 8, D] 여야 함: {list(codec_features.shape)}")
    if codec_features.shape[0] != F:
        raise ValueError(f"프레임 수가 다름: Metadata {F}, Codec Feature {codec_features.shape[0]}")
    if codec_features.device != meta["frame_ids"].device:
        raise ValueError(f"장치가 다름: Metadata {meta['frame_ids'].device}, Feature {codec_features.device}")
    if codec_valid_mask is not None:
        if codec_valid_mask.shape != (F, 8) or codec_valid_mask.dtype != torch.bool:
            raise ValueError("codec_valid_mask 는 [F, 8] bool 이어야 함")
        if codec_valid_mask.device != codec_features.device:
            raise ValueError(f"장치가 다름: Feature {codec_features.device}, Mask {codec_valid_mask.device}")
        if (codec_valid_mask & ~meta["frame_valid_mask"][:, None]).any():
            raise ValueError("padding 프레임에 유효한 토큰이 있음")


def make_dummy_metadata(num_frames=65, fps=25.0, intra_period=32, gop_size=8):
    """Hierarchical B 구조의 더미. 실제 HM 은 이보다 많은 프레임을 참조할 수 있다."""
    if gop_size != 8 or intra_period % gop_size:
        raise ValueError("gop_size 는 8, intra_period 는 8의 배수여야 함")
    poc = [i % intra_period for i in range(num_frames)]
    step = [8 if p % 8 == 0 else 4 if p % 4 == 0 else 2 if p % 2 == 0 else 1 for p in poc]
    edges, lists = [], []
    for i, (p, s) in enumerate(zip(poc, step)):
        if p == 0:
            continue
        future = s < 8 and p + s < intra_period and i + s < num_frames
        edges.append((i, i - s))
        lists.append((True, not future))  # 미래가 없으면 L1 도 과거를 참조
        if future:
            edges.append((i, i + s))
            lists.append((False, True))
    meta = set_dtypes({
        "frame_ids": list(range(num_frames)),
        "poc": poc,
        "timestamps": [i / fps for i in range(num_frames)],
        "temporal_ids": [{8: 0, 4: 1, 2: 2, 1: 3}[s] for s in step],
        "frame_types": [FRAME_TYPE["I" if p == 0 else "B"] for p in poc],
        "gop_ids": [i // intra_period for i in range(num_frames)],
        "frame_valid_mask": [True] * num_frames,
        "reference_edges": torch.tensor(edges, dtype=torch.int64).reshape(-1, 2).T.contiguous(),
        "reference_valid_mask": [True] * len(edges),
        "reference_lists": torch.tensor(lists, dtype=torch.bool).reshape(-1, 2).T.contiguous(),
    })
    validate_metadata(meta)
    return meta
