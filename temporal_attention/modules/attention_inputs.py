"""Attention 입력 확인과 토큰 단위 Mask.

codec_features   [F, 8, D]  0~3 Motion, 4~7 Residual
codec_valid_mask [F, 8]     I-frame 의 Motion 토큰과 padding 은 False
"""
import torch

from modules.metadata import FRAME_TYPE, check_features

TOKENS = 8
MOTION = slice(0, 4)


def make_codec_valid_mask(meta):
    """[F, 8] bool. I-frame 에는 MV 가 없으므로 Motion 토큰 4개를 뺀다."""
    mask = meta["frame_valid_mask"][:, None].repeat(1, TOKENS)
    mask[meta["frame_types"] == FRAME_TYPE["I"], MOTION] = False
    return mask


def make_dummy_features(meta, dim=512, dtype=torch.bfloat16, seed=0):
    """[F, 8, dim] 난수. 서영의 Encoder 출력이 나오기 전까지 쓴다."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(len(meta["frame_ids"]), TOKENS, dim, generator=g)
    return x.to(device=meta["frame_ids"].device, dtype=dtype)


def check_attention_inputs(meta, codec_features, codec_valid_mask, graph, dim=512):
    """Metadata, Feature, Mask, 그래프가 같은 프레임을 가리키는 크기인지 확인한다."""
    check_features(meta, codec_features, codec_valid_mask)
    F = len(meta["frame_ids"])
    if codec_features.shape[2] != dim:
        raise ValueError(f"Feature 차원이 {dim} 이 아님: {codec_features.shape[2]}")
    if codec_valid_mask.device != codec_features.device or graph.device != codec_features.device:
        raise ValueError("Feature, Mask, 그래프의 장치가 다름")
    if codec_valid_mask[meta["frame_types"] == FRAME_TYPE["I"], MOTION].any():
        raise ValueError("I-frame 의 Motion 토큰이 유효로 표시됨")
    if graph.shape != (F, F) or graph.dtype != torch.bool:
        raise ValueError(f"그래프는 [{F}, {F}] bool 이어야 함")
    pad = ~meta["frame_valid_mask"]
    if graph[pad].any() or graph[:, pad].any():
        raise ValueError("그래프가 padding 프레임을 참조함")


def flatten_tokens(codec_features, codec_valid_mask):
    """유효한 토큰만 프레임 순서대로 모은다.

    돌려주는 값: tokens [M, D], rows [M]. rows[m] 은 m번째 토큰의 프레임 행 번호이며,
    meta["frame_ids"][rows] 로 프레임 번호, meta["timestamps"][rows] 로 시각을 얻는다.
    """
    return codec_features[codec_valid_mask], codec_valid_mask.nonzero()[:, 0]


def token_attention_mask(graph, rows):
    """[M, M] bool. True 인 곳만 볼 수 있다 (scaled_dot_product_attention 의 attn_mask 형식).

    토큰은 자기 프레임과, 자기 프레임이 참조한 프레임의 토큰을 본다.
    자기 프레임을 넣지 않으면 참조가 없는 I-frame 이 볼 대상이 없다.
    """
    allowed = graph | torch.eye(len(graph), dtype=torch.bool, device=graph.device)
    return allowed[rows][:, rows]
