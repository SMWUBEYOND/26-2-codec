"""CoPE-VideoLM Δ-Encoder 재구현 (체크리스트 4번: 단독 실행·출력 shape 확인)

근거: Sarkar et al., "CoPE-VideoLM", arXiv 2602.13191v2
  - 3.2절 Eq. (2), (4), (5), (6)
  - 부록 B "Details about Δ-Encoder"
코드 안의 [논문] 표시는 위 문서에 적힌 내용, [미기재] 표시는 논문에 없어 임시로 둔 값이다.
[미기재] 값은 모두 DeltaEncoderConfig 에서 바꿀 수 있다. 자세한 표는 DELTA_ENCODER_SPEC.md 참고.

실행:
    python cope_delta_encoder.py          # 가짜 입력으로 출력 shape·파라미터 수 출력
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class DeltaEncoderConfig:
    # ----- [논문] 부록 B / 3.2절 -----
    d: int = 1152                 # [논문] "the same feature dimension as the vision encoder (d = 1152)"
                                  #        → 우리는 Qwen3-VL-2B 쪽 차원으로 바꿔야 함 (값은 LLM 담당 확인)
    patch: int = 16               # [논문] "non-overlapping 16 × 16 blocks", H_G = H/16, W_G = W/16
    num_layers: int = 4           # [논문] "The transformer contains 4 layers"
    num_heads: int = 9            # [논문] "uses 9 attention heads"
    k_motion: int = 4             # [논문] 3.2절 "we set K_τ = K_δ = 4"
    k_residual: int = 4           # [논문] 같은 문장 → N = 8
    mv_channels: int = 2          # [논문] τ ∈ ℤ^(H×W×2). 우리 설계안(L0+L1)으로 쓸 때는 4
    res_channels: int = 3         # [논문] δ ∈ ℝ^(H×W×C), C 값은 미기재. 기본값 3은 4번 실측 재현용.
                                  # 실제 파이프라인은 1 (residual_y, 팀 결정 2026-12-16) → config_qwen3vl_2b

    # ----- [미기재] 논문에 없어 임시로 둔 값 -----
    mlp_hidden: int = 1152        # [미기재] "two-layer MLP"의 은닉 크기
    mlp_act: str = "gelu"         # [미기재] MLP 활성화 함수
    ffn_ratio: float = 4.0        # [미기재] Transformer FFN 확장 비율
    use_pos_embed: bool = False   # [미기재] 패치 위치 임베딩 여부 (논문에 언급 없음)
    resnet_grid_mode: str = "layer4_stride1"
    # [논문 내 충돌] ResNet-18의 "all convolutional layers up to the final global pooling"은
    # 출력 간격이 1/32인데, 논문은 같은 문단에서 격자가 H/16 × W/16 이라고 한다.
    #   "layer4_stride1" : 모든 conv 층을 쓰되 layer4 의 stride 를 1로 바꿔 1/16 격자를 만든다
    #   "full_stride32"  : 표준 ResNet-18 그대로 (1/32 격자). 논문의 H/16 설명과 다름
    resnet_pretrained: bool = False  # [미기재] ImageNet 사전학습 가중치 사용 여부
    minmax_scope: str = "per_frame"  # [미기재] min–max 정규화 범위 (프레임 단위 / 채널 단위 등)

    # ----- [팀 결정] 15M 맞추기 -----
    inner_dim: int = 0
    # 0 이면 Transformer 폭 = d (논문 "hidden dimension d" 그대로).
    # 0 이 아니면 MLP·Transformer 를 이 폭으로 돌리고 마지막에 Linear(inner_dim → d) 로 투영한다.
    # 근거: d = 1152 로는 1층·FFN 없이도 24.3M 라서 논문의 "< 15M" 을 만족할 수 없음 (DELTA_ENCODER_SPEC.md 5절).

    # ----- [추천안, 팀 확인 필요] 입력 정규화 (docs/SIGNAL_CHECK.md) -----
    mv_norm: str = "minmax"       # "minmax" = 논문, "fixed" = mv_scale 로 나누기 (움직임 0 이 항상 0)
    mv_scale: float = 16.0        # fixed 일 때만. 16 이면 1.0 = 패치 한 칸 이동 (224 기준 화소 MV)
    res_scale: float = 1.0        # 잔차를 나눌 값. 1 = 조정 없음(기존), 128 = 회의 후보 A

    @property
    def width(self) -> int:
        return self.inner_dim or self.d


def config_15m(mv_channels: int = 4) -> "DeltaEncoderConfig":
    """논문의 '< 15M parameters' 에 맞춘 설정 (팀 결정).

    바꾼 것은 Transformer 폭 하나뿐이다 (d → 171, 출력은 다시 d 로 투영).
    171 = 헤드 9개로 나누어떨어지는 폭 중, MV 4채널(L0+L1)에서도 전체 15M 미만이 되는 최대값
    (공식 계산: 14.69M, MV 2채널이면 14.60M). FFN 비율 4·MLP 은닉 = 폭 은 기존 임시값을 따른다.
    """
    return DeltaEncoderConfig(mv_channels=mv_channels, inner_dim=171, mlp_hidden=171)


def config_qwen3vl_2b(mv_channels: int = 4) -> "DeltaEncoderConfig":
    """Qwen3-VL-2B 연결용 (5번 조사 결과, 팀 확인 필요).

    근거: Qwen/Qwen3-VL-2B-Instruct config.json
      text_config.hidden_size = 2048, vision_config.out_hidden_size = 2048
      → 비전 토큰과 LLM 입력이 모두 2048차원이므로 Δ-토큰 출력 d = 2048.
    d=2048에서 폭 171이면 15,000,406개로 15M을 넘으므로, 15M 미만인 9의 배수 최대값 162를 쓴다
    (공식 계산: 14,657,938 = 14.66M, MV 4채널, 잔차 3채널일 때).
    잔차는 Y 1채널 (팀 결정 2026-12-16):
      - cv_reader 의 RGB residual 은 sws_scale(YUV420P→RGB24) 변환값이라 "값 − 128 = 잔차"가 성립하지 않음
      - 정확한 잔차는 read_video_cb 의 residual_y (H, W) 뿐 (h264_api.cpp 183~192줄)
      - OneVision-Encoder 자체 전처리도 residual_y 만 사용 (tool/offline_precompute_llava_codec_assets.py 331~335줄)
    ResNet 첫 conv 가 3→1채널이 되어 파라미터 6,272개 감소 (공식 계산: 14,651,666).
    """
    return DeltaEncoderConfig(d=2048, mv_channels=mv_channels, res_channels=1, inner_dim=162, mlp_hidden=162)


def config_codec(d: int = 512, mv_norm: str = "fixed") -> "DeltaEncoderConfig":
    """실제 신호 연결용: MV 4채널 + Residual Y, 고정 정규화(MV ÷16, Residual ÷128).

    d=2048 : config_qwen3vl_2b 와 같은 구조(폭 162). 연결을 먼저 확인하는 용도.
    d=512  : 팀 후보 D_enc. 15M 미만인 9의 배수 최대 폭 180 (공식 계산은 DELTA_ENCODER_SPEC.md).
    """
    width = {2048: 162, 512: 180}[d]
    return DeltaEncoderConfig(d=d, mv_channels=4, res_channels=1, inner_dim=width, mlp_hidden=width,
                              mv_norm=mv_norm, res_scale=128.0)


# ---------------------------------------------------------------------------
# 입력 준비: cv_reader 출력 → 논문 입력 형식
# ---------------------------------------------------------------------------
def cvreader_mv_to_dense(mv: np.ndarray, block: int = 4, channels=(0, 1)) -> np.ndarray:
    """cv_reader 의 motion_vector (H/4, W/4, 4) int32 를 논문 형식 τ ∈ ℤ^(H×W×C) 로 바꾼다.

    - cv_reader: 4×4 블록마다 [L0_x, L0_y, L1_x, L1_y] (h264_api.cpp 주석 기준)
    - 논문: "τ(t) ∈ ℤ^(H×W×2) is the sparse tensor constructed from the block-wise motion vectors"
    블록 값을 4×4 화소에 그대로 복사(nearest)해 화소 격자로 펼친다.
    channels=(0, 1) 이면 L0 만 (논문과 동일한 2채널), (0, 1, 2, 3) 이면 L0+L1 (우리 설계안).
    """
    mv = mv[..., list(channels)]
    return np.repeat(np.repeat(mv, block, axis=0), block, axis=1)


def cvreader_residual_to_float(res: np.ndarray) -> np.ndarray:
    """cv_reader 의 residual_y (H, W) uint8 = '128 + 잔차' 에서 128을 빼 (H, W, 1) float 로 만든다.

    입력은 cv_reader.api.read_video_cb 의 "residual_y" 를 쓴다 (cv_reader_fix.py 적용 후:
    잔차 없는 블록 = 128, 루프 필터 없음 — README.md 6절 Kaggle 확인).
    근거: ffmpeg_patch/hevcdsp_template.cpp `dst[x] = av_clip_pixel(128 + *res);`
    주의: (H, W, 3) RGB "residual" 은 YUV→RGB 변환값이라 128을 빼도 잔차가 아니다. 4번 재현용으로만 받는다.
    [미기재] 그 이후의 스케일 정규화는 논문에 없어 하지 않는다.
    """
    if res.ndim == 2:
        res = res[..., None]
    return res.astype(np.float32) - 128.0


def minmax_to_unit(x: torch.Tensor, scope: str = "per_frame", eps: float = 1e-6) -> torch.Tensor:
    """[논문] "min–max normalization to map all values to [−1, 1]".
    [미기재] 정규화 범위. 값이 모두 같으면(예: 움직임 없는 프레임) 0으로 둔다.
    x: (B, C, H, W)
    """
    if scope == "per_frame":
        dims = (1, 2, 3)
    elif scope == "per_channel":
        dims = (2, 3)
    else:
        raise ValueError(f"unknown minmax_scope: {scope}")
    lo = x.amin(dim=dims, keepdim=True)
    hi = x.amax(dim=dims, keepdim=True)
    span = hi - lo
    out = 2.0 * (x - lo) / span.clamp_min(eps) - 1.0
    return torch.where(span > eps, out, torch.zeros_like(out))


# ---------------------------------------------------------------------------
# 공통: 쿼리 토큰이 있는 PreNorm Transformer
# ---------------------------------------------------------------------------
class PreNormBlock(nn.Module):
    """[논문] "regular multi-headed attention layers", "PreNorm residual blocks"."""

    def __init__(self, d: int, heads: int, ffn_ratio: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        hidden = int(d * ffn_ratio)  # [미기재]
        self.ffn = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.ffn(self.norm2(x))
        return x


class QueryTransformer(nn.Module):
    """[논문] K개의 학습 쿼리 토큰을 특징과 시퀀스 방향으로 이어 붙여 함께 처리하고,
    출력에서는 쿼리 토큰만 쓴다 ("Only these K_τ compressed motion tokens ... are used").
    """

    def __init__(self, d: int, k: int, layers: int, heads: int, ffn_ratio: float):
        super().__init__()
        self.k = k
        self.queries = nn.Parameter(torch.zeros(1, k, d))
        nn.init.trunc_normal_(self.queries, std=0.02)  # [미기재] 초기화 방법
        self.blocks = nn.ModuleList([PreNormBlock(d, heads, ffn_ratio) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)  # [미기재] 마지막 정규화 여부

    def forward(self, feats):  # feats: (B, L, d)
        q = self.queries.expand(feats.shape[0], -1, -1)
        x = torch.cat([q, feats], dim=1)  # [논문] "concatenated ... along the sequence length dimension"
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x[:, : self.k])  # (B, K, d)


# ---------------------------------------------------------------------------
# 움직임 분기
# ---------------------------------------------------------------------------
class MotionBranch(nn.Module):
    def __init__(self, cfg: DeltaEncoderConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.mv_norm not in ("minmax", "fixed"):
            raise ValueError(f"unknown mv_norm: {cfg.mv_norm}")
        in_dim = cfg.patch * cfg.patch * cfg.mv_channels  # [논문] 16² × 2 (우리 설계안이면 16² × 4)
        act = {"gelu": nn.GELU(), "relu": nn.ReLU()}[cfg.mlp_act]
        # [논문] "a lightweight two-layer MLP with shared weights is applied independently to each patch"
        w = cfg.width
        self.mlp = nn.Sequential(nn.Linear(in_dim, cfg.mlp_hidden), act, nn.Linear(cfg.mlp_hidden, w))
        if cfg.use_pos_embed:
            # 논문에 위치 임베딩 언급이 없어 형태(학습형/사인형, 격자 크기)를 정할 근거가 없다.
            raise NotImplementedError("위치 임베딩은 논문 미기재 — 팀에서 방식을 정한 뒤 구현")
        self.xformer = QueryTransformer(w, cfg.k_motion, cfg.num_layers, cfg.num_heads, cfg.ffn_ratio)
        self.out = nn.Linear(w, cfg.d) if w != cfg.d else nn.Identity()  # [팀 결정] 폭 축소 시에만

    def forward(self, mv):  # mv: (B, C, H, W), H·W 는 16의 배수
        p = self.cfg.patch
        B, C, H, W = mv.shape
        # 정규화는 float32 로 계산하고, 그 뒤 가중치 dtype(예: bfloat16)에 맞춘다
        x = mv.float() / self.cfg.mv_scale if self.cfg.mv_norm == "fixed" else \
            minmax_to_unit(mv.float(), self.cfg.minmax_scope)
        x = x.to(self.mlp[0].weight.dtype)
        # [논문] "patchify ... into non-overlapping 16 × 16 blocks", 각 패치를 벡터로 펼침
        x = x.unfold(2, p, p).unfold(3, p, p)                      # (B, C, H/16, W/16, 16, 16)
        x = x.permute(0, 2, 3, 4, 5, 1).reshape(B, (H // p) * (W // p), p * p * C)
        feats = self.mlp(x)                                        # (B, H_G·W_G, width)
        return self.out(self.xformer(feats))                       # (B, K_τ, d)


# ---------------------------------------------------------------------------
# 잔차 분기
# ---------------------------------------------------------------------------
def build_truncated_resnet18(in_ch: int, grid_mode: str, pretrained: bool) -> nn.Module:
    """[논문] "a truncated ResNet-18 backbone (all convolutional layers up to the final global pooling)"."""
    import torchvision

    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = torchvision.models.resnet18(weights=weights)
    if in_ch != 3:  # [미기재] 입력 채널이 3이 아닐 때 첫 conv 처리
        old = net.conv1
        net.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained and in_ch == 1:
            # [팀 결정] 사전학습을 쓸 때 1채널(Y)이면 RGB 가중치를 채널 방향으로 더해 초기화
            with torch.no_grad():
                net.conv1.weight.copy_(old.weight.sum(dim=1, keepdim=True))
    if grid_mode == "layer4_stride1":
        # layer4 첫 블록의 stride 2를 1로 → 출력 격자 1/16 (논문의 H_G = H/16 과 맞춤)
        net.layer4[0].conv1.stride = (1, 1)
        net.layer4[0].downsample[0].stride = (1, 1)
    elif grid_mode != "full_stride32":
        raise ValueError(f"unknown resnet_grid_mode: {grid_mode}")
    # 전역 풀링(avgpool)과 fc 앞까지만 사용
    return nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                         net.layer1, net.layer2, net.layer3, net.layer4)


class ResidualBranch(nn.Module):
    def __init__(self, cfg: DeltaEncoderConfig):
        super().__init__()
        self.scale = cfg.res_scale
        self.backbone = build_truncated_resnet18(cfg.res_channels, cfg.resnet_grid_mode, cfg.resnet_pretrained)
        w = cfg.width
        # [미기재] ResNet-18 출력 512채널 → Transformer 폭으로 바꾸는 층. 논문은 차원 변환 방법을 적지 않았다.
        self.proj = nn.Linear(512, w)
        # [논문] "A second transformer, architecturally identical to the motion branch
        #         but with its own learned K_δ queries"
        self.xformer = QueryTransformer(w, cfg.k_residual, cfg.num_layers, cfg.num_heads, cfg.ffn_ratio)
        self.out = nn.Linear(w, cfg.d) if w != cfg.d else nn.Identity()  # [팀 결정] 폭 축소 시에만

    def forward(self, res):  # res: (B, C, H, W)
        f = self.backbone((res.float() / self.scale).to(self.proj.weight.dtype))  # (B, 512, H/16, W/16) 또는 /32
        f = f.flatten(2).transpose(1, 2)               # (B, H_G·W_G, 512)
        return self.out(self.xformer(self.proj(f)))    # (B, K_δ, d)


# ---------------------------------------------------------------------------
# Δ-Encoder 전체
# ---------------------------------------------------------------------------
class DeltaEncoder(nn.Module):
    """[논문] Eq. (4)  X_P = φ_Δ(τ, δ) ∈ ℝ^(N×d),  N = K_τ + K_δ.
    Fig. 3 캡션: "The resulting motion and residual tokens are concatenated to form the Δ-tokens"."""

    def __init__(self, cfg: DeltaEncoderConfig = DeltaEncoderConfig()):
        super().__init__()
        assert cfg.width % cfg.num_heads == 0, "Transformer 폭은 num_heads 로 나누어떨어져야 한다"
        self.cfg = cfg
        self.motion = MotionBranch(cfg)
        self.residual = ResidualBranch(cfg)

    def forward(self, mv, res):
        return torch.cat([self.motion(mv), self.residual(res)], dim=1)  # (B, N, d)


# ---------------------------------------------------------------------------
# 단독 실행: 가짜 입력으로 shape 와 파라미터 수 확인
# ---------------------------------------------------------------------------
def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def demo(cfg: DeltaEncoderConfig, H: int = 224, W: int = 224, B: int = 2):
    enc = DeltaEncoder(cfg).eval()
    # cv_reader 출력과 같은 모양의 가짜 데이터
    fake_mv = np.random.randint(-16, 17, size=(H // 4, W // 4, 4), dtype=np.int32)
    res_shape = (H, W) if cfg.res_channels == 1 else (H, W, cfg.res_channels)  # residual_y 는 (H, W)
    fake_res = np.random.randint(0, 256, size=res_shape, dtype=np.uint8)
    ch = (0, 1) if cfg.mv_channels == 2 else (0, 1, 2, 3)
    mv = torch.from_numpy(cvreader_mv_to_dense(fake_mv, channels=ch)).permute(2, 0, 1)[None].repeat(B, 1, 1, 1)
    res = torch.from_numpy(cvreader_residual_to_float(fake_res)).permute(2, 0, 1)[None].repeat(B, 1, 1, 1)

    with torch.no_grad():
        motion_tok = enc.motion(mv)
        res_feat = enc.residual.backbone(res)
        out = enc(mv, res)

    print(f"[설정] d={cfg.d}, Transformer 폭={cfg.width}, mv_channels={cfg.mv_channels}, res_channels={cfg.res_channels},"
          f" grid_mode={cfg.resnet_grid_mode}, ffn_ratio={cfg.ffn_ratio}")
    print(f"  입력 MV        : {tuple(mv.shape)}  (B, C, H, W)")
    print(f"  입력 잔차      : {tuple(res.shape)}")
    print(f"  움직임 격자    : {(H // cfg.patch, W // cfg.patch)} → 토큰 {tuple(motion_tok.shape)}")
    print(f"  ResNet 출력    : {tuple(res_feat.shape)}  (논문 격자 H/16={H // 16})")
    print(f"  Δ-토큰 출력    : {tuple(out.shape)}  (기대: (B, 8, d))")
    total = count_params(enc)
    print(f"  파라미터       : 전체 {total / 1e6:.2f}M  "
          f"(움직임 {count_params(enc.motion) / 1e6:.2f}M, 잔차 {count_params(enc.residual) / 1e6:.2f}M,"
          f" ResNet {count_params(enc.residual.backbone) / 1e6:.2f}M)")
    print(f"  논문의 '< 15M parameters' 와 비교: {'만족' if total < 15e6 else '초과'}")
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)
    print("=== 1) 논문 값 그대로 (MV 2채널) ===")
    demo(DeltaEncoderConfig())
    print("\n=== 2) 15M 맞춤 (팀 결정): MV 4채널 (L0 + L1), Transformer 폭 171 ===")
    demo(config_15m(mv_channels=4))
    print("\n=== 3) Qwen3-VL-2B 연결용: d=2048, Transformer 폭 162, 잔차 Y 1채널 ===")
    demo(config_qwen3vl_2b(mv_channels=4))
