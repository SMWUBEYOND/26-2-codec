# CoPE Δ-Encoder 재구현 사양표

> 원본 CoPE의 공식 구현이 아니라 논문을 보고 만든 CoPE 방식 인코더다. 512차원 출력(팀 후보)은 아직 추가하지 않았다.

근거 문서: Sarkar et al., "CoPE-VideoLM", arXiv 2602.13191v2 — 3.2절(Eq. 2, 4, 5, 6), 부록 B, Fig. 3 캡션
코드: `cope_delta_encoder.py`

## 1. 논문에 적힌 값 (그대로 구현)

| 항목 | 값 | 논문 위치 |
|---|---|---|
| 출력 | X_P ∈ ℝ^(N×d), N = K_τ + K_δ | Eq. (4), 부록 B |
| 쿼리 수 | K_τ = K_δ = 4 → N = 8 | 3.2절 "Interleaved token stream" |
| 출력 차원 d | 1152 ("the same feature dimension as the vision encoder") | 부록 B |
| MV 입력 | τ ∈ ℤ^(H×W×2), 블록 MV로 만든 희소 텐서 | 3.2절, 부록 B |
| MV 정규화 | min–max로 [−1, 1] | 부록 B |
| MV 패치 | 겹치지 않는 16×16, H_G = H/16, W_G = W/16, 패치 벡터 16²×2 | 부록 B |
| MV 임베딩 | 패치마다 같은 가중치의 2층 MLP → d | 부록 B |
| Transformer | 쿼리를 특징과 시퀀스 방향으로 이어 붙임, 일반 multi-head attention, 4층, hidden d, 9헤드, PreNorm 잔차 블록 | 부록 B |
| 쓰는 출력 | 쿼리 토큰만 ("Only these K_τ compressed motion tokens") | 3.2절 Eq. (5) 아래 |
| 잔차 입력 | δ ∈ ℝ^(H×W×C) | 3.2절 |
| 잔차 백본 | ResNet-18, 전역 풀링 전까지의 모든 conv 층 | 부록 B |
| 잔차 Transformer | 움직임 분기와 같은 구조, 별도 쿼리 K_δ | 부록 B |
| 합치기 | 움직임 토큰과 잔차 토큰을 이어 붙임 | Fig. 3 캡션 |

## 2. 논문에 없어 임시로 둔 값 (설정에서 변경 가능)

| 항목 | 임시값 | 비고 |
|---|---|---|
| MLP 은닉 크기·활성화 | d, GELU | "two-layer MLP"만 적힘 |
| Transformer FFN 비율 | 4 | 파라미터 수에 가장 큰 영향 |
| 위치 임베딩 | 없음 (켜면 NotImplementedError) | 논문에 언급 없음 |
| 쿼리 초기화, 마지막 LayerNorm | truncated normal(0.02), 있음 | |
| min–max 범위 | 프레임 단위 | 범위 미기재. 값이 모두 같으면 0 |
| 잔차 채널 C | **1 (Y, `residual_y`)** — 팀 결정 2026-12-16. 기본값 3은 4번 실측 재현용 | RGB `residual`은 YUV→RGB 변환값이라 잔차가 아님. OneVision-Encoder 전처리도 `residual_y`만 씀 (`offline_precompute_llava_codec_assets.py` 331~335줄). `config_qwen3vl_2b()`에 반영 (14,651,666개) |
| 잔차 전처리 | 128을 뺌, 스케일 조정 없음 | 128은 패치 코드 `av_clip_pixel(128 + *res)` 근거 |
| ResNet 출력 512 → d | Linear 1개 | 변환 방법 미기재 |
| ResNet 사전학습 가중치 | 사용 안 함 | 미기재 |
| MV 2채널 vs 4채널 | 기본 2 (논문), 4는 우리 설계안 (L0+L1) | cv_reader는 [L0_x, L0_y, L1_x, L1_y] |

## 3. 논문 안에서 서로 맞지 않는 부분

1. **잔차 격자 크기**: "전역 풀링 전까지의 모든 conv 층"을 쓴 표준 ResNet-18은 출력 간격이 1/32인데, 같은 문단에서 격자가 H/16 × W/16이라고 한다. 코드 기본값은 모든 conv 층을 쓰되 layer4의 stride를 1로 바꿔 1/16 격자를 만든다(`layer4_stride1`). 표준 그대로(`full_stride32`)도 선택할 수 있다.
2. **파라미터 수**: 논문은 전체가 15M 미만이라고 하지만, d = 1152 · 4층 · 일반 multi-head attention이면 attention 가중치만 분기당 약 21.3M이다(공식 계산). FFN 비율 4를 넣으면 전체 약 141M, FFN을 빼도 약 56M이다. → 팀 결정으로 15M에 맞춘 설정을 따로 두었다(4절).
3. **MV 블록 크기**: 논문은 MV가 "usually one per up to 16 × 16 macroblock"이라고 하지만, cv_reader는 4×4 블록 단위로 준다. 코드는 4×4 블록 값을 화소 격자로 펼친 뒤 논문대로 16×16 패치로 자른다.

## 4. 15M 맞추기 (팀 결정, `config_15m()`)

**왜 Transformer 폭을 바꿨나**: 다른 값만 줄여서는 15M 아래로 갈 수 없다(공식 계산, Transformer 폭 1152 유지).

| 층 수 | FFN 비율 | 전체 |
|---|---|---|
| 4 | 4 | 141.22M |
| 4 | 0 | 56.25M |
| 1 | 4 | 45.58M |
| 1 | 0 | 24.34M |

ResNet-18의 conv 부분만 11.18M이라, 나머지 전부에 남는 예산은 약 3.82M이다.

**바꾼 것은 하나**: MLP와 Transformer를 내부 폭 w로 돌리고, 마지막에 Linear(w → 1152)로 투영한다. 논문의 "hidden dimension d"만 달라지고, 출력 차원 1152, 4층, 9헤드, 쿼리 4개, ResNet-18 전체는 그대로다.

**w = 171로 정한 이유**: 헤드 9개로 나누어떨어지는 폭 중, 우리 설계안(MV 4채널)에서도 15M 미만인 최대값이다.

| w | MV 2채널 | MV 4채널 |
|---|---|---|
| 162 | 14.28M | 14.37M |
| **171** | **14.60M** | **14.69M** |
| 180 | 14.94M | 15.03M (초과) |

- w = 171일 때 분기별 크기 (Kaggle 실측, MV 4채널, 2026-12-16): 전체 14.69M = 잔차 분기 12.88M (그중 ResNet 11.18M) + 움직임 분기 1.82M. (이전에 적었던 추정치 "약 13.0M / 약 1.9M"은 반올림이 부정확했음)
- 이 계산은 FFN 비율 4, MLP 은닉 = w라는 기존 임시값을 전제로 한다. 임시값이 바뀌면 w도 다시 계산해야 한다.
- 실제 수치는 `python cope_delta_encoder.py`의 출력으로 확인한다.

## 5. 구현하지 않은 것

- 사전학습용 Reference·Warped Transformer와 패치별 MSE 손실 (3.3절, 부록 B). 인코더 단독 실행 확인 범위 밖이다.

## Qwen3-VL-2B 연결용 설정 실측 (Kaggle, 2026-12-16)

`config_qwen3vl_2b()` = d 2048, Transformer 폭 162, MV 4채널, 잔차 Y 1채널 (`residual_y`)

| 항목 | 값 |
|---|---|
| 입력 MV / 잔차 | (2, 4, 224, 224) / (2, 1, 224, 224) |
| ResNet 출력 | (2, 512, 14, 14) |
| Δ-토큰 | (2, 8, 2048) |
| 파라미터 | 전체 14.65M = 움직임 1.80M + 잔차 12.86M (그중 ResNet 11.17M), 15M 미만 |

공식 계산(14,651,666 = 움직임 1,795,388 + 잔차 12,856,278)과 일치. 논문 설정·15M 설정 결과는 4번 실측과 동일하게 재현됨.
