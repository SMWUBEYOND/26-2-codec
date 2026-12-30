# Codec Encoder

HEVC 영상에서 Motion Vector(MV), Residual, Metadata를 뽑아 프레임당 8개의 Codec Token을 만드는 모듈이다.

> **상태 (2026-12-31):** 기존 x265 환경에서 추출과 가짜 입력 Forward까지 확인했다. HM 인코딩, 실제 신호 연결, 512차원 설정, 학습은 아직 하지 않았다.

## 파일

| 파일 | 하는 일 | 확인된 범위 |
|---|---|---|
| `cope_delta_encoder.py` | CoPE-VideoLM 방식 인코더 | 가짜 입력으로 출력 `(2, 8, 2048)` |
| `cv_reader_fix.py` | OneVision-Encoder cv_reader의 HEVC 패치 수정 | x265 영상 2개 |
| `check_hevc_inputs.py` | MV·Residual shape와 NAL TemporalId 확인 | x265 영상 |
| `check_qwen3vl.py` | Qwen3-VL-2B 구조와 토큰 연결 확인 | transformers 5.20.2. 팀 버전 4.57.6에서는 미실행 |
| `docs/DELTA_ENCODER_SPEC.md` | 인코더 사양과 논문 근거 | |
| `docs/QWEN3VL_SPEC.md` | Qwen3-VL-2B 구조 확인 결과 | |
| `docs/X265_CVREADER_LOG.md` | cv_reader 설치, 문제 원인, 수정 결과 | |

태그 `x265-baseline-2026-12-16`이 HM으로 바꾸기 전 상태다.

## 실행

```bash
# 인코더 shape와 파라미터 수 (CPU 가능, torch·torchvision·numpy 필요)
python cope_delta_encoder.py

# cv_reader 수정 (cv_reader의 install.sh 실행 뒤 적용하고 다시 빌드)
python cv_reader_fix.py <OneVision-Encoder/llava_next/Compressed_Video_Reader>

# HEVC 신호 확인 (cv_reader 설치 필요)
python check_hevc_inputs.py test.mp4 test.hevc

# Qwen3-VL-2B 확인 (CUDA GPU, 모델 다운로드 약 4.3GB)
python check_qwen3vl.py
```

빌드 명령과 시험 영상 만드는 법은 `docs/X265_CVREADER_LOG.md`에 있다.

## Input / Output

### 추출 신호 (`cv_reader.api.read_video_cb`)

| 키 | Shape / dtype | 뜻 |
|---|---|---|
| `motion_vector` | `(H/4, W/4, 4)` int32 | `[L0_x, L0_y, L1_x, L1_y]`. 현재 정수 화소 단위 |
| `residual_y` | `(H, W)` uint8 | 128 + Residual. 128이 0 |
| `ref_idx` | `(H/4, W/4, 2)` int32 | L0/L1 참조 번호. 없으면 -1 |
| `ref_poc` | `(H/4, W/4, 2)` int32 | 참조 프레임 POC. `ref_idx == -1`이면 의미 없음 |
| `poc`, `pict_type`, `frame_idx` | | 프레임 정보 |

RGB `residual`은 색 변환을 거친 값이라 쓰지 않는다.

### 인코더

| | 현재 | 목표 (공통 Interface v1.0) |
|---|---|---|
| MV 입력 | `[B, 4, 224, 224]` | 같음 |
| Residual 입력 | `[B, 1, 224, 224]` | 같음 |
| 출력 | `[B, 8, 2048]` float32 | `codec_features [F, 8, 512]` bfloat16 |
| Mask | 없음 | `codec_valid_mask [F, 8]` bool |

토큰 순서는 0~3 Motion, 4~7 Residual이다. 파라미터는 2048차원 설정에서 14.65M이다.

## cv_reader 수정 내역

| 문제 | 수정 |
|---|---|
| B-frame이 있으면 MV가 다른 프레임에 붙음 | 출력되는 프레임 자신의 MV를 붙임 |
| Residual에 예측값과 루프 필터 결과가 섞임 | 예측 영역을 128로 채우고 루프 필터를 끔 |
| 참조 정보가 출력되지 않음 | `ref_idx`, `ref_poc`, `poc` 추가 |

## 알려진 한계

- MV의 1/4 화소 정보가 버려진다 (cv_reader 패치의 `motion_x >> 2`).
- Residual이 uint8이라 ±128 근처를 넘는 값은 잘린다.
- 인코더가 입력을 float32로 고정해, 가중치를 bfloat16으로 바꾸면 dtype이 맞지 않는다.
- 224×224 변환, MV 크기 보정, Validity Mask가 아직 없다.
- min-max 정규화는 움직임 0을 0이 아닌 값으로 바꿀 수 있다. 최종 방식은 보류다.
- TemporalId와 QP는 cv_reader에서 나오지 않는다.

## 인코딩 설정 (팀 결정, HM에서 확인 예정)

HM / 원본 FPS / GOP 8 Hierarchical B / Intra Period 32 / Closed GOP / Base QP 27(후보) / Rate Control 끔 / 해상도 보류

시간 계층은 **bitstream의 실제 NAL TemporalId(0~3 목표)** 를 쓴다. 참조 구조는 별도 정보로 다룬다. 2026-12-16 문서에 있던 "참조 구조로 계층 계산" 제안은 쓰지 않는다.

## 공통 Pilot 영상

| 항목 | 값 |
|---|---|
| Dataset | MotionBench Pilot DEV (평가 전용, 학습에 쓰지 않음) |
| Video ID / QA UID | `xd9PcJ52osNgWGHa` / `xd9PcJ52osNgWGHa_3` |
| Category / 영상 구분 | Action Order / Self-collected |
| Ground Truth / Baseline Prediction | B / B |
| Baseline Sampling FPS | 2 (Codec Encoder는 원본 FPS의 모든 프레임을 처리) |
| Baseline Visual Tokens / Total Input Tokens | 12,384 / 12,576 |
| Baseline Tensor Shape / Visual Feature Reinjection | PASS / PASS |
| 원본 영상 | H.264, 1920×1080, 25 FPS, 11.96초, 299프레임 (팀 공유 ffprobe 결과, 파일 확보 후 재확인) |

Baseline 항목은 팀에서 공유한 결과이며 이 모듈에서 다시 실행한 값이 아니다.
공식 배포처: Hugging Face `zai-org/MotionBench`의 `MotionBench/self-collected/xd9PcJ52osNgWGHa.mp4` (라이선스 표기 CC BY-NC-SA 4.0). 영상은 저장소에 올리지 않는다.

## 환경

| 항목 | 팀 공통 (목표) | 지금까지 확인에 쓴 환경 (Kaggle) |
|---|---|---|
| OS | WSL Ubuntu 24.04 | Kaggle Linux |
| Python | 3.12 | 3.13 |
| transformers | 4.57.6 | 5.20.2 (구조 확인 시) |
| 정밀도 | bfloat16 / SDPA | fp16 (T4는 bf16 하드웨어 미지원) |
| GPU | RTX 3060 12GB | Tesla T4 |
| 코덱 | HM (버전 미정) | x265 3.5, FFmpeg 5.1 기반 cv_reader |

HM과 cv_reader는 팀 공통 `beyond` 환경과 분리한다.
