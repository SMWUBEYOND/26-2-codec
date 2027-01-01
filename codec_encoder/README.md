# Codec Encoder

HEVC 영상에서 Motion Vector(MV), Residual, Metadata를 뽑아 프레임당 8개의 Codec Token을 만드는 모듈이다.

> **상태 (2027-01-01):** HM 18.0 인코딩과 cv_reader 추출을 합성 영상과 Pilot 영상 전체(299프레임)로 확인했고, 공통 Metadata, 해상도 비교, MV·Residual 값 검증, 실제 신호의 인코더 연결(CPU, 512·2048차원)까지 마쳤다. RTX 3060 측정과 학습은 아직 하지 않았다.

## 파일

| 파일 | 하는 일 | 확인된 범위 |
|---|---|---|
| `cope_delta_encoder.py` | CoPE-VideoLM 방식 인코더 | 가짜 입력으로 출력 `(2, 8, 2048)` |
| `cv_reader_fix.py` | OneVision-Encoder cv_reader의 HEVC 패치 수정 | x265 영상, HM 합성 영상 |
| `check_hevc_inputs.py` | MV·Residual shape와 NAL TemporalId 확인 | x265 영상 |
| `docker/Dockerfile` | HM + cv_reader + CPU PyTorch 환경 | 빌드 성공 |
| `check_codec_env.py` | 위 환경 전체 확인 | 24/24 PASS |
| `hm_config.cfg` | 공통 HM 설정 (공식 GOP 8 설정 위에 덮어씀) | Pilot 96프레임 |
| `hm_encode.py` | 영상 → HM bitstream, 시간·크기·PSNR 기록 | Pilot 299프레임 |
| `extract_metadata.py` | bitstream → 공통 Metadata (`docs/METADATA_FORMAT.md`) | Pilot 299프레임 |
| `check_metadata.py` | Metadata 검사 | 20/20 PASS |
| `compare_resolutions.py` | 해상도별 시간·크기·신호 비교 | Pilot 224 / 448 / 원본 |
| `compare_motion_flow.py` | 해상도별 MV를 광류와 비교 | Pilot 224 / 448 / 원본 |
| `codec_signals.py` | 신호를 224×224로 변환, MV 보정, Mask, 정규화 후보 | `check_signals.py`로 확인 |
| `check_signals.py` | MV·Residual을 정답과 비교 | 7개 항목 통과 |
| `analyze_signals.py` | 분포와 정규화 비교, 그림 | Pilot 448 |
| `docs/SIGNAL_CHECK.md` | 신호 검증 결과와 정규화 추천 | |
| `run_encoder.py` | 전체 프레임 → `codec_features.pt`, `codec_valid_mask.pt` | Pilot 448, 2048·512차원 |
| `check_encoder.py` | 출력이 명세서와 맞는지 검사 | 두 설정 모두 9개 항목 통과 |
| `docs/GPU_MEASURE.md` | RTX 3060 측정 방법, Kaggle T4 참고 결과 | 3060 측정 전 |
| `compare_gop_modes.py` | Closed GOP 방식 비교 | Pilot 96프레임 |
| `check_qwen3vl.py` | Qwen3-VL-2B 구조와 토큰 연결 확인 | transformers 5.20.2. 팀 버전 4.57.6에서는 미실행 |
| `docs/DELTA_ENCODER_SPEC.md` | 인코더 사양과 논문 근거 | |
| `docs/QWEN3VL_SPEC.md` | Qwen3-VL-2B 구조 확인 결과 | |
| `docs/SURVEY.md` | 학습 방식 논문 3편, 학습 데이터 후보, 저장 공간, 융합·경량 구조·계층 모델링 조사와 추천 | |
| `docs/X265_CVREADER_LOG.md` | cv_reader 설치, 문제 원인, 수정 결과 | |

이 브랜치의 첫 커밋이 HM으로 바꾸기 전(x265) 상태다.

## 실행

Docker로 HM과 cv_reader 환경을 만들고 확인한다. 저장소 최상위 폴더에서 실행한다.

```bash
docker build -f codec_encoder/docker/Dockerfile -t beyond-codec codec_encoder
docker run --rm -v "${PWD}:/work" -w /work/codec_encoder beyond-codec python check_codec_env.py /work/outputs/env_check
```

HM 인코딩 (`data/`와 `outputs/`는 Git에서 제외):

```bash
docker run --rm -v "${PWD}:/work" -w /work/codec_encoder beyond-codec python hm_encode.py /work/data/pilot/xd9PcJ52osNgWGHa.mp4 /work/outputs/pilot_224 --size 224x224
```

Metadata 추출과 검사:

```bash
docker run --rm -v "${PWD}:/work" -w /work/codec_encoder beyond-codec python extract_metadata.py /work/outputs/pilot_224 /work/data/pilot/xd9PcJ52osNgWGHa.mp4 /work/outputs/share_metadata_224 --video-id xd9PcJ52osNgWGHa
docker run --rm -v "${PWD}:/work" -w /work/codec_encoder beyond-codec python check_metadata.py /work/outputs/share_metadata_224 --encoded /work/outputs/pilot_224 --video /work/data/pilot/xd9PcJ52osNgWGHa.mp4
```

Codec Encoder 실행과 검사 (`--dim 2048`도 가능):

```bash
docker run --rm -v "${PWD}:/work" -w /work/codec_encoder beyond-codec python run_encoder.py /work/outputs/pilot_448 /work/outputs/meta_448 /work/outputs/encoder_512 --dim 512
docker run --rm -v "${PWD}:/work" -w /work/codec_encoder beyond-codec python check_encoder.py /work/outputs/encoder_512 /work/outputs/encoder_512/signals.npz /work/outputs/meta_448
```

Docker 없이 개별로 실행할 때:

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
| `motion_vector` | `(H/4, W/4, 4)` int32 | `[L0_x, L0_y, L1_x, L1_y]`. 정수 화소 (내림). 비교용 |
| `motion_vector_qpel` | `(H/4, W/4, 4)` int32 | 같은 순서, 1/4 화소 단위. **이 값을 쓴다** (화소 = 값 / 4) |
| `residual_y` | `(H, W)` uint8 | 128 + Residual. 128이 0 |
| `ref_idx` | `(H/4, W/4, 2)` int32 | L0/L1 참조 번호. 없으면 -1 |
| `ref_poc` | `(H/4, W/4, 2)` int32 | 참조 프레임 POC. `ref_idx == -1`이면 의미 없음 |
| `poc`, `pict_type`, `frame_idx` | | 프레임 정보 |

RGB `residual`은 색 변환을 거친 값이라 쓰지 않는다.

### 인코더

| | 형식 (공통 Interface v1.0) |
|---|---|
| MV 입력 | `[B, 4, 224, 224]`, 224 기준 화소 단위 |
| Residual 입력 | `[B, 1, 224, 224]`, 128을 뺀 값 |
| 출력 | `codec_features [F, 8, D]` bfloat16, D = 512(팀 후보) 또는 2048 |
| Mask | `codec_valid_mask [F, 8]` bool |

토큰 순서는 0~3 Motion, 4~7 Residual이다. 행 번호는 `frame_id`다. I-frame의 Motion 자리는 Mask가 False이고 값은 0이다.
Pilot에서는 299×8 = 2,392개 중 2,352개가 유효하다. 파라미터는 512차원 14.80M(폭 180), 2048차원 14.65M(폭 162)이다.

## cv_reader 수정 내역

| 문제 | 수정 |
|---|---|
| B-frame이 있으면 MV가 다른 프레임에 붙음 | 출력되는 프레임 자신의 MV를 붙임 |
| Residual에 예측값과 루프 필터 결과가 섞임 | 예측 영역을 128로 채우고 루프 필터를 끔 |
| 참조 정보가 출력되지 않음 | `ref_idx`, `ref_poc`, `poc` 추가 |
| MV의 1/4 화소 정보가 버려짐 | `motion_vector_qpel` 추가 |

## 알려진 한계

- Residual이 uint8이라 ±128 근처를 넘는 값은 잘린다. Pilot 448에서 B 100만 화소 중 4개, I 76개라 그대로 쓴다.
- 인코더 가중치는 학습 전 임의 초기값이다. 지금의 `codec_features.pt`는 연결 확인용이다.
- **Motion 분기는 움직임이 화면의 어디에서 일어났는지 구별하지 못한다.** 논문에 위치 임베딩 설명이 없어 넣지 않았기 때문이다. 패치 줄을 뒤집어도 Motion 토큰이 같다(차이 6e-07). 위치 임베딩 추가를 추천하며 팀 결정이 필요하다.
- 정규화는 추천안(MV ÷16, Residual ÷128)을 쓴다. 팀 확정 전이다. 논문의 min-max는 설정으로 남겨 두었다.
- 블록 단위 L0/L1 Mask는 만들지만 인코더 입력에는 넣지 않는다.
- RTX 3060에서는 아직 재지 않았다. Kaggle T4에서 299프레임을 한 번에 학습하면 인코더만 11.2 GiB다(`docs/GPU_MEASURE.md`).
- TemporalId와 QP는 cv_reader에서 나오지 않는다. NAL 헤더와 HM 디코더 로그에서 읽는다.

## 환경 확인 결과 (2026-12-31, 합성 영상)

HM 공식 `cfg/misc/encoder_randomaccess_main_GOP8.cfg`에 QP 27, Intra Period 32만 지정했다.

| 항목 | 결과 |
|---|---|
| x265 영상 재현 | 2026-12-16 결과와 일치 (I/P/B 4/28/88, TemporalId 64/56) |
| HM 65프레임 | I 3장, B 62장, P 없음 |
| TemporalId (NAL = HM 디코더) | 0: 9, 1: 8, 2: 16, 3: 32 |
| 프레임 QP | I 27, TemporalId 0~3은 28 / 29 / 30 / 31 |
| cv_reader와 HM 디코더 비교 | POC, 프레임 유형, 블록별 참조 POC 모두 일치 |
| MV 정답 비교 (프레임당 1.25, 0.5 화소 이동) | 63,444 / 63,532 블록 일치 (99.86%) |

- 이 설정 그대로는 Open GOP이다. 경계 앞 B-frame 14장이 RASL로 나왔다. 아래의 방식으로 Closed GOP를 만든다.
- TemporalId 0인 B-frame(POC 8 등)은 L1도 과거 프레임을 참조한다. L1을 항상 미래로 가정하면 안 된다. 방향은 `ref_poc - poc`로 판단한다.

## Closed GOP 방식 비교 (2026-12-31, Pilot 앞 96프레임, 224×224)

`compare_gop_modes.py` 결과. GOP는 화면 순서로 I-frame부터 다음 I-frame 직전까지 32프레임이다. "경계를 넘는 프레임"은 실제 블록이 다른 GOP를 참조한 프레임 수다.

| 방식 | 경계를 넘는 프레임 | 파일 크기 | PSNR-Y | 인코딩 시간 (3개 동시 실행) |
|---|---|---|---|---|
| open (HM 기본, CRA) | 8 | 38,405 B | 39.07 dB | 51.7초 |
| idr (`DecodingRefreshType 2`) | 9 | 38,919 B | 38.95 dB | 52.4초 |
| **segment (32프레임씩 따로)** | **0** | 38,903 B | 38.86 dB | 20.0초 |

- IDR로 바꿔도 I-frame 직전 B-frame 7장은 다음 I-frame을 참조하고, 자기 GOP의 앞쪽 프레임과는 연결이 끊긴다.
- segment의 비용은 open 대비 크기 +1.3%, PSNR -0.21 dB이다. TemporalId 분포(12 / 12 / 24 / 48)는 세 방식이 같다.
- `hm_encode.py`의 기본값은 segment다. 이어 붙인 파일 하나를 HM 디코더와 cv_reader가 모두 정상으로 읽었다.
- POC는 GOP마다 0부터 다시 시작한다. 참조 프레임 번호는 `frame_idx + (ref_poc - poc)`로 구한다.
- 시간은 Docker CPU 12개 제한에서 세 방식을 동시에 돌린 값이라 정밀한 속도 비교가 아니다.

## Pilot Metadata 결과 (2026-12-31, 299프레임, 224×224)

| 항목 | 값 |
|---|---|
| I-frame | 0, 32, 64, 96, 128, 160, 192, 224, 256, 288 (10장). 나머지 289장은 B |
| TemporalId 0 / 1 / 2 / 3 | 38 / 37 / 75 / 149 |
| 참조 edge | 687개 (과거 407, 미래 280). GOP를 넘는 참조 0 |
| 인코딩 | 97.0 kbps, PSNR-Y 38.58 dB, 10개 동시 실행 32.1초 (CPU 합계 260.7초) |

원본에는 바로 앞 프레임과 사실상 같은 프레임이 12개 있다 (11, 36, 60, 84, 109, 133, 158, 182, 207, 231, 255, 280). 이 프레임의 MV와 Residual이 거의 0이어도 추출 오류가 아니다.

## 해상도 비교 (2026-12-31, Pilot 299프레임, QP 27)

| 항목 | 224×224 | 448×448 | 1920×1080 |
|---|---|---|---|
| 인코딩 시간 (GOP 10개 동시, 이 PC의 CPU) | 32초 | 209초 | 3,067초 |
| 신호 추출 시간 | 0.7초 | 2.3초 | 18.2초 |
| 파일 크기 | 145 KB | 370 KB | 1,797 KB |
| 참조 edge | 687 | 789 | 835 |
| MV가 0인 블록 | 37% | 24% | 23% |
| Residual이 0이 아닌 화소 (B) | 11.2% | 11.7% | 11.3% |
| Residual이 0 또는 255인 화소 (B) | 0.001% | 0.001% 미만 | 0.001% 미만 |
| **움직이는 칸의 MV 방향이 광류와 30도 이내** | 69% | 79% | 85% |
| **움직이는데 MV가 거의 0인 칸** | 15.7% | 6.0% | 4.8% |
| 움직이는 칸의 MV 오차 중앙값 (원본 화소) | 1.92 | 1.25 | 0.80 |

- 프레임 유형, TemporalId 분포, 프레임 QP, I-frame 위치는 세 해상도가 같다.
- 마지막 세 줄은 HM과 무관하게 원본에서 계산한 광류(OpenCV DIS)와 비교한 값이다. 광류도 추정값이라 정답은 아니다. 바로 옆 프레임을 참조한 블록만, 모든 해상도에 공통인 칸에서 비교했다.
- PSNR은 해상도마다 비교 대상 화면이 달라 넣지 않았다.
- 영상 1개, QP 하나의 결과다. 세 인코딩을 같은 조건에서 돌렸지만 다른 프로그램도 켜져 있어 시간은 대략의 값이다.

**추천: 448×448로 인코딩하고 인코더 입력에서 224×224로 줄인다.** 224보다 움직임을 뚜렷하게 잘 잡고, 원본의 약 1/15 시간이 든다. 학습 영상이 많아 시간이 부족하면 224가 대안이다. 최종 결정은 팀 회의에서 한다.

| 같은 길이의 영상 수 (이 PC 기준 계산) | 224 | 448 | 원본 |
|---|---|---|---|
| 1,000개 | 9시간 | 58시간 | 36일 |
| 10,000개 | 4일 | 24일 | 355일 |

## 인코딩 설정 (팀 결정)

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
| 원본 영상 | H.264, yuv420p, 1920×1080, 25 FPS, 11.96초, 299프레임 (ffprobe로 확인) |

Baseline 항목은 팀에서 공유한 결과이며 이 모듈에서 다시 실행한 값이 아니다.
공식 배포처: Hugging Face `zai-org/MotionBench`의 `MotionBench/self-collected/xd9PcJ52osNgWGHa.mp4` (라이선스 표기 CC BY-NC-SA 4.0). 영상은 저장소에 올리지 않는다.

## 환경

| 항목 | 팀 공통 | 추출용 Docker | 이전 확인 (Kaggle) |
|---|---|---|---|
| OS | WSL Ubuntu 24.04 | Ubuntu 24.04 | Kaggle Linux |
| Python | 3.12 | 3.12.3 | 3.13 |
| PyTorch / torchvision | 팀 명세 따름 | 2.15.0 / 0.29.2 (CPU) | 2.15.0 / 0.29.2 |
| transformers | 4.57.6 | 없음 | 5.20.2 (구조 확인 시) |
| 정밀도 | bfloat16 / SDPA | CPU float32 | fp16 (T4는 bf16 하드웨어 미지원) |
| GPU | RTX 3060 12GB | 없음 | Tesla T4 |
| 코덱 | HM | HM 18.0, FFmpeg 5.1 패치본 cv_reader, numpy 1.26.4 | x265 3.5, cv_reader |

HM과 cv_reader는 팀 공통 `beyond` 환경과 분리한다.
