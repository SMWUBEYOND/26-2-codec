# 학습 방식과 학습 데이터 조사 (2027-01-01)

논문과 배포 페이지에서 확인한 내용이다. 우리가 학습해서 얻은 결과는 없다. "추천"은 조사와 지금까지의 측정을 바탕으로 한 제안이고, 결정은 팀이 한다.

## 1. 논문 3편

세 번째 논문으로 HIMMEL을 골랐다. 고정된 비전 인코더에 코덱 특징을 맞추는 단계가 따로 있어 우리 2단계 학습 계획과 가장 비슷하고, Qwen 계열에서 시험했다.

| | CoPE-VideoLM [1] | EMA [2] | HIMMEL [3] |
|---|---|---|---|
| 입력 | MV + Residual | MV만 | MV + Residual + I-frame |
| 코덱 | MPEG-4, GOP 240, B-frame 안 씀 | H.264, 키프레임 간격 최대 8 | 로더는 MPEG-4 Part 2, 비교용으로 H.264 등 |
| 코덱 토큰 | 30프레임(1초) 묶음마다 8개 | GOP 전체를 프레임 1장 토큰 수로 합침 | 구간마다 64개 |
| 기본 모델 | LLaVA-Video-7B (SigLIP + Qwen2-7B) | SigLIP + Qwen2-7B | Qwen2.5-VL-7B, Qwen3-VL-8B |
| 1단계 | 고정된 비전 인코더의 패치 특징을 맞히기 (패치별 MSE) | MV만으로 동작 분류 → 이어서 캡션 학습 | 두 시점 사이의 비전 특징 변화량에 맞추기 (InfoNCE + 코사인) |
| 1단계에서 고정 | 비전 인코더 | 비전 인코더, LLM | 비전 인코더, projector, LLM |
| 2단계 | 전체 학습 | 전체 학습 | 비전 인코더·LLM 고정, LoRA(r=32) |
| RGB와 결합 | I, P 토큰을 시간 순서로 번갈아 배치 | 인코더 안에서 cross-attention | 각 기준 프레임 바로 뒤에 배치 |
| 학습 데이터 | LLaVA-Video-178K (139만 QA) | SSV2, LLaVA-558k, Valley-702k, VideoChat2-IT 등 | LLaVA-Video-178K |
| 학습 장비 | 1단계 A100 16대 2일, 2단계 A100 64대 14일 | A100 16대 약 16시간 (분류 학습은 8대 별도) | H20 8대, 약 10 + 11시간 |

**1단계 정렬을 빼면 세 논문 모두 나빠졌다** (각 논문 안에서의 비교).

| | 1단계 없음 | 있음 |
|---|---|---|
| CoPE, PerceptionTest / NExT-QA | 63.45 / 74.56 | 67.33 / 77.37 |
| EMA, 자체 MotionBench (동작 분류 학습 유무) | 45.6 | 49.2 |
| HIMMEL, Video-MME | 62.00 | 63.52 |

주의: EMA 논문의 "MotionBench"는 2,300개 영상으로 만든 **다른 벤치마크**다. 우리가 쓰는 MotionBench(8,052문항)의 점수와 비교하면 안 된다.

## 2. 우리에게 적용할 점

| 항목 | 논문에서 확인한 것 | 우리 추천 |
|---|---|---|
| 학습 순서 | 셋 다 단계를 나눔 | 팀 계획의 2단계 유지 |
| 1단계 목표 | HIMMEL은 특징을 평균 내어 비교. CoPE는 패치별로 비교하지만 보조 Transformer 2개가 더 필요 | **HIMMEL 방식부터.** 프레임당 토큰 8개와 RGB 토큰의 개수 차이 문제를 피하고 구현이 작다. CoPE 방식은 두 번째 후보 |
| Loss | HIMMEL 안에서 MSE 62.0, InfoNCE+코사인 63.5. CoPE는 MSE로 성공 | InfoNCE + 코사인으로 시작 |
| 고정 범위 | HIMMEL: LoRA 63.5, 전체 학습 63.3 | 비전 인코더·LLM 고정, 필요하면 LoRA |
| RGB와 결합 | HIMMEL: 앞이나 뒤에 몰아 넣으면 1.4~2.0점 낮음. CoPE: 시간 순서, 구조 변경 없음 | I-frame RGB와 코덱 토큰을 시간 순서로 배치 |
| RGB Anchor | HIMMEL: I-frame 없이 MV+Residual만 쓰면 50.8, 기준 프레임 8장만 쓰면 58.0 | RGB Anchor는 꼭 필요 |
| MV 정규화 | HIMMEL도 잘라내고 일정 비율로 나눔 (상수는 미공개) | 고정 ÷16 유지 |
| 위치 정보 | EMA: 시간 위치 임베딩을 빼면 49.2 → 44.8. CoPE 논문에는 위치 임베딩 언급이 없음 | Motion 분기에 위치 임베딩 추가. 단, EMA 결과는 시간 위치이고 우리 문제는 화면 위치라 직접 근거는 아니다 |

**1단계에서는 정답 문장이 필요 없다.** 영상만 있으면 된다. Qwen 비전 특징은 고정이므로 미리 뽑아 저장할 수 있고, 학습할 때 LLM을 GPU에 올리지 않아도 된다. Kaggle T4에서 인코더만 128프레임을 한 번에 학습할 때 4.8 GiB였다. Attention과 Projector를 더한 값은 재지 않았다.

### 논문과 다른 점 (위험)

1. **B-frame.** CoPE는 B-frame을 쓰지 않는다. EMA는 P/B-frame에서 앞방향 MV만 골라 쓴다. HIMMEL은 본문에서 B-frame 처리를 분명히 밝히지 않았다. 우리는 I를 빼면 전부 B이고 L0·L1을 모두 쓰므로 이 논문들의 결과가 그대로 나온다고 볼 수 없다. B-frame을 다룬 다른 논문은 5.3절에 있다. 반대로 이 부분이 우리 연구의 차별점이다.
2. **토큰 수.** CoPE는 1초에 8개, 우리는 25 FPS 전체 프레임에 8개씩이라 1초에 200개로 25배다. 12초 영상은 2,352개지만 1분이면 약 12,000개다. 긴 영상에서는 압축이나 프레임 선택이 필요하다.
3. **HIMMEL의 코덱 비교**(HEVC와 H.264 차이 0.04점)에서 HEVC의 MV는 비트스트림 값이 아니라 복원 화면에서 다시 계산한 값이다. HEVC MV가 효과적이라는 근거로 쓸 수 없다.
4. 논문의 장비는 A100/H20 여러 대다. 우리는 데이터와 모델을 훨씬 줄여야 한다.

## 3. 학습 데이터 후보

평가용 MotionBench는 Pexels, Panda-70M, 영화 클립, MedVid, SportsSloMo, HA-ViD, Unity 합성 영상으로 만들어졌다 [4].

| | MSVD-QA | MSRVTT-QA | LLaVA-Video-178K | VideoChat2-IT | WebVid-10M |
|---|---|---|---|---|---|
| 영상 수 | 1,970 (학습 1,200) | 10,000 (학습 6,513) | 178,510 | 전체 수 미기재 | 약 1,000만 |
| QA 수 | 학습 30,933 | 학습 158,581 | 주관식 96만, 객관식 19.6만 | 주석 190만 (이미지 포함) | 없음 (캡션만) |
| 길이 | 대개 10초 미만 | 평균 약 14.8초 | 0~3분, 총 약 2,000시간 | 미기재 | 총 약 52,000시간 |
| QA 형식 | 자동 생성, what/who/how/when/where | 같음 | 캡션, 주관식, 객관식 | 분류, 추론, 대화, 캡션 | - |
| 영상 내려받기 | Hugging Face 1.84 GB (제3자 배포) | Hugging Face 2.19 GB (제3자 배포) | 저장소에 포함, 전체 1.28 TB | 원본마다 따로. 일부만 80.9 GB로 배포 | **배포 중단** (2024-02부터 URL도 제공 안 함) |
| 라이선스 | 배포 페이지에 없음 | 배포 페이지에 없음 | Apache 2.0 표기와 "학술 연구·교육용만" 문구가 함께 있음 | 주석 MIT, 영상은 학술 연구용만. 동의 필요 | 비상업 연구 12개월 |
| MotionBench 중복 | 공통 출처 표시 없음 | 공통 출처 표시 없음 | **YouTube 부분은 위험** (아래) | 공통 출처 표시 없음 | 공통 출처 표시 없음 |

출처 목록만 비교한 것이다. 실제 영상은 내려받은 뒤 파일 해시와 화면으로 확인해야 한다.

**중복 위험:** Panda-70M은 HD-VILA-100M에서 만든 데이터다 [5]. LLaVA-Video-178K에도 HD-VILA-100M 영상이 들어 있다. 따라서 `youtube` 폴더는 쓰지 않는 것이 안전하다.

### HM 인코딩 비용

Pilot 측정값으로 계산했다(프레임당 224는 0.107초, 448은 0.700초. 이 PC에서 GOP 10개 동시). **모두 25 FPS이고 Pilot과 비슷한 화면이라고 가정한 어림값**이다.

| 데이터 | 영상 길이 합 | 224×224 | 448×448 |
|---|---|---|---|
| MSVD 학습 1,200개 (10초로 계산) | 3.3시간 | 9시간 | 2.4일 |
| MSR-VTT 학습 중 1,000개 | 4.1시간 | 11시간 | 3.0일 |
| MSR-VTT 학습 6,513개 | 26.8시간 | 3.0일 | 19.6일 |
| NExT-QA 학습 중 1,000개 (평균 44초) | 12.2시간 | 1.4일 | 8.9일 |
| NExT-QA 학습 3,870개 | 47.3시간 | 5.3일 | 34.5일 |
| LLaVA-Video-178K 전체 | 2,000시간 | 224일 | 약 4년 |
| WebVid-10M 전체 | 52,000시간 | 약 16년 | 약 104년 |

### 저장 공간

Pilot(11.96초)에서 잰 파일 크기를 영상 길이에 비례해 늘린 어림값이다. 원본 영상 크기는 넣지 않았다.

| 저장할 것 | Pilot 1개 | MSVD 1,200개 | MSR-VTT 1,000개 | NExT-QA 1,000개 | NExT-QA 3,870개 |
|---|---|---|---|---|---|
| HM bitstream 224 | 0.15 MB | 0.15 GB | 0.18 GB | 0.5 GB | 2.1 GB |
| HM bitstream 448 | 0.37 MB | 0.37 GB | 0.46 GB | 1.4 GB | 5.3 GB |
| HM bitstream 1920×1080 | 1.80 MB | 1.8 GB | 2.2 GB | 6.6 GB | 25.6 GB |
| Metadata (448, 블록 참조 포함) | 0.81 MB | 0.8 GB | 1.0 GB | 3.0 GB | 11.6 GB |
| 인코더 입력 신호 (224, 압축 `.npz`) | 3.48 MB | 3.5 GB | 4.3 GB | 12.8 GB | 49.5 GB |
| Codec Feature (512차원, BF16) | 2.45 MB | 2.5 GB | 3.0 GB | 9.0 GB | 34.9 GB |

- **저장 공간은 걸림돌이 아니다.** 추천 데이터(MSVD 1,200 + MSR-VTT 1,000 + NExT-QA 1,000)를 448로 인코딩하고 Metadata, 입력 신호까지 저장하면 약 28 GB다. 오래 걸리는 것은 인코딩 시간이다.
- 입력 신호는 꼭 압축해서 저장한다. 압축하지 않은 float32 배열은 Pilot 1개에 330 MB라 약 95배다.
- 학습 중에는 인코더가 계속 바뀌므로 Codec Feature는 저장해 두고 쓸 수 없다. 인코더를 고정한 뒤에만 저장한다.

## 4. 추천

| 순서 | 데이터 | 쓰는 곳 | 이유 |
|---|---|---|---|
| 1 | MSVD 학습 영상 1,200개 | 코드 확인, 1단계 정렬 | 작고 짧다. 448로도 2~3일 |
| 2 | MSR-VTT 학습 영상 일부 (1,000개부터) | 1단계 정렬 확대 | 길이가 짧고 내려받기 쉽다 |
| 3 | LLaVA-Video-178K의 `0_30_s_nextqa` (2.78 GB) | 2단계 QA 학습 | 객관식이 있어 MotionBench와 형식이 가깝고, 시간·인과 질문이 많다. 30초 이하만 모여 있다 |

- MSVD-QA와 MSRVTT-QA의 질문은 자동 생성된 what/who 중심이라 **움직임 학습용 QA로는 약하다.** 영상은 1단계에 쓰고, 2단계는 NExT-QA를 중심으로 한다. MSRVTT-QA 표본 50개를 사람이 확인한 연구에서는 12%가 영상과 맞지 않거나 모호했다 [6].
- NExT-QA는 팀 후보 목록에 따로 없지만 후보인 LLaVA-Video-178K 안에 들어 있다. 영상 출처는 VidOR(YFCC-100M)이다.
- 1단계에 문장이 필요 없으므로 WebVid가 없어도 된다. WebVid와 LLaVA-Video-178K 전체는 제외한다.
- MSVD와 MSR-VTT는 라이선스가 배포 페이지에 적혀 있지 않다. 연구용으로만 쓰고 다시 배포하지 않는다.

**정해야 할 것:** 1단계 Loss와 정렬 대상, 2단계 데이터(NExT-QA 추가), 학습 영상 수(해상도와 함께), 긴 영상의 토큰 줄이기.

## 5. 추가 조사: 융합, 경량 구조, 계층 모델링

논문 원문(HTML판)에서 확인한 수치다. 데이터와 모델이 서로 다르므로 **논문끼리 점수를 비교하면 안 되고**, 같은 논문 안의 차이만 본다.

### 5.1 MV와 Residual을 합치는 방법

| 논문 | 방법 | 그 논문 안에서의 비교 |
|---|---|---|
| CoViAR [12] | RGB, MV, Residual을 따로 학습하고 마지막 점수를 더함 | UCF-101: 점수 합 90.8 > 특징 연결 89.7 > 평균 88.1 |
| DMC-Net [13] | MV와 Residual을 처음부터 5채널로 쌓아 한 네트워크에 입력 | 이유: 둘의 관계를 따로 된 CNN은 배울 수 없다 |
| CoCap [14] | MV와 Residual을 각각 인코딩한 뒤 **더함** → I-frame과 cross-attention | MSR-VTT CIDEr: I+MV 55.3, I+Residual 54.9, 셋 다 56.2. cross-attention이 없으면 54.3 |
| AdaCodec [15] | Residual 3채널과 MV 2채널을 쌓아 ViT 하나에 입력 | 결합 방법끼리의 비교는 찾지 못함 |
| CoPE [1] | 분기 2개의 토큰을 **이어 붙임** (지금 우리 방식) | 결합 방법끼리의 비교는 찾지 못함 |
| HIMMEL [3] | MV와 Residual을 게이트로 합친 뒤, I-frame과 다시 게이트로 합침 | Video-MME: 이어 붙이기 62.33, 가중합 62.78, 게이트 63.52 |

- **MV와 Residual은 서로 보완한다.** MM-ViT [16]에서 MV를 빼면 2.54점, Residual을 빼면 1.83점 떨어졌다(UCF-101).
- **두 신호만으로는 부족하다.** HIMMEL은 I-frame 정보 없이 MV+Residual을 합치면 50.78로, MV만(55.93)이나 Residual만(54.94) 쓸 때보다도 낮았다. I-frame을 함께 넣으면 63.52다.
- HIMMEL의 결합 방법 차이는 1.2점이고 95% 구간이 서로 겹친다. 확실한 차이로 보기 어렵다.

**추천: 지금의 이어 붙이기(Motion 4 + Residual 4)를 유지한다.** I-frame Motion 자리를 Mask로 빼기 쉽고 명세서의 `[F, 8, D]`와도 맞는다. 대신 뒤의 Attention에서 코덱 토큰이 I-frame RGB를 볼 수 있게 하는 것이 중요하다. 게이트 결합은 나중의 비교 후보로 둔다.

### 5.2 가벼운 인코더

| 모델 | MV / Residual 인코더 | 크기·계산량 |
|---|---|---|
| CoViAR [12] | ResNet-18을 하나씩. I-frame은 ResNet-152 | MV 분기 11.7M (MoCLIP-Lite 논문의 표) |
| DMC-Net [13] | 합성곱 6층으로 MV를 다듬고 ResNet-18로 분류 | 다듬는 부분 0.23 GFLOPs, ResNet-18은 1.78 GFLOPs |
| EMA [2] | MV만, Transformer 2층 | 층 수별 MotionBench 점수 1층 47.2, **2층 49.2**, 3층 48.8, 4층 49.0 |
| CoCap [14] | MV와 Residual에 ViT 2층씩 | 각각 4층(결합부 2층)으로 늘리면 56.2 → 55.2 |
| MoCLIP-Lite [17] | MV만, EfficientNet-B0 | 5.3M |
| CoPE [1] | 분기 2개, Residual은 ResNet-18 | 합계 15M 미만 |
| **우리** | CoPE 방식 | **14.80M** (512차원) |

- **깊게 쌓아도 좋아지지 않았다.** EMA와 CoCap 모두 2층이면 충분했다. 우리 Transformer는 4층이다.
- 우리 2048차원 모델은 14.65M 중 12.86M이 Residual 분기이고, 그중 11.17M이 ResNet-18이다. 줄인다면 Residual 분기가 먼저다.

**추천: 15M 구조로 시작하고, 학습이 되면 Transformer 4층과 2층을 비교한다.** 추론 메모리는 이미 작아서(T4 0.21 GiB) 지금 줄일 이유는 학습 메모리뿐이다.

### 5.3 코덱 구조를 이용한 계층적 시간 모델링

| 논문 | 어떤 계층을 쓰나 | B-frame | TemporalId |
|---|---|---|---|
| ReMoRa [18] | 2단계: GOP 안(I-frame + MV) → GOP 사이. Mamba 사용 | P와 구별하지 않고 MV 사용 | 안 씀 |
| EMA [2] | GOP 안에서 합친 뒤 LLM이 GOP 사이를 봄 | 앞방향 MV만 사용 | 안 씀 |
| CoCap [14] | GOP 안에서 self-attention → I-frame과 cross-attention | **B와 P를 구별하는 임베딩** 추가 | 안 씀 |
| CoTAC [19] | I / 그 외 프레임의 2종류 | P와 똑같이 처리, **L1 MV는 버림** | 안 씀 |
| 시간 계층 적응형 신경망 압축 [20] | **Hierarchical B의 시간 계층마다 다르게 처리** | 핵심 대상 | 시간 계층을 씀. 영상 이해가 아니라 압축 연구 |

- **GOP 계층은 효과가 확인됐다.** ReMoRa의 계층 모듈을 cross-attention으로 바꾸면 Video-MME 64.3 → 62.5, NExT-QA 84.2 → 81.9, 단순 덧셈이면 61.3과 81.5로 떨어졌다.
- **TemporalId나 실제 참조 관계를 Attention에 넣은 영상 이해 논문은 이번 검색에서 찾지 못했다.** CoTAC은 B-frame의 양방향 구조를 이용하지 않는다고 스스로 밝혔다. 우리 연구의 차별점이 될 수 있지만, 검색 몇 번의 결과이므로 "처음"이라고 쓰려면 더 찾아봐야 한다.
- 압축 연구 [20]는 시간 계층별 처리를 더해 기준 대비 비트 절감이 21.13%에서 39.86%로 늘었다. 시간 계층마다 역할이 다르다는 간접 근거일 뿐, 영상 이해에 도움이 된다는 증거는 아니다.

**제안 (Attention 담당과 논의):**
1. 비교 기준에 **GOP만 쓰는 계층 모델**을 넣는다. TemporalId와 참조 관계의 효과를 GOP 경계의 효과와 나눠 볼 수 있다.
2. B-frame은 L0와 L1을 모두 쓰는 지금의 4채널을 유지하고, L1을 뺀 경우와 비교한다.

## 출처

1. CoPE-VideoLM, [arXiv 2602.13191v2](https://arxiv.org/abs/2602.13191): 3.3절, 4.1절, 부록 C, H.2
2. Efficient Motion-Aware Video MLLM (EMA), CVPR 2025, [arXiv 2503.13016](https://arxiv.org/abs/2503.13016): 3.2절, 3.4절, 3.5절, 4.1절, 표 4, 부록 B
3. HIMMEL, [arXiv 2605.08158v3](https://arxiv.org/abs/2605.08158): 식 6~8, 표 1, 4, 5, 21, 26, 29, 36, 39, 부록 C, P, R
4. MotionBench, [arXiv 2501.02955](https://arxiv.org/abs/2501.02955), [데이터](https://huggingface.co/datasets/zai-org/MotionBench) (CC-BY-NC-SA-4.0)
5. Panda-70M, [arXiv 2402.19479](https://arxiv.org/abs/2402.19479)
6. [arXiv 2206.02082](https://arxiv.org/abs/2206.02082) (검색 결과에서 확인, 원문 표는 직접 보지 않음)
7. MSVD-QA, MSRVTT-QA: [원 배포](https://github.com/xudejing/video-question-answering), 분할별 수 [arXiv 2106.13432](https://arxiv.org/abs/2106.13432) (검색 결과에서 확인), 질문 유형 [arXiv 2206.08155](https://arxiv.org/abs/2206.08155) 부록, [MSVD 원본](https://www.cs.utexas.edu/~ml/clamp/videoDescription/), [MSVD 영상](https://huggingface.co/datasets/friedrichor/MSVD), [MSR-VTT 영상](https://huggingface.co/datasets/friedrichor/MSR-VTT), [MSR-VTT 논문](https://www.microsoft.com/en-us/research/publication/msr-vtt-a-large-video-description-dataset-for-bridging-video-and-language/)
8. LLaVA-Video-178K, [arXiv 2410.02713](https://arxiv.org/abs/2410.02713), [데이터](https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K)
9. VideoChat2-IT, [데이터](https://huggingface.co/datasets/OpenGVLab/VideoChat2-IT), [일부 영상](https://huggingface.co/datasets/ynhe/videochat2_data)
10. WebVid, [저장소](https://github.com/m-bain/webvid), 총 길이 [TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/webvid)
11. NExT-QA, [arXiv 2105.08276](https://arxiv.org/abs/2105.08276), [저장소](https://github.com/doc-doc/NExT-QA)
12. CoViAR, [arXiv 1712.00636](https://arxiv.org/abs/1712.00636): 3.2절, 부록 B 표 9
13. DMC-Net, [arXiv 1901.03460](https://arxiv.org/abs/1901.03460): 표 1, 2
14. CoCap (Accurate and Fast Compressed Video Captioning), [arXiv 2309.12867](https://arxiv.org/abs/2309.12867): 3.2절, 표 4, 6. H.264 사용
15. AdaCodec, [arXiv 2606.02569](https://arxiv.org/abs/2606.02569): 3절. 코덱 파일의 신호가 아니라 직접 계산한 MV·Residual을 쓰고 B-frame은 없음
16. MM-ViT, [arXiv 2108.09322](https://arxiv.org/abs/2108.09322): 표 3
17. MoCLIP-Lite, [arXiv 2509.17084](https://arxiv.org/abs/2509.17084): 표 1
18. ReMoRa, [arXiv 2602.16412v2](https://arxiv.org/abs/2602.16412): 4.2절, 표 5. H.264 사용
19. CoTAC, [arXiv 2612.05248](https://arxiv.org/abs/2612.05248): 부록 "Treatment of P- and B-frames"
20. Neural Video Compression with Temporal Layer-Adaptive Hierarchical B-frame Coding, [arXiv 2308.15791](https://arxiv.org/abs/2308.15791) (초록만 확인)
