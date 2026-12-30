# Qwen3-VL-2B 구조 확인 (체크리스트 5번, 2026-12-16)

> 2026-12-31 갱신: 현재 팀 후보는 인코더·Attention 512차원, 마지막 Projector에서 2048차원이다. 아래의 d = 2048 결론은 Attention과 Projector를 거치지 않고 LLM에 바로 넣는 시험용 설정이며, 보존한다.

## 근거 (직접 읽은 원문)
- 설정: https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/raw/main/config.json
- 전처리: 같은 저장소의 preprocessor_config.json, video_preprocessor_config.json
- 코드: huggingface/transformers main 브랜치의 `models/qwen3_vl/modeling_qwen3_vl.py`, `configuration_qwen3_vl.py`
- 주의: `configuration_qwen3_vl.py`의 기본값(hidden_size 1152, out_hidden_size 3584, depth 27)은 **2B 값이 아니다**. 2B는 아래 config.json 값을 쓴다.

## 1. 2B 모델 값 (config.json)

| 부분 | 항목 | 값 |
|---|---|---|
| LLM (text_config) | hidden_size | **2048** |
| | 층 수 / 헤드 / KV 헤드 / head_dim | 28 / 16 / 8 / 128 |
| | dtype | bfloat16 (T4는 bf16 미지원 → fp16으로 로드) |
| 비전 인코더 (vision_config) | depth / hidden_size / heads | 24 / 1024 / 16 |
| | **out_hidden_size** (LLM에 넣는 차원) | **2048** |
| | patch_size / spatial_merge_size / temporal_patch_size | 16 / 2 / 2 |
| | deepstack_visual_indexes | [5, 11, 17] |
| 기타 | video_token_id / vision_start / vision_end | 151656 / 151652 / 151653 |
| | transformers_version | 4.57.0.dev0 (이 버전 이상 필요) |

## 2. 비전 토큰이 LLM에 들어가는 경로 (코드 기준)
1. `Qwen3VLVisionModel` (모델 안 이름 `visual`): 16×16 패치, 시간 2프레임을 묶어 임베딩 → 블록 24개.
2. 블록 5·11·17 뒤의 출력을 각각 deepstack용 merger로 2048차원으로 만든다 (3개).
3. 마지막 `merger`: 2×2 패치를 합쳐 2048차원으로 만든다 → `pooler_output`. 이것이 비디오 토큰이다.
4. `Qwen3VLModel.forward`: 텍스트 임베딩에서 video_token_id 자리(`video_mask`)에 `masked_scatter`로 비디오 토큰을 채운다.
5. DeepStack: LLM의 **앞 3개 층** 출력에서, 비디오 토큰 자리에 2번의 특징을 **더한다** (`_deepstack_process`, 교체가 아니라 덧셈).
6. 위치: 비디오 (T, H, W) 격자를 T개의 (1, H, W)로 나누고, 프레임 사이에 텍스트 타임스탬프 토큰을 둔다 (`get_rope_index`).

토큰 수 (계산): 224×224면 시간 묶음 하나(2프레임)당 (224/16)² / 4 = **49토큰**.

## 3. Δ-Encoder 연결에 대한 결론
- **d = 2048**로 맞춘다. 비디오 토큰(merger 출력)과 LLM 입력이 모두 2048차원이라, Δ-토큰을 LLM 시퀀스에 넣든 Attention 담당의 attention 모듈에서 비디오 토큰과 섞든 2048이어야 한다.
- 논문 값 1152는 CoPE 쪽 비전 인코더 차원이라 우리 모델과 맞지 않는다.
- 파라미터 (공식 계산, 4번 Kaggle 실측값 14.69M과 같은 공식):

| d | Transformer 폭 | 전체 | 15M 미만 |
|---|---|---|---|
| 1152 | 171 | 14,692,182 (실측 14.69M) | O |
| 2048 | 171 | 15,000,406 | X (406개 초과) |
| 2048 | **162** | **14,657,938** | O |

→ `cope_delta_encoder.py`에 `config_qwen3vl_2b()` (d=2048, 폭 162) 추가. Kaggle에서 다시 돌려 확인 필요.

## 4. 팀과 정해야 할 것
1. **Δ-토큰 넣는 위치** (Attention·LLM 담당): (a) LLM 입력 시퀀스에 별도 토큰으로 끼우기 (CoPE 방식, placeholder 토큰 필요), (b) attention 모듈에서 비디오 토큰과 결합.
2. **시간 단위 맞추기**: Qwen3-VL은 2프레임을 한 토큰 묶음으로 만든다 (temporal_patch_size=2). Δ-토큰은 P/B 프레임마다 나온다 → 2프레임에 Δ-토큰 하나인지 둘인지 정해야 한다.
3. DeepStack은 비디오 토큰 자리에만 더해진다. Δ-토큰 자리는 `visual_pos_masks`에 넣지 않는 것이 기본 동작이다.

## 5. 코드 떼오기 위치
- 비전 인코더: `model.model.visual` (Qwen3VLVisionModel)
- LLM: `model.model.language_model` (Qwen3VLTextModel)
- 비디오 토큰 삽입: `Qwen3VLModel.forward`의 `get_video_features` → `get_placeholder_mask` → `masked_scatter`
- 로드: `Qwen3VLForConditionalGeneration.from_pretrained("Qwen/Qwen3-VL-2B-Instruct", dtype=torch.float16)` (T4 기준)
- 실행 확인 스크립트: `codec_encoder/check_qwen3vl.py` (Kaggle GPU, 인터넷 켜기). 설정값 대조, 모듈 경로·파라미터 수, 비전 인코더 단독 shape, Δ-토큰 8개를 텍스트 임베딩 사이에 넣어 LLM 통과, 프로세서 경로의 비디오 토큰 수를 확인한다. 결과는 아래 6절에 기록.

## 6. 실행 확인 결과 (Kaggle Tesla T4, torch 2.11.0, transformers 5.20.2, fp16, 2026-12-16)

- 로드: 30초 (내려받기 4.26GB 별도), 전체 2.128B 파라미터, GPU 3.96 GiB
- 설정값 12개 모두 config.json 과 일치 (1절 표)
- 모듈 경로와 크기 (떼오기 경로):

| 경로 | 클래스 | 파라미터 |
|---|---|---|
| `model.model.visual` | Qwen3VLVisionModel | 407.0M (blocks 24개 302.31M, merger 25.17M, deepstack_merger_list 3개 75.54M, patch_embed 1.57M) |
| `model.model.language_model` | Qwen3VLTextModel | 1720.6M |
| `model.lm_head` | Linear | 임베딩과 가중치 공유 (`tie_word_embeddings=True`) |

- 비전 인코더 단독 (프레임 4장 224×224, 가짜 패치 (392, 1536)): 비디오 토큰 **(98, 2048)** = 2프레임 묶음 2개 × 49토큰, DeepStack 3개 모두 (98, 2048). 반환 형식은 `BaseModelOutputWithDeepstackFeatures` (`pooler_output` = merger 출력, `last_hidden_state` = merger 전 (392, 1024))
- 프로세서 경로 (실제 프레임 4장): `video_grid_thw [[2, 14, 14]]`, `<|video_pad|>` 98개 = 비전 출력 98개, 전체 forward 성공 → `masked_scatter`로 비디오 토큰 자리에 채우는 경로 확인
- **Δ-토큰 끼워 넣기 시험**: [텍스트 7][Δ-토큰 8 (`config_qwen3vl_2b`, 14.65M)][텍스트 2] → LLM 입력 (1, 17, 2048) → 출력 (1, 17, 2048), logits (1, 17, 151936), NaN 없음, 최대 GPU 4.04 GiB
- 토큰 크기 (토큰당 L2 norm, 가짜 입력·학습 전이라 참고용): 텍스트 임베딩 1.35, 비디오 토큰 22.91, Δ-토큰 26.08. 텍스트 임베딩과 비전 쪽 토큰의 크기 차이가 크다 → Δ-토큰 projection·정규화 설계 시 참고 (LLM 담당)
- 프로세서 경고 2개 (LLM 담당 참고): `video_metadata`가 없으면 fps=24로 가정해 타임스탬프를 만든다. `cap_pixels_per_frame` 기본 동작이 v5.22에서 바뀐다.

## 7. Kaggle에서 팀 공통 환경 버전 맞추기 (2026-12-16)

Kaggle GPU 노트북(Tesla T4)에 팀 명세 버전을 pip로 설치한 결과:
- Python 3.13.16 (명세 3.12, Kaggle 시스템 Python이라 변경 불가), torch 2.15.0+cu132 (CUDA 13.2), torchvision 0.29.2+cu132, transformers 4.57.6, accelerate 1.16.0, av 19.1.0, decord 0.6.0 (import 성공)
- 드라이버 580.178.04 (nvidia-smi 표시 CUDA 13.0)에서 `torch.cuda.is_available()` True, Tesla T4 인식
- `torch.cuda.get_arch_list()`: sm_75, sm_80, sm_86, sm_90, sm_100, sm_120 → T4(sm_75)와 RTX 3060(sm_86) 모두 포함
- bf16: `is_bf16_supported()` = True, `is_bf16_supported(including_emulation=False)` = **False** → T4에서 bf16은 에뮬레이션. Kaggle T4에서는 fp16 사용, bf16 속도·메모리는 3060에서 측정
- pip 경고(gradio·diffusers와 huggingface-hub 0.36.2 / pillow 13 충돌)는 Kaggle 기본 패키지 문제로 우리 코드와 무관. huggingface-hub 0.36.2는 transformers 4.57.6의 요구(`<1.0,>=0.34.0`) 때문
