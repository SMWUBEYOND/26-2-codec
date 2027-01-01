# Temporal Attention

Codec Token `[F, 8, 512]`과 Metadata를 받아 프레임 사이의 관계를 처리하는 모듈이다.

> **상태 (2027-01-01):** Metadata 전처리, 참조 그래프, Attention 입력 확인 코드를 만들고, 더미 데이터와 Pilot 영상의 `codec_metadata.json`으로 확인했다. GPU(RTX 3060)에서는 더미 데이터로 확인했다. Codec Feature는 더미만 썼다. 실제 `codec_metadata.pt`, `block_refs.npz`, Encoder 출력으로는 아직 실행하지 않았다.

## 파일

| 파일 | 하는 일 | 상태 |
|---|---|---|
| `modules/metadata.py` | Metadata 읽기, 정렬, 검사, GOP 구분, Padding, 더미 생성 | 구현 |
| `modules/reference_graph.py` | 블록 참조를 프레임 단위로 집계, 참조 그래프 `[F, F]` 생성 | 구현 |
| `modules/attention_inputs.py` | 토큰 Mask `[F, 8]`, 더미 Feature, 입력 확인, 토큰 단위 참조 Mask | 구현 |
| `tests/test_metadata.py` | Metadata 테스트 | 통과 (GPU 포함) |
| `tests/test_reference_graph.py` | 참조 그래프 테스트 | 더미(GPU 포함)와 실제 JSON 통과 |
| `tests/test_attention_inputs.py` | Attention 입력 테스트 | 더미 Feature로 통과 (GPU 포함) |
| `docs/` | 입력 형식 확인, 실제 참조 사례, 논문 비교 | |

Attention 모듈은 구조를 공동 설계에서 정한 뒤 추가한다.

## 사용법

```python
from modules.metadata import load_metadata, check_features
from modules.reference_graph import build_reference_graph

meta = load_metadata("codec_metadata.pt", device="cuda")   # .json 도 가능
check_features(meta, codec_features, codec_valid_mask)     # 프레임 수와 장치 확인
A = build_reference_graph(meta)                            # A[i, j] = True: i가 j를 참조
```

## 테스트

Python 3.12, torch 2.15.0에서 확인했다. `temporal_attention` 폴더에서 실행한다.

```bash
python -m tests.test_metadata
python -m tests.test_reference_graph
python -m tests.test_reference_graph ../data/share_metadata_224   # 실제 HM 결과
python -m tests.test_attention_inputs ../data/share_metadata_224/codec_metadata.json
```

`data/`는 Git에서 제외된다. 폴더에 `codec_metadata.pt`와 `block_refs.npz`가 있으면 JSON과 같은지도 비교한다. `block_refs.npz`를 읽을 때만 numpy가 필요하다.

## 참조 그래프를 토큰 Attention에 쓰는 방식

참조 그래프는 프레임 단위이고 Attention은 토큰 단위다. 프레임 i가 j를 참조하면 i의 모든 토큰이 j의 모든 유효 토큰과 연결된다고 본다.

| 방식 | 내용 | 상태 |
|---|---|---|
| Hard Mask | 자기 프레임과 참조한 프레임의 토큰만 본다 | `token_attention_mask`로 구현 |
| Soft Bias | 모든 토큰을 보되 참조한 프레임에 학습 가능한 점수를 더한다 | 미구현 |

Pilot 영상에서 I-frame의 Motion 토큰을 빼면 유효 토큰은 2,352개다. Hard Mask에서는 전체 토큰 쌍의 1.1%만 서로 볼 수 있다. 어느 방식을 쓸지는 공동 설계에서 정한다.

## 주의

- Metadata 형식은 `codec_encoder/docs/METADATA_FORMAT.md`를 따른다.
- POC는 GOP마다 0부터 다시 시작한다. 프레임은 `frame_id` 또는 `(gop_id, poc)`로 찾는다.
- `reference_edges`의 번호는 행 번호다. 프레임을 골라 쓸 때는 `select_frames`로 잘라야 번호가 함께 바뀐다.
- 그래프에는 자기 자신을 가리키는 연결이 없다. I-frame 행은 모두 False이므로 Attention Mask로 쓸 때 자기 프레임을 추가한다.
- edge는 한 블록이라도 실제로 참조하면 1이다. 이 기준은 팀 확인이 필요하다.
