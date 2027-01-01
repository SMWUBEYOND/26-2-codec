# Temporal Attention

Codec Token `[F, 8, 512]`과 Metadata를 받아 프레임 사이의 관계를 처리하는 모듈이다.

> **상태 (2027-01-01):** Metadata 전처리와 참조 그래프를 만들고, 더미 데이터와 Pilot 영상의 `codec_metadata.json`으로 확인했다. 실제 `codec_metadata.pt`, `block_refs.npz`, GPU에서는 아직 실행하지 않았다.

## 파일

| 파일 | 하는 일 | 상태 |
|---|---|---|
| `modules/metadata.py` | Metadata 읽기, 정렬, 검사, GOP 구분, Padding, 더미 생성 | 구현 |
| `modules/reference_graph.py` | 블록 참조를 프레임 단위로 집계, 참조 그래프 `[F, F]` 생성 | 구현 |
| `tests/test_metadata.py` | Metadata 테스트 | 통과 |
| `tests/test_reference_graph.py` | 참조 그래프 테스트 | 더미와 실제 JSON 통과 |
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
```

`data/`는 Git에서 제외된다. 폴더에 `codec_metadata.pt`와 `block_refs.npz`가 있으면 JSON과 같은지도 비교한다. `block_refs.npz`를 읽을 때만 numpy가 필요하다.

## 주의

- Metadata 형식은 `codec_encoder/docs/METADATA_FORMAT.md`를 따른다.
- POC는 GOP마다 0부터 다시 시작한다. 프레임은 `frame_id` 또는 `(gop_id, poc)`로 찾는다.
- `reference_edges`의 번호는 행 번호다. 프레임을 골라 쓸 때는 `select_frames`로 잘라야 번호가 함께 바뀐다.
- 그래프에는 자기 자신을 가리키는 연결이 없다. I-frame 행은 모두 False이므로 Attention Mask로 쓸 때 자기 프레임을 추가한다.
- edge는 한 블록이라도 실제로 참조하면 1이다. 이 기준은 팀 확인이 필요하다.
