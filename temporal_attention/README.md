# Temporal Attention

Codec Token `[F, 8, 512]`과 Metadata를 받아 프레임 사이의 관계를 처리하는 모듈이다.

> **상태 (2027-01-01):** 폴더 구조만 만들었다. 코드는 아직 없다.

## 파일

| 파일 | 하는 일 | 상태 |
|---|---|---|
| `modules/metadata.py` | `codec_metadata.pt` 읽기, 더미 데이터와 마스크 생성 | 미구현 |
| `modules/reference_graph.py` | 참조 그래프 `[F, F]` 생성, 토큰 단위로 확장 | 미구현 |
| `tests/test_metadata.py` | Metadata 테스트 | 미구현 |
| `tests/test_reference_graph.py` | 참조 그래프 테스트 | 미구현 |
| `docs/` | 논문 조사, 구조 후보 | 비어 있음 |

Attention 모듈은 구조를 공동 설계에서 정한 뒤 추가한다.

## 입력 형식

Metadata 형식은 `codec_encoder/docs/METADATA_FORMAT.md`를 따른다.
POC는 GOP마다 0부터 다시 시작하므로 프레임은 `frame_id`로 찾는다.
