# 입력 형식과 라이브러리 확인 (2027-01-01)

확인한 코드: `codec-encoder` 8d15814, `llm-integration` 23fbeb1.
공통 Interface 명세서 원문은 저장소에 없어, 두 모듈의 문서와 코드에 적힌 내용으로 확인했다. 실제 `codec_metadata.json`은 받아서 참조 687개와 프레임 수가 문서와 같은지 확인했다. `codec_metadata.pt`는 아직 받지 않았다.

## 1. Codec Encoder와 추출 코드

| 단계 | 코드 | 결과 |
|---|---|---|
| 인코딩 | `hm_encode.py` | 32프레임씩 따로 인코딩한 HEVC 파일 |
| Metadata 추출 | `extract_metadata.py` | `codec_metadata.pt`, `.json`, `block_refs.npz` |
| 검사 | `check_metadata.py` | Tensor 형식, 참조 관계, 번호 검사 |
| 토큰 생성 | `cope_delta_encoder.py` | 현재 `[B, 8, 2048]`. 가짜 입력으로 실행해 확인 |

실제 MV와 Residual을 인코더에 넣는 코드는 아직 없다.

## 2. Attention이 받을 입력

| 이름 | Shape | dtype | 현재 상태 |
|---|---|---|---|
| `codec_features` | [F, 8, 512] | bfloat16 | 미완성. 현재 출력은 2048차원 float32 |
| `codec_valid_mask` | [F, 8] | bool | 만드는 코드 없음 |
| `frame_ids`, `temporal_ids`, `frame_types`, `gop_ids` | [F] | int64 | 추출 코드 있음 |
| `timestamps` | [F] | float32 | 추출 코드 있음 |
| `frame_valid_mask` | [F] | bool | 추출 코드 있음 |
| `reference_edges` | [2, E] | int64 | 추출 코드 있음. 0행 current, 1행 reference |
| `reference_valid_mask` | [E] | bool | 추출 코드 있음 |
| `reference_block_ratio` | [E] | float32 | 추출 코드 있음. 참고용 |

- 토큰 0~3은 Motion, 4~7은 Residual이다.
- 출력은 유효한 토큰만 모은 `[M, 512]`이어야 한다. `CodecProjector`가 2차원 입력만 받는다.

## 3. 구현할 때 지킬 점

- 프레임은 `frame_id`로 찾는다. `poc`는 32프레임마다 0부터 다시 시작한다.
- `gop_ids`는 8프레임이 아니라 I-frame 간격(32프레임) 단위다.
- 영상을 자르거나 프레임을 골라 쓰면 `reference_edges`의 번호도 바꿔야 한다.
- I-frame은 참조가 없고 자기 자신을 가리키는 연결도 없다. 참조 관계만으로 Mask를 만들면 I-frame이 볼 대상이 없어 결과가 0이나 NaN이 된다. 자기 프레임 연결을 추가한다.

## 4. 팀 확인 필요

1. 서영: 512차원 출력과 `codec_valid_mask`를 언제, 어떤 파일로 주는지. `d=512`로 설정만 바꾸면 `[2, 8, 512]`가 나오지만, 가중치를 bfloat16으로 바꾸면 dtype 오류가 난다.
2. 서영·연서: I-frame의 Motion 토큰을 모두 제외하는지. I-frame에는 MV가 없다. 모두 제외하면 Pilot 영상의 유효 토큰은 2392 - 10×4 = 2352개다. 연서의 테스트는 첫 프레임의 4개만 제외해 2388개다.
3. 전체: `reference_edges` 기준. 현재는 한 블록이라도 참조하면 1이며, 서영의 문서에도 팀 확인이 필요하다고 적혀 있다.

## 5. 필요한 라이브러리

| 라이브러리 | 버전 | 용도 |
|---|---|---|
| Python | 3.12 | 팀 공통 |
| torch | 2.15.0 | `.pt` 읽기, Mask와 참조 그래프 생성, Attention |
| numpy | 1.26.4 (추출용 Docker 기준) | `block_refs.npz`를 볼 때만 필요 |

`json`은 Python에 들어 있다. HM, cv_reader, ffmpeg는 Metadata를 만들 때만 필요하다.
Graph 라이브러리는 필요 없다. 참조 그래프는 torch Tensor `[F, F]`로 만든다.
