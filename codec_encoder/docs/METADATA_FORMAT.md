# Codec Metadata 형식 v1.0

공통 Interface 명세서 v1.0의 4.1을 따른다. 모든 배열은 **Display Order**(화면 순서)이고 행 번호 = `frame_id`다.

## 파일

| 파일 | 내용 | 쓰는 곳 |
|---|---|---|
| `codec_metadata.pt` | 아래 Tensor 묶음 (dict, CPU) | Reference Graph, Attention 입력 |
| `codec_metadata.json` | 프레임별 원본 정보와 L0/L1 참조 목록 | 확인, 원본 보존 |
| `block_refs.npz` | 4×4 블록별 L0/L1 참조 | 블록 단위 분석 |

## `codec_metadata.pt`

| 이름 | Shape | dtype | 뜻 |
|---|---|---|---|
| `frame_ids` | [F] | int64 | 영상 내 고유 번호 0~F-1 |
| `poc` | [F] | int64 | HEVC POC. **GOP마다 0부터 다시 시작** |
| `timestamps` | [F] | float32 | 원본 영상의 표시 시각(초) |
| `temporal_ids` | [F] | int64 | bitstream의 실제 NAL TemporalId 0~3 |
| `frame_types` | [F] | int64 | I=0, P=1, B=2 (padding=-1) |
| `gop_ids` | [F] | int64 | I-frame부터 다음 I-frame 직전까지 한 GOP |
| `frame_valid_mask` | [F] | bool | 모두 True |
| `reference_edges` | [2, E] | int64 | 0행 current, 1행 reference. 행 번호(= frame_id) |
| `reference_valid_mask` | [E] | bool | 모두 True |
| `qp`, `decode_order` | [F] | int64 | 프레임 QP, 디코딩 순서 |
| `is_reference` | [F] | bool | 다른 프레임의 블록이 실제로 참조했는지 |
| `reference_block_ratio` | [E] | float32 | current의 4×4 블록 중 그 reference를 쓴 비율. 참고용이며 `reference_weights`로 확정한 값이 아님 |

```python
import torch
m = torch.load("codec_metadata.pt", weights_only=True)
F = len(m["frame_ids"])
A = torch.zeros(F, F, dtype=torch.bool)      # A[i, j] = 1: i가 j를 참조
i, j = m["reference_edges"][:, m["reference_valid_mask"]]
A[i, j] = True
```

## `codec_metadata.json`

위쪽: `video_id`, `num_frames`, `width`, `height`, `fps`, `i_frame_ids`, `encode` 등.
`frames[k]`: 위 프레임 정보와 `nal_type`, 그리고 `references`.

```json
"references": {
  "L0": [{"ref_idx": 0, "ref_poc": 0, "ref_frame_id": 32, "used_blocks": 3136},
         {"ref_idx": 1, "ref_poc": 2, "ref_frame_id": 34, "used_blocks": 0}],
  "L1": [{"ref_idx": 0, "ref_poc": 2, "ref_frame_id": 34, "used_blocks": 2944},
         {"ref_idx": 1, "ref_poc": 4, "ref_frame_id": 36, "used_blocks": 0}]
}
```

위는 Pilot 샘플의 33번 프레임이다. `references`는 HM의 참조 **목록** 전체다. `used_blocks`가 0이면 목록에만 있고 실제로 쓴 블록이 없다.

## `block_refs.npz`

`ref_idx`(int8), `ref_poc`(int32), `ref_frame_id`(int32), 모두 `[F, H/4, W/4, 2]`, 마지막 축은 L0, L1.
참조가 없으면(intra 블록, 한쪽 방향만 쓰는 블록) 셋 다 `-1`이다.

## 주의

1. **POC로 프레임을 찾지 않는다.** GOP마다 같은 POC가 반복된다. `frame_id`를 쓴다.
2. **유효성은 `ref_idx == -1`로 판단한다.** `ref_poc`는 인코딩 방식에 따라 음수가 정상 값일 수 있다.
3. **L1이 항상 미래는 아니다.** TemporalId 0인 B-frame은 L1도 과거를 참조한다. 방향은 `reference - current`의 부호로 본다.
4. **edge 기준은 "한 블록이라도 실제로 참조하면 1"이다.** 목록에만 있는 참조는 edge에 넣지 않았다. 이 기준은 팀 확인이 필요하다.
5. Self-loop는 넣지 않았다.
6. 참조 관계는 인코딩 결과라 해상도나 QP가 바뀌면 달라질 수 있다. 해상도가 정해지면 다시 만든다.
