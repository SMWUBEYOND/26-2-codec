"""HEVC 입력 규격 확인 스크립트 (체크리스트 3번)

확인하는 것
1. OneVision-Encoder의 cv_reader가 HEVC 파일에서 실제로 무엇을 반환하는지
   - 프레임 수, pict_type(I/P/B), motion_vector / residual 의 shape·dtype
   - B 프레임에서 L1(뒤쪽 참조) MV 채널이 실제로 채워지는지
2. 비트스트림 NAL 헤더에서 TemporalId 를 읽을 수 있는지 (cv_reader 출력에는 없음)

사용법 (실습실 Linux PC):
    python check_hevc_inputs.py test.mp4 test.hevc
    - test.mp4  : cv_reader 입력
    - test.hevc : 같은 영상의 Annex-B 원시 스트림 (TemporalId 파싱용)
결과는 화면에 출력되고, 같은 내용이 report.json 으로 저장된다.
"""
import json
import sys

import numpy as np


# ---------------------------------------------------------------------------
# 1) NAL 헤더에서 TemporalId 읽기
#    H.265 nal_unit_header (2바이트):
#      forbidden_zero_bit(1) | nal_unit_type(6) | nuh_layer_id(6) | nuh_temporal_id_plus1(3)
#    VCL NAL(type 0~31) 중 first_slice_segment_in_pic_flag == 1 인 것이 픽처의 시작.
# ---------------------------------------------------------------------------
NAL_NAMES = {
    0: "TRAIL_N", 1: "TRAIL_R", 2: "TSA_N", 3: "TSA_R", 4: "STSA_N", 5: "STSA_R",
    6: "RADL_N", 7: "RADL_R", 8: "RASL_N", 9: "RASL_R",
    16: "BLA_W_LP", 17: "BLA_W_RADL", 18: "BLA_N_LP", 19: "IDR_W_RADL",
    20: "IDR_N_LP", 21: "CRA_NUT",
    32: "VPS", 33: "SPS", 34: "PPS", 35: "AUD", 39: "SEI_PREFIX", 40: "SEI_SUFFIX",
}


def iter_nal_units(data: bytes):
    """Annex-B 바이트열에서 NAL 유닛 시작 위치(시작 코드 다음)를 순서대로 돌려준다."""
    i, n = 0, len(data)
    starts = []
    while i < n - 3:
        if data[i] == 0 and data[i + 1] == 0 and data[i + 2] == 1:
            starts.append(i + 3)
            i += 3
        else:
            i += 1
    for k, s in enumerate(starts):
        e = starts[k + 1] - 3 if k + 1 < len(starts) else n
        yield data[s:e]


def parse_pictures(hevc_path: str):
    data = open(hevc_path, "rb").read()
    pictures = []
    nal_counts = {}
    for nal in iter_nal_units(data):
        if len(nal) < 3:
            continue
        nal_type = (nal[0] >> 1) & 0x3F
        layer_id = ((nal[0] & 0x01) << 5) | (nal[1] >> 3)
        tid = (nal[1] & 0x07) - 1
        name = NAL_NAMES.get(nal_type, f"type{nal_type}")
        nal_counts[name] = nal_counts.get(name, 0) + 1
        if nal_type <= 31:  # VCL
            first_slice_in_pic = (nal[2] >> 7) & 1
            if first_slice_in_pic:
                pictures.append({"decode_idx": len(pictures), "nal_type": name,
                                 "temporal_id": tid, "layer_id": layer_id})
    return pictures, nal_counts


# ---------------------------------------------------------------------------
# 2) cv_reader 출력 확인
# ---------------------------------------------------------------------------
def inspect_cv_reader(mp4_path: str):
    import cv_reader  # OneVision-Encoder/llava_next/Compressed_Video_Reader 설치 필요

    frames = cv_reader.read_video(video_path=mp4_path, with_residual=True)
    rows = []
    for f in frames:
        mv = np.asarray(f["motion_vector"])
        row = {
            "frame_idx": f.get("frame_idx"),
            "pict_type": f.get("pict_type"),
            "codec": f.get("codec_name"),
            "mv_shape": list(mv.shape),
            "mv_dtype": str(mv.dtype),
        }
        if mv.ndim == 3 and mv.shape[-1] == 4:
            l0 = np.any(mv[..., 0:2] != 0, axis=-1)
            l1 = np.any(mv[..., 2:4] != 0, axis=-1)
            row["L0_nonzero_ratio"] = round(float(l0.mean()), 4)
            row["L1_nonzero_ratio"] = round(float(l1.mean()), 4)
            row["mv_min"] = int(mv.min())
            row["mv_max"] = int(mv.max())
        if "residual" in f:
            res = np.asarray(f["residual"])
            row["residual_shape"] = list(res.shape)
            row["residual_dtype"] = str(res.dtype)
            row["residual_mean"] = round(float(res.mean()), 2)
            # 패치된 디코더는 "128 + 잔차"를 쓴다 → P/B 프레임은 128 근처 값이 대부분이어야 함
            near = np.abs(res.astype(np.int16) - 128) <= 2
            row["residual_share_near_128"] = round(float(near.mean()), 4)
            row["residual_share_clipped"] = round(float(((res == 0) | (res == 255)).mean()), 4)
            if len(rows) < 8:  # 앞쪽 몇 프레임은 그림으로 저장해 눈으로 확인
                try:
                    from PIL import Image
                    Image.fromarray(res.astype(np.uint8)).save(
                        f"debug_residual_{len(rows):03d}_{f.get('pict_type')}.png")
                except Exception as e:  # PIL이 없으면 건너뜀
                    row["debug_png_error"] = str(e)
        rows.append(row)
    return rows


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    mp4_path, hevc_path = sys.argv[1], sys.argv[2]

    pictures, nal_counts = parse_pictures(hevc_path)
    print(f"[NAL] 픽처 수(디코딩 순서): {len(pictures)}")
    print(f"[NAL] NAL 유형별 개수: {nal_counts}")
    tids = sorted({p['temporal_id'] for p in pictures})
    print(f"[NAL] 등장한 TemporalId: {tids}")
    for p in pictures[:20]:
        print("   ", p)

    rows = inspect_cv_reader(mp4_path)
    print(f"\n[cv_reader] 반환 프레임 수: {len(rows)}")
    types = {}
    for r in rows:
        types[r["pict_type"]] = types.get(r["pict_type"], 0) + 1
    print(f"[cv_reader] pict_type 개수: {types}")
    for r in rows[:20]:
        print("   ", r)

    # 판정에 쓰는 요약
    b_rows = [r for r in rows if r["pict_type"] == "B" and "L1_nonzero_ratio" in r]
    p_rows = [r for r in rows if r["pict_type"] == "P" and "L1_nonzero_ratio" in r]
    summary = {
        "nal_pictures": len(pictures),
        "cv_reader_frames": len(rows),
        "temporal_ids": tids,
        "pict_types": types,
        "B_frames_with_L1_mv": sum(r["L1_nonzero_ratio"] > 0 for r in b_rows),
        "B_frames_total": len(b_rows),
        "P_frames_with_L1_mv": sum(r["L1_nonzero_ratio"] > 0 for r in p_rows),
        "mv_shape_example": rows[0]["mv_shape"] if rows else None,
        "residual_shape_example": rows[0].get("residual_shape") if rows else None,
    }
    print("\n[요약]", json.dumps(summary, ensure_ascii=False, indent=2))

    json.dump({"summary": summary, "nal_pictures": pictures, "frames": rows},
              open("report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nreport.json 저장 완료")


if __name__ == "__main__":
    main()
