"""HM·cv_reader 환경 확인 (Docker 이미지 beyond-codec 안에서 실행, 1분 안팎)

    python check_codec_env.py <작업 폴더>

A. x265 재현: 2026-12-16 Kaggle 과 같은 영상으로 cv_reader 결과가 같은지 (docs/X265_CVREADER_LOG.md 6, 7절)
B. HM 시험: HM 공식 GOP 8 설정으로 짧은 합성 영상을 인코딩하고
   HM 디코더 로그 / NAL 헤더 / cv_reader 결과를 프레임마다 비교
C. MV 정답 비교: 프레임당 정확히 (1.25, 0.5) 화소 움직이는 영상 → 1/4 화소 MV = (5, 2) × 참조 거리
"""
import json
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from cv_reader import api

from check_hevc_inputs import parse_pictures

HM_CFG = "/opt/hm/cfg/misc/encoder_randomaccess_main_GOP8.cfg"
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), str(detail)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def run(cmd, log=None):
    p = subprocess.run([str(c) for c in cmd], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    if log:
        Path(log).write_text(p.stdout)
    if p.returncode:
        sys.exit(f"명령 실패({p.returncode}): {cmd[0]}\n{p.stdout[-3000:]}")
    return p.stdout


def read(path, skip=("residual",)):
    """cv_reader 결과를 표시 순서 list 로. skip 의 키는 버린다 (RGB residual 은 쓰지 않는 값)."""
    out = []
    api.read_video_cb(str(path), lambda f: out.append({k: (np.array(v) if isinstance(v, np.ndarray) else v)
                                                       for k, v in f.items() if k not in skip}) and None, 0)
    return out


def by_type(frames, t):
    return [f for f in frames if f["pict_type"] == t]


def qpel_ok(frames):
    return all(np.array_equal(f["motion_vector_qpel"] >> 2, f["motion_vector"]) for f in frames)


def x265_check(w):
    src = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=448x256:rate=30",
           "-t", "4", "-pix_fmt", "yuv420p", "-c:v", "libx265", "-x265-params"]
    run(src + ["keyint=32:bframes=7:b-pyramid=1:temporal-layers=1:log-level=none", w / "tl.mp4"])
    run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", w / "tl.mp4", "-c:v", "copy",
         "-bsf:v", "hevc_mp4toannexb", w / "tl.hevc"])
    fr = read(w / "tl.mp4")
    types = Counter(f["pict_type"] for f in fr)
    pics, _ = parse_pictures(str(w / "tl.hevc"))
    check("A 프레임 수·I/P/B = 120, 4/28/88", len(fr) == 120 and types == {"I": 4, "P": 28, "B": 88}, dict(types))
    tid = Counter(p["temporal_id"] for p in pics)
    check("A TemporalId 0:64, 1:56", tid == {0: 64, 1: 56}, dict(tid))
    check("A I-frame MV 없음", all((f["ref_idx"] == -1).all() and not f["motion_vector"].any() for f in by_type(fr, "I")))
    check("A P-frame L1 없음", all((f["ref_idx"][..., 1] == -1).all() for f in by_type(fr, "P")))
    nb = sum((f["ref_idx"][..., 1] >= 0).any() for f in by_type(fr, "B"))
    check("A B-frame L1 있음 88/88", nb == 88, nb)
    share = [float((f["residual_y"] == 128).mean()) for f in fr[:12] if f["pict_type"] != "I"]
    check("A P/B residual 128 비율 0.87~0.99", min(share) >= .865 and max(share) <= .995,
          f"{min(share):.3f}~{max(share):.3f}")
    check("A 정수 MV = 1/4 화소 MV >> 2", qpel_ok(fr))


def hm_encode(w, name, yuv, width, height, n):
    out = run(["TAppEncoder", "-c", HM_CFG, "-i", yuv, "-b", w / f"{name}.bin", "-o", "/dev/null",
               f"--SourceWidth={width}", f"--SourceHeight={height}", "--FrameRate=25",
               f"--FramesToBeEncoded={n}", "--QP=27", "--IntraPeriod=32",
               "--SEIDecodedPictureHash=1", "--Level=4.1"], w / f"{name}_enc.log")
    dec = run(["TAppDecoder", "-b", w / f"{name}.bin", "-o", "/dev/null"], w / f"{name}_dec.log")
    return out, dec


def parse_dec(log):
    """HM 디코더 로그: 디코딩 순서대로 POC, TId, slice, QP, L0/L1 참조 POC"""
    rows = []
    for m in re.finditer(r"POC\s+(-?\d+) TId:\s*(\d+) \( ([IPB])-SLICE, QP\s*(-?\d+) \)(.*)", log):
        refs = [[int(x) for x in g.split()] for g in re.findall(r"\[L[01] ([^\]]*)\]", m[5])]
        rows.append(dict(poc=int(m[1]), tid=int(m[2]), type=m[3], qp=int(m[4]), refs=refs))
    return rows


def hm_check(w, name, dec, n):
    rows = parse_dec(dec)
    pics, nal = parse_pictures(str(w / f"{name}.bin"))
    fr = read(w / f"{name}.bin")
    check(f"{name} 프레임 수 {n} (디코더/NAL/cv_reader)", len(rows) == len(pics) == len(fr) == n,
          (len(rows), len(pics), len(fr)))
    check(f"{name} 복원 화면 해시 오류 없음", "ERROR" not in dec and dec.count("(OK)") == n, dec.count("(OK)"))
    check(f"{name} TemporalId NAL = 디코더", [p["temporal_id"] for p in pics] == [r["tid"] for r in rows],
          dict(sorted(Counter(r["tid"] for r in rows).items())))
    d = {r["poc"]: r for r in rows}
    check(f"{name} cv_reader POC = 표시 순서", [f["poc"] for f in fr] == sorted(d))
    check(f"{name} 프레임 유형 일치", all(f["pict_type"] == d[f["poc"]]["type"] for f in fr),
          dict(Counter(f["pict_type"] for f in fr)))
    bad = 0
    for f in fr:
        for li in range(2):
            v = f["ref_idx"][..., li] >= 0
            if not v.any():
                continue
            lst = np.array(d[f["poc"]]["refs"][li])
            bad += int((lst[f["ref_idx"][..., li][v]] != f["ref_poc"][..., li][v]).sum())
    check(f"{name} 블록 참조 POC = 디코더 참조 목록", bad == 0, f"불일치 {bad}")
    check(f"{name} I-frame MV 없음", all((f["ref_idx"] == -1).all() for f in by_type(fr, "I")))
    check(f"{name} 정수 MV = 1/4 화소 MV >> 2", qpel_ok(fr))
    print("   QP(TemporalId별):", {t: sorted({r["qp"] for r in rows if r["tid"] == t and r["type"] != "I"})
                                  for t in sorted({r["tid"] for r in rows})},
          "I:", sorted({r["qp"] for r in rows if r["type"] == "I"}), "| NAL:", nal)
    return fr


def make_pan(path, width, height, n):
    """4배 해상도의 부드러운 무늬를 프레임당 (5, 2) 표본씩 옮겨 읽는다 = 원본에서 (1.25, 0.5) 화소"""
    rng = np.random.default_rng(0)
    big = cv2.GaussianBlur(rng.normal(size=(height * 4 + 2 * n, width * 4 + 5 * n)).astype(np.float32), (0, 0), 10)
    big = np.clip(128 + big / big.std() * 40, 16, 235)
    with open(path, "wb") as f:
        for t in range(n):
            y = big[2 * t: 2 * t + height * 4: 4, 5 * t: 5 * t + width * 4: 4]
            f.write(np.round(y).astype(np.uint8).tobytes())
            f.write(bytes([128]) * (width * height // 2))


def main():
    w = Path(sys.argv[1])
    w.mkdir(parents=True, exist_ok=True)
    x265_check(w)

    run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=224x224:rate=25",
         "-frames:v", "65", "-pix_fmt", "yuv420p", "-f", "rawvideo", w / "ts.yuv"])
    make_pan(w / "pan.yuv", 224, 224, 17)
    with ThreadPoolExecutor(2) as ex:  # HM 은 단일 스레드라 두 영상을 동시에 인코딩한다
        jobs = [ex.submit(hm_encode, w, name, w / f"{name}.yuv", 224, 224, n) for name, n in (("ts", 65), ("pan", 17))]
        (_, ts_dec), (_, pan_dec) = [j.result() for j in jobs]
    hm_check(w, "ts", ts_dec, 65)
    fr = hm_check(w, "pan", pan_dec, 17)
    hit = tot = 0
    for f in fr:
        for li in range(2):
            v = f["ref_idx"][..., li] >= 0
            dist = f["poc"] - f["ref_poc"][..., li][v]
            mv = f["motion_vector_qpel"][..., 2 * li: 2 * li + 2][v]
            hit += int(((mv[:, 0] == 5 * dist) & (mv[:, 1] == 2 * dist)).sum())
            tot += int(v.sum())
    check("C 1/4 화소 MV가 정답과 일치 (95% 이상)", tot and hit / tot >= .95, f"{hit}/{tot} = {hit / max(tot, 1):.4f}")

    ok = sum(r[1] for r in results)
    print(f"\n{ok}/{len(results)} PASS")
    (w / "env_report.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.exit(ok != len(results))


if __name__ == "__main__":
    main()
