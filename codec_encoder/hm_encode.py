"""영상을 팀 공통 설정으로 HM 인코딩한다 (Docker 이미지 beyond-codec 안에서 실행).

    python hm_encode.py <영상> <출력 폴더> --size 224x224 [--frames N] [--mode segment] [--workers 8]

mode
  segment : 32프레임씩 따로 인코딩한 뒤 이어 붙인다 (GOP 사이 참조 없음, 병렬 가능)
  idr     : 한 번에 인코딩, I-frame 을 IDR 로 (DecodingRefreshType 2)
  open    : 한 번에 인코딩, HM 공식 기본값 (DecodingRefreshType 1, CRA)
출력: video.bin (Annex-B HEVC), enc_*.log, dec.log, encode_info.json
"""
import argparse
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_CFG = "/opt/hm/cfg/misc/encoder_randomaccess_main_GOP8.cfg"
TEAM_CFG = Path(__file__).with_name("hm_config.cfg")
INTRA_PERIOD = 32


def run(cmd):
    p = subprocess.run([str(c) for c in cmd], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    if p.returncode:
        raise RuntimeError(f"{cmd[0]} 실패({p.returncode})\n{p.stdout[-3000:]}")
    return p.stdout


def probe(video):
    s = json.loads(run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=width,height,avg_frame_rate,nb_read_frames", "-of", "json", video]))["streams"][0]
    a, b = map(int, s["avg_frame_rate"].split("/"))
    return dict(width=s["width"], height=s["height"], fps=a / b, frames=int(s["nb_read_frames"]))


def to_yuv(video, yuv, width, height, frames):
    """모든 프레임을 그대로 두고 크기만 바꾼다 (FPS 변환·샘플링 없음)."""
    run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", video, "-map", "0:v:0", "-fps_mode", "passthrough",
         "-vf", f"scale={width}:{height}:flags=bicubic", "-frames:v", frames, "-pix_fmt", "yuv420p",
         "-f", "rawvideo", yuv])
    got = Path(yuv).stat().st_size / (width * height * 3 // 2)
    if got != frames:
        raise RuntimeError(f"프레임 수가 다름: {got} != {frames}")


def encode_yuv(yuv, out, width, height, fps, frames, mode, workers=8):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    parts = ([(s, min(INTRA_PERIOD, frames - s)) for s in range(0, frames, INTRA_PERIOD)]
             if mode == "segment" else [(0, frames)])
    refresh = 1 if mode == "open" else 2

    def one(k):
        start, n = parts[k]
        t = time.time()
        log = run(["TAppEncoder", "-c", BASE_CFG, "-c", TEAM_CFG, f"--InputFile={yuv}",
                   f"--BitstreamFile={out}/part_{k:03d}.bin", "--ReconFile=/dev/null",
                   f"--SourceWidth={width}", f"--SourceHeight={height}", f"--FrameRate={round(fps)}",
                   f"--FrameSkip={start}", f"--FramesToBeEncoded={n}", f"--DecodingRefreshType={refresh}"])
        (out / f"enc_{k:03d}.log").write_text(log)
        return time.time() - t, log

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, range(len(parts))))
    wall = time.time() - t0
    with open(out / "video.bin", "wb") as f:
        for k in range(len(parts)):
            f.write((out / f"part_{k:03d}.bin").read_bytes())
            (out / f"part_{k:03d}.bin").unlink()
    dec = run(["TAppDecoder", "-b", out / "video.bin", "-o", "/dev/null"])
    (out / "dec.log").write_text(dec)
    if dec.count("(OK)") != frames or "ERROR" in dec:
        raise RuntimeError(f"복원 화면 해시 확인 실패: OK {dec.count('(OK)')} / {frames}")
    psnr = [float(x) for _, log in res for x in re.findall(r"\[Y ([\d.]+) dB", log)]
    size = (out / "video.bin").stat().st_size
    info = dict(mode=mode, width=width, height=height, fps=fps, frames=frames, parts=parts,
                cpu_seconds=round(sum(r[0] for r in res), 1), wall_seconds=round(wall, 1), workers=workers,
                bytes=size, kbps=round(size * 8 / (frames / fps) / 1000, 1),
                psnr_y=round(sum(psnr) / len(psnr), 2), decoded_hash_ok=frames)
    (out / "encode_info.json").write_text(json.dumps(info, indent=1))
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--size", required=True, help="예: 224x224")
    ap.add_argument("--frames", type=int, default=0, help="앞에서부터 N프레임 (0 = 전체)")
    ap.add_argument("--mode", choices=["segment", "idr", "open"], default="segment")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    src = probe(a.video)
    n = min(a.frames or src["frames"], src["frames"])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    yuv = Path(a.out) / "input.yuv"
    to_yuv(a.video, yuv, w, h, n)
    info = encode_yuv(yuv, a.out, w, h, src["fps"], n, a.mode, a.workers)
    yuv.unlink()
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
