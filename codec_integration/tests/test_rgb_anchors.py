import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

root = Path.home() / "beyond"
ckpt = root / "checkpoints/Qwen3-VL-2B-Instruct"
video = root / "data/MotionBench/MotionBench/self-collected/xd9PcJ52osNgWGHa.mp4"
device = "cuda:0"


@torch.inference_mode()
def main():
    processor = AutoProcessor.from_pretrained(ckpt, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        ckpt, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device).eval()

    print("\n===== RGB ANCHOR CHECK =====")
    image = Image.open("samples/anchor_frame_000.png").convert("RGB")
    frame = torch.from_numpy(np.array(image)).permute(2, 0, 1)
    img = processor.image_processor(images=image, return_tensors="pt")
    vid = processor.video_processor(
        videos=[torch.stack([frame, frame])],
        do_sample_frames=False, return_tensors="pt",
    )
    ip, ig = img["pixel_values"], img["image_grid_thw"]
    vp, vg = vid["pixel_values_videos"], vid["video_grid_thw"]
    assert torch.equal(ig, vg) and torch.equal(ip, vp)
    a, da = model.get_image_features(ip.to(device), ig.to(device))
    b, db = model.get_video_features(vp.to(device), vg.to(device))
    assert len(a) == len(b) == 1 and torch.equal(a[0], b[0])
    assert len(da) == len(db) == 3
    assert all(torch.equal(x, y) for x, y in zip(da, db))
    print("Single RGB:", list(a[0].shape), "| Grid:", ig.tolist())
    print("Image vs duplicated video: pixels, features, DeepStack exact PASS")
    del a, b, da, db

    ids = [0, 32, 64]
    meta = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "frame=best_effort_timestamp_time,pict_type",
        "-of", "json", str(video),
    ]))["frames"]
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v:0",
        "-vf", r"select=eq(n\,0)+eq(n\,32)+eq(n\,64)",
        "-fps_mode", "passthrough", "-frames:v", "3",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(3, 1080, 1920, 3)
    for i in ids:
        print(f"Frame {i}: {meta[i]['best_effort_timestamp_time']}s "
              f"source_type={meta[i]['pict_type']}")
    print("Saved PNG matches source frame 0:",
          np.array_equal(np.asarray(image), frames[0]))

    batch = processor.image_processor(
        images=[Image.fromarray(f) for f in frames], return_tensors="pt"
    )
    grid = batch["image_grid_thw"]
    pixels = batch["pixel_values"].to(device)
    gpu_grid = grid.to(device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    groups, deep = model.get_image_features(pixels, gpu_grid)
    rgb = torch.cat(groups, dim=0)
    torch.cuda.synchronize(device)

    merge = model.config.vision_config.spatial_merge_size
    expected = (grid.prod(-1) // merge**2).tolist()
    assert [len(g) for g in groups] == expected
    assert tuple(rgb.shape) == (sum(expected), 2048)
    assert len(deep) == 3 and all(d.shape == rgb.shape for d in deep)
    assert torch.isfinite(rgb).all() and all(torch.isfinite(d).all() for d in deep)
    print("Grid:", grid.tolist(), "| Tokens per frame:", expected)
    print("RGB:", list(rgb.shape), rgb.dtype)
    print("DeepStack:", [list(d.shape) for d in deep])
    print("Peak allocated GiB:", round(torch.cuda.max_memory_allocated(device)/2**30, 3))
    print("RGB Anchor Test: PASS")


if __name__ == "__main__":
    main()
