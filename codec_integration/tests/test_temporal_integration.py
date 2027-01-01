import subprocess
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from tests.test_rgb_anchors import ckpt, video, device
from modules.codec_projector import CodecProjector
from modules.codec_generation import generate_with_positions

@torch.inference_mode()
def main():
    torch.manual_seed(42)
    dtype = torch.bfloat16
    processor = AutoProcessor.from_pretrained(ckpt, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        ckpt, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
    ).to(device).eval()

    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v:0",
        "-vf", r"select=eq(n\,0)+eq(n\,32)+eq(n\,64)",
        "-fps_mode", "passthrough", "-frames:v", "3",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-"
    ])
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(3, 1080, 1920, 3)
    images = [Image.fromarray(f) for f in frames]
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "image"}, {"type": "image"},
        {"type": "text", "text": "Describe the scene briefly."}
    ]}]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    batch = processor(text=[prompt], images=images, return_tensors="pt")
    ids = batch["input_ids"].to(device)
    grid = batch["image_grid_thw"].to(device)
    rgb, _ = model.get_image_features(batch["pixel_values"].to(device), grid)
    assert [len(g) for g in rgb] == [2040, 2040, 2040]

    base = model.get_input_embeddings()(ids)
    image_mask = ids == model.config.image_token_id
    assert image_mask.sum().item() == 6120
    base[image_mask] = torch.cat(rgb, dim=0)
    base_pos, _ = model.model.get_rope_index(
        input_ids=ids, image_grid_thw=grid,
        attention_mask=batch["attention_mask"].to(device)
    )
    cuts = ((ids[0] == model.config.vision_end_token_id)
            .nonzero().flatten() + 1).tolist()
    assert len(cuts) == 3

    # 65프레임 × 8개 슬롯. 첫 프레임의 MV 4개만 제외
    projector = CodecProjector().to(device=device, dtype=dtype).eval()
    dummy = torch.randn(65, 8, 512, device=device, dtype=dtype)
    codec = projector(dummy.reshape(-1, 512)).reshape(65, 8, 2048)
    blocks = [codec[:32].reshape(-1, 2048)[4:],
              codec[32:64].reshape(-1, 2048),
              codec[64:].reshape(-1, 2048)]
    assert [len(b) for b in blocks] == [252, 256, 8]

    # RGB 블록 뒤에 Codec 삽입. 기존 RGB의 상대 위치는 유지
    xs, ps, visual = [], [], []
    start = shift = 0
    for cut, block in zip(cuts, blocks):
        xs.append(base[:, start:cut])
        ps.append(base_pos[:, :, start:cut] + shift)
        visual.append(image_mask[:, start:cut])
        n = len(block)
        offset = torch.arange(1, n + 1, device=device).view(1, 1, -1)
        xs.append(block.unsqueeze(0))
        ps.append(base_pos[:, :, cut-1:cut] + shift + offset)
        visual.append(torch.ones((1, n), dtype=torch.bool, device=device))
        start, shift = cut, shift + n

    xs.append(base[:, start:])
    ps.append(base_pos[:, :, start:] + shift)
    visual.append(image_mask[:, start:])
    x = torch.cat(xs, dim=1)
    pos = torch.cat(ps, dim=2)
    mask = torch.ones(x.shape[:2], dtype=torch.long, device=device)
    length = x.shape[1]
    assert length == ids.shape[1] + 516
    assert pos.shape == (3, 1, length) and pos.dtype == torch.int64

    # 실제 임베딩을 프레임별로 다시 구성해 순서와 값 대조
    expected = []
    for i in range(65):
        if i in (0, 32, 64):
            expected.append(rgb[i // 32])
        expected.append(codec[i, 4:] if i == 0 else codec[i])
    ordered = x[torch.cat(visual, dim=1)]
    assert ordered.shape == (6636, 2048)
    assert torch.equal(ordered, torch.cat(expected, dim=0))

    print("===== TEMPORAL INTEGRATION =====")
    print("Visual embeddings:", list(ordered.shape), "| Order: PASS")
    print("inputs_embeds:", list(x.shape), "| position_ids:", list(pos.shape))
    print("attention_mask:", list(mask.shape))
    next_pos = pos.max().item() + 1
    seen = []

    def check_position(module, args, kwargs):
        actual = kwargs["position_ids"]
        if not seen:
            assert torch.equal(kwargs["inputs_embeds"], x)
            assert torch.equal(actual, pos)
        else:
            assert actual.shape == (3, 1, 1)
            assert (actual == next_pos).all()
        seen.append(actual.shape[-1])

    hook = model.language_model.register_forward_pre_hook(
        check_position, with_kwargs=True
    )
    try:
        out = generate_with_positions(model, x, mask, pos, max_new_tokens=2)
    finally:
        hook.remove()
    assert seen == [length, 1] and tuple(out.shape) == (1, 2)
    print("Prefill / Decode lengths:", seen)
    print("Generated IDs:", out.tolist())
    print("Temporal Integration: PASS")

if __name__ == "__main__":
    main()
