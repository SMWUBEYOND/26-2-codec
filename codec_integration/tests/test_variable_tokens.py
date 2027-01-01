from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from modules.codec_projector import CodecProjector

torch.manual_seed(42)
device = "cuda:0"
dtype = torch.bfloat16
ckpt = Path.home() / "beyond/checkpoints/Qwen3-VL-2B-Instruct"
processor = AutoProcessor.from_pretrained(ckpt, local_files_only=True)
model = Qwen3VLForConditionalGeneration.from_pretrained(
    ckpt, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
).to(device).eval()
projector = CodecProjector().to(device=device, dtype=dtype).eval()

image = Image.open("samples/anchor_frame_000.png").convert("RGB")
messages = [{"role": "user", "content": [
    {"type": "image"},
    {"type": "text", "text": "Describe the scene briefly."}
]}]
prompt = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
batch = processor(text=[prompt], images=[image], return_tensors="pt")
ids = batch["input_ids"].to(device)
embed = model.get_input_embeddings()

with torch.inference_mode():
    groups, _ = model.get_image_features(
        batch["pixel_values"].to(device),
        batch["image_grid_thw"].to(device)
    )
    rgb = groups[0]
    k = len(rgb)
    image_id = model.config.image_token_id
    assert (ids == image_id).sum().item() == k

    # 기존 이미지 블록의 종료 토큰 바로 뒤에 Codec 자리 추가
    end = (ids[0] == model.config.vision_end_token_id).nonzero().flatten()
    assert end.numel() == 1
    cut = end.item() + 1
    original = embed(ids)
    print("RGB tokens:", k, "Original sequence:", ids.shape[1])

    for m in [8, 32, 64, 128, 2392]:
        x = torch.randn(m, 512, device=device, dtype=dtype)
        valid = torch.ones(m, device=device, dtype=torch.bool)
        valid[:4] = False
        codec = projector(x)[valid]
        n = len(codec)

        slots = torch.full((1, n), -1, device=device, dtype=ids.dtype)
        layout = torch.cat([ids[:, :cut], slots, ids[:, cut:]], dim=1)
        rgb_mask = layout == image_id
        codec_mask = layout == -1
        assert rgb_mask.sum().item() == k
        assert codec_mask.sum().item() == n

        # -1은 임베딩 조회 전에 0으로 바꾸고 해당 자리를 Feature로 교체
        inputs_embeds = embed(layout.masked_fill(codec_mask, 0))
        inputs_embeds[rgb_mask] = rgb
        inputs_embeds[codec_mask] = codec
        length = ids.shape[1] + n
        attention_mask = torch.ones((1, length), device=device, dtype=torch.long)

        assert inputs_embeds.shape == (1, length, 2048)
        assert torch.equal(inputs_embeds[rgb_mask], rgb)
        assert torch.equal(inputs_embeds[codec_mask], codec)
        text_mask = ~(rgb_mask | codec_mask)
        assert torch.equal(inputs_embeds[text_mask], original[ids != image_id])

        print(f"M={m} | valid={n} | RGB={k} | L={length} | "
              f"embeds={list(inputs_embeds.shape)} | "
              f"mask={list(attention_mask.shape)} | layout=PASS")

        # 연결 확인용 임시 위치 ID. 최종 Codec-aware M-RoPE가 아님.
        if m in [8, 2392]:
            pos = torch.arange(length, device=device).view(1, 1, -1).expand(3, 1, -1)
            out = model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=pos,
                use_cache=False,
                logits_to_keep=1,
            )
            assert out.logits.shape == (1, 1, model.config.text_config.vocab_size)
            assert torch.isfinite(out.logits).all().item()
            print("  LLM forward:", list(out.logits.shape), "PASS")
            del out

print("Variable Token Test: PASS")
