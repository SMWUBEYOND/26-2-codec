import torch
from tests.test_variable_tokens import (
    model, batch, ids, cut, device, inputs_embeds, attention_mask, n
)

with torch.inference_mode():
    # Codec 삽입 전, 원본 RGB + 텍스트의 위치를 Qwen에서 계산
    base_pos, base_delta = model.model.get_rope_index(
        input_ids=ids,
        image_grid_thw=batch["image_grid_thw"].to(device),
        attention_mask=batch["attention_mask"].to(device),
    )

    # 이미지 종료 토큰 다음부터 Codec 위치를 임시로 1씩 증가
    start = base_pos[:, :, cut - 1:cut]
    offset = torch.arange(1, n + 1, device=device, dtype=base_pos.dtype)
    codec_pos = start + offset.view(1, 1, n)
    pos = torch.cat([
        base_pos[:, :, :cut],
        codec_pos,
        base_pos[:, :, cut:] + n,
    ], dim=2)

    length = inputs_embeds.shape[1]
    delta = pos.amax(dim=(0, 2)).view(-1, 1) + 1 - length
    next_pos = length + delta.item()

    assert pos.shape == (3, 1, length) and pos.dtype == torch.int64
    assert torch.equal(pos[:, :, :cut], base_pos[:, :, :cut])
    assert torch.equal(pos[:, :, cut+n:] - n, base_pos[:, :, cut:])
    assert torch.equal(delta, base_delta)
    assert next_pos == pos.max().item() + 1

    print("Base position shape:", list(base_pos.shape))
    print("New position shape:", list(pos.shape))
    print("Codec positions:", codec_pos[0, 0, 0].item(), "to",
          codec_pos[0, 0, -1].item())
    print("RGB positions preserved: True")
    print("Base / new rope_delta:", base_delta.item(), delta.item())
    print("Sequence length:", length, "Next position:", next_pos)

    out = model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        position_ids=pos,
        use_cache=False,
        logits_to_keep=1,
    )
    assert torch.isfinite(out.logits).all().item()
    print("LLM forward:", list(out.logits.shape))
    print("Position ID Test: PASS")
