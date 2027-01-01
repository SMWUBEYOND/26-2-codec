import torch
from tests.test_position_ids import model, base_pos, cut, device
from tests.test_variable_tokens import original, ids, rgb, projector
from modules.codec_generation import generate_with_positions

@torch.inference_mode()
def check(m):
    # 동일한 RGB 입력에 유효한 Dummy Codec 토큰만 추가
    x = torch.randn(m, 512, device=device, dtype=rgb.dtype)
    valid = torch.arange(m, device=device) >= 4
    codec = projector(x)[valid]
    n = len(codec)
    base = original.clone()
    base[ids == model.config.image_token_id] = rgb
    embeds = torch.cat([base[:, :cut], codec.unsqueeze(0), base[:, cut:]], dim=1)
    length = embeds.shape[1]
    attn = torch.ones((1, length), device=device, dtype=torch.long)

    offset = torch.arange(1, n + 1, device=device).view(1, 1, -1)
    pos = torch.cat([
        base_pos[:, :, :cut],
        base_pos[:, :, cut-1:cut] + offset,
        base_pos[:, :, cut:] + n,
    ], dim=2)
    next_pos = pos.max().item() + 1

    lengths, caches, positions = [], [], []
    encoder_calls = {"vision": 0, "projector": 0}

    def count(name):
        def hook(module, args):
            encoder_calls[name] += 1
        return hook

    def inspect(module, args, kwargs):
        current = kwargs["inputs_embeds"]
        cache = kwargs.get("past_key_values")
        cp = kwargs["cache_position"]
        p = kwargs["position_ids"]
        step = len(lengths)
        lengths.append(current.shape[1])
        caches.append(cache.get_seq_length() if cache is not None else 0)
        positions.append(p[0, 0, -1].item())
        if step == 0:
            assert torch.equal(current, embeds)
            assert torch.equal(p, pos)
            assert torch.equal(cp, torch.arange(length, device=device))
        else:
            assert current.shape == (1, 1, 2048)
            assert cp.numel() == 1 and cp.item() == length + step - 1
            assert p.shape == (3, 1, 1) and (p == next_pos + step - 1).all().item()

    hooks = [
        model.model.language_model.register_forward_pre_hook(inspect, with_kwargs=True),
        model.visual.register_forward_pre_hook(count("vision")),
        projector.register_forward_pre_hook(count("projector")),
    ]
    try:
        output = generate_with_positions(model, embeds, attn, pos, max_new_tokens=4)
    finally:
        for hook in hooks:
            hook.remove()

    assert output.shape == (1, 4)
    assert lengths == [length, 1, 1, 1]
    assert caches == [0, length, length + 1, length + 2]
    assert encoder_calls == {"vision": 0, "projector": 0}
    print(f"M={m} | valid={n} | lengths={lengths} | cache={caches} | "
          f"positions={positions} | re-encode={encoder_calls} | PASS")

print("===== CODEC CACHE CHECK =====")
for m in [8, 32, 64, 128, 2392]:
    check(m)
print("Codec Cache Test: PASS")
