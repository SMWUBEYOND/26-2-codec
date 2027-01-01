import torch

from tests.test_position_ids import (
    model, batch, device, inputs_embeds, pos, base_pos, cut, n,
)
from tests.test_variable_tokens import ids, original, rgb
from modules.codec_generation import generate_with_positions


@torch.inference_mode()
def main():
    print("\n===== DEEPSTACK CHECK =====")

    groups, deep = model.get_image_features(
        batch["pixel_values"].to(device),
        batch["image_grid_thw"].to(device),
    )
    assert torch.equal(groups[0], rgb)
    assert len(deep) == 3
    assert all(d.shape == rgb.shape for d in deep)

    rgb_mask = ids == model.config.image_token_id
    base = original.clone()
    base[rgb_mask] = rgb

    # Codec이 삽입된 위치는 DeepStack 적용 대상에서 제외
    joint_mask = torch.cat([
        rgb_mask[:, :cut],
        rgb_mask.new_zeros((1, n)),
        rgb_mask[:, cut:],
    ], dim=1)
    assert not joint_mask[:, cut:cut+n].any()
    assert joint_mask.sum().item() == rgb.shape[0]
    print(f"RGB slots: {rgb.shape[0]} | Codec slots: {n} | Overlap: 0")

    def run(label, x, p, visual_mask, enabled):
        seen = []
        logits = []
        mask = torch.ones(x.shape[:2], device=device, dtype=torch.long)

        def inject(module, args, kwargs):
            cp = kwargs.get("cache_position")
            if cp is None:
                raise RuntimeError("Missing cache_position")
            if enabled and cp[0].item() == 0:
                kwargs["visual_pos_masks"] = visual_mask
                kwargs["deepstack_visual_embeds"] = deep
            features = kwargs.get("deepstack_visual_embeds")
            seen.append(0 if features is None else len(features))
            return args, kwargs

        def collect(module, args, output):
            logits.append(output.logits[:, -1, :].float().clone())

        h1 = model.language_model.register_forward_pre_hook(
            inject, with_kwargs=True
        )
        h2 = model.register_forward_hook(collect)
        try:
            out = generate_with_positions(
                model, x, mask, p, max_new_tokens=2
            )
        finally:
            h1.remove()
            h2.remove()

        assert seen == ([3, 0] if enabled else [0, 0]), seen
        assert len(logits) == 2 and tuple(out.shape) == (1, 2)
        scores = torch.cat(logits, dim=0)
        assert torch.isfinite(scores).all()
        state = "ON" if enabled else "OFF"
        print(f"{label} | DeepStack={state} | "
              f"Prefill/Decode={seen} | IDs={out.tolist()}")
        return scores

    for label, x, p, visual_mask in [
        ("RGB only", base, base_pos, rgb_mask),
        ("RGB + Codec", inputs_embeds, pos, joint_mask),
    ]:
        off = run(label, x, p, visual_mask, False)
        on = run(label, x, p, visual_mask, True)
        print("Max logits diff:", (on - off).abs().max().item())

    print("DeepStack Test: PASS")


if __name__ == "__main__":
    main()
