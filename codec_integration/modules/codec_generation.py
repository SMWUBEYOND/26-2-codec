import torch

@torch.inference_mode()
def generate_with_positions(model, inputs_embeds, attention_mask, pos, max_new_tokens=2):
    # 초기 검증 범위: 단일 영상, padding 없음, greedy decoding
    length = inputs_embeds.shape[1]
    if inputs_embeds.shape[0] != 1 or pos.shape != (3, 1, length):
        raise ValueError("Expected batch size 1 and position_ids [3,1,L]")
    if attention_mask.shape != (1, length) or not attention_mask.all().item():
        raise ValueError("This test requires an unpadded sequence")

    delta = pos.max().item() + 1 - length

    def set_positions(module, args, kwargs):
        cp = kwargs["cache_position"]
        if cp[0].item() == 0:
            kwargs["position_ids"] = pos.index_select(2, cp)
        else:
            kwargs["position_ids"] = (cp + delta).view(1, 1, -1).expand(3, 1, -1)
        return args, kwargs

    hook = model.register_forward_pre_hook(set_positions, with_kwargs=True)
    try:
        return model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            do_sample=False,
            use_cache=True,
            min_new_tokens=max_new_tokens,
            max_new_tokens=max_new_tokens,
        )
    finally:
        hook.remove()
