import time
from statistics import median
import torch

from tests.test_position_ids import (
    model, inputs_embeds, pos, cut, n, device,
)
from modules.codec_generation import generate_with_positions

GIB = 2**30

@torch.inference_mode()
def measure(x, mask, p):
    calls = 0
    first = None

    def mark_step(module, args):
        nonlocal calls, first
        calls += 1
        if calls == 2:
            torch.cuda.synchronize(device)
            first = time.perf_counter()

    hook = model.register_forward_pre_hook(mark_step)
    try:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        out = generate_with_positions(
            model, x, mask, p, max_new_tokens=4
        )
        torch.cuda.synchronize(device)
        end = time.perf_counter()
    finally:
        hook.remove()

    assert calls == 4 and first is not None
    assert tuple(out.shape) == (1, 4)
    return (
        (first - start) * 1000,
        (end - start) * 1000,
        torch.cuda.max_memory_allocated(device) / GIB,
    )

@torch.inference_mode()
def main():
    print("\n===== CODEC GENERATION BENCHMARK =====")
    print("RGB=2040 | 4 new tokens | warmup=1 | repeats=3")
    print("M | valid | L | TTFT_est_ms | total_ms | peak_alloc_GiB")

    for m in (0, 8, 32, 64, 128, 2392):
        valid = max(0, m - 4)
        assert valid <= n
        # 같은 더미 특징에서 필요한 토큰만 남기고
        # 뒤쪽 텍스트의 위치를 제거한 토큰 수만큼 되돌림
        x = torch.cat([
            inputs_embeds[:, :cut + valid],
            inputs_embeds[:, cut + n:],
        ], dim=1)
        p = torch.cat([
            pos[:, :, :cut + valid],
            pos[:, :, cut + n:] - (n - valid),
        ], dim=2)
        length = x.shape[1]
        mask = torch.ones((1, length), device=device, dtype=torch.long)
        assert length == 2055 + valid
        assert p.shape == (3, 1, length)

        measure(x, mask, p)  # 워밍업은 집계에서 제외
        runs = [measure(x, mask, p) for _ in range(3)]
        ttft = median(r[0] for r in runs)
        total = median(r[1] for r in runs)
        peak = max(r[2] for r in runs)
        print(f"{m} | {valid} | {length} | "
              f"{ttft:.1f} | {total:.1f} | {peak:.3f}")

    print("Codec Generation Benchmark: DONE")

if __name__ == "__main__":
    main()
