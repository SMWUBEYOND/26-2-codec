import time
from functools import partial
from statistics import median
from unittest.mock import patch
import torch

from tests.test_position_ids import model, inputs_embeds, pos, cut, n, device
from modules.codec_generation import generate_with_positions

class TokenClock:
    def __init__(self):
        self.calls = 0
        self.first = None

    def put(self, value):
        self.calls += 1
        # 첫 호출은 입력 프롬프트, 두 번째부터 생성 토큰
        if self.calls == 2:
            self.first = time.perf_counter()
            assert value.numel() == 1 and value.device.type == "cpu"

    def end(self):
        pass

@torch.inference_mode()
def measure(x, mask, p):
    clock = TokenClock()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    calls = 0

    def before(module, args):
        nonlocal calls
        calls += 1
        if calls == 1:
            events[0].record()

    def after(module, args, output):
        if calls == 1:
            events[1].record()

    h1 = model.register_forward_pre_hook(before)
    h2 = model.register_forward_hook(after)
    try:
        # 이번 실행에만 토큰 전달 시점을 기록하는 streamer 연결
        generate = partial(model.generate, streamer=clock)
        with patch.object(model, "generate", new=generate):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            out = generate_with_positions(model, x, mask, p, max_new_tokens=4)
            torch.cuda.synchronize(device)
            end = time.perf_counter()
    finally:
        h1.remove()
        h2.remove()

    assert calls == 4 and clock.calls == 5 and clock.first is not None
    assert tuple(out.shape) == (1, 4)
    return (events[0].elapsed_time(events[1]),
            (clock.first - start) * 1000, (end - start) * 1000)

@torch.inference_mode()
def main():
    print("\n===== PREFILL / TTFT CHECK =====")
    print("M | valid | L | Prefill_GPU_ms | TTFT_CPU_ms | total_ms")
    for m in (0, 8, 32, 64, 128, 2392):
        valid = max(0, m - 4)
        x = torch.cat([inputs_embeds[:, :cut+valid],
                       inputs_embeds[:, cut+n:]], dim=1)
        p = torch.cat([pos[:, :, :cut+valid],
                       pos[:, :, cut+n:] - (n-valid)], dim=2)
        mask = torch.ones(x.shape[:2], dtype=torch.long, device=device)
        assert x.shape[1] == 2055 + valid
        assert p.shape == (3, 1, x.shape[1])

        measure(x, mask, p)
        runs = [measure(x, mask, p) for _ in range(3)]
        values = [median(col) for col in zip(*runs)]
        print(f"{m} | {valid} | {x.shape[1]} | "
              + " | ".join(f"{v:.1f}" for v in values))
    print("Prefill / TTFT Benchmark: DONE")

if __name__ == "__main__":
    main()
