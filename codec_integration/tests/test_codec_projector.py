import torch
from modules.codec_projector import CodecProjector

torch.manual_seed(42)
device = torch.device("cuda:0")
dtype = torch.bfloat16
model = CodecProjector().to(device=device, dtype=dtype)
print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

for m in [8, 32, 64, 128, 2392]:
    model.zero_grad(set_to_none=True)
    x = torch.randn(m, 512, device=device, dtype=dtype, requires_grad=True)
    mask = torch.ones(m, device=device, dtype=torch.bool)
    mask[:4] = False  # 테스트용: 첫 4개 토큰만 무효 처리

    projected = model(x)
    valid = projected[mask]

    assert projected.shape == (m, 2048)
    assert valid.shape == (m - 4, 2048)
    assert projected.dtype == dtype and projected.device == device
    assert torch.isfinite(projected).all().item()

    valid.float().square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all().item()
    assert torch.count_nonzero(x.grad[~mask]).item() == 0
    assert torch.count_nonzero(x.grad[mask]).item() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all().item()
               for p in model.parameters())

    print(f"M={m}: projected={list(projected.shape)}, "
          f"valid={list(valid.shape)}, dtype={projected.dtype}, "
          "mask/gradient=PASS")

print("Codec Projector Test: PASS")
