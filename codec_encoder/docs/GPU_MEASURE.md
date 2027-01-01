# RTX 3060 측정 방법

Docker, HM, cv_reader 없이 Pilot 신호(`signals.npz`)만으로 인코더의 BF16 동작, VRAM, 시간을 잰다.

**필요한 파일** (한 폴더에): `run_encoder.py`, `check_encoder.py`, `cope_delta_encoder.py`, `signals.npz`, `codec_metadata.pt`
**필요한 환경:** Python 3.12, CUDA용 torch와 torchvision, numpy. 다른 프로그램이 GPU를 쓰지 않는 상태에서 잰다.

```bash
nvidia-smi
python -c "import torch, torchvision; print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.is_bf16_supported(including_emulation=False))"

python run_encoder.py --signals signals.npz out_512 --dim 512 --device cuda --repeat 5 --train-frames 32 64 128 299
python run_encoder.py --signals signals.npz out_2048 --dim 2048 --device cuda --repeat 5 --train-frames 32 64 128 299

python check_encoder.py out_512 signals.npz .
python check_encoder.py out_2048 signals.npz .
```

`out_*/encoder_report.json`에서 볼 값:

| 항목 | 뜻 |
|---|---|
| `encoder_ms_per_frame` | 프레임당 인코더 시간 (32프레임씩, 5번의 중앙값) |
| `peak_gib_inference` | 추론 때 PyTorch가 쓴 최대 메모리 |
| `train_forward_backward` | N프레임을 한 번에 학습할 때의 최대 메모리. `out_of_memory`면 불가능 |

학습 메모리는 **인코더만** 잰 값이다. Qwen3-VL, Attention, optimizer는 들어 있지 않다.
