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

## 참고: Kaggle T4 결과 (2027-01-01)

Tesla T4 16GB, torch 2.11.0+cu130, BF16, Pilot 299프레임. 출력 검사는 두 설정 모두 9/9 통과.
T4는 BF16을 하드웨어로 지원하지 않으므로 **시간은 3060에 쓸 수 없고, 메모리는 대략의 값**이다.

| | 512차원 | 2048차원 |
|---|---|---|
| 추론 최대 메모리 (32프레임씩) | 0.21 GiB | 0.22 GiB |
| 추론 시간 (T4) | 5.4 ms/프레임 | 5.6 ms/프레임 |
| 학습 32프레임 | 1.24 GiB | 1.21 GiB |
| 학습 64프레임 | 2.43 GiB | 2.37 GiB |
| 학습 128프레임 | 4.82 GiB | 4.70 GiB |
| 학습 299프레임 | 11.19 GiB | 10.90 GiB |

- 추론은 메모리 부담이 거의 없다.
- 학습(forward + backward, 인코더만)은 프레임당 약 0.037 GiB씩 는다. 12초 영상 하나를 통째로 학습하면 인코더만으로 11 GiB라, 12GB GPU에서 Qwen3-VL과 함께 올릴 수 없다.
- 대안: 구간을 나눠 학습하기, gradient checkpointing, 인코더를 따로 학습한 뒤 고정하고 특징을 저장해 쓰기. 아직 시험하지 않았다.
- 512와 2048의 차이는 3% 안팎이라, 인코더 메모리만으로는 차원을 고를 이유가 되지 않는다.
