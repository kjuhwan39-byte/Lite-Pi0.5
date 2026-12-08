# Lite-π₀.₅: Lightweight Vision-Language-Action Research

SmolVLM2와 Gemma 기반 Action Expert를 결합한 경량 VLA 연구 프로젝트입니다. DROID 오프라인 평가를 중심으로 추론 병목을 분석하고, LIBERO-Spatial에서 실제 폐루프 제어로 확장할 때 나타나는 한계를 조사했습니다.

> **핵심 결과:** DROID validation 1,945개에서 Image Splitting을 비활성화하여 평균 추론 시간을 447.5 ms에서 179.9 ms로 줄였습니다. GPU 메모리는 24.61% 감소했고 정규화 Action MAE는 0.64% 증가했습니다. LIBERO에서는 성공적인 폐루프 제어를 확보하지 못했습니다.

## 1. Research motivation

VLA 모델의 경량화는 파라미터 수뿐 아니라 이미지 전처리, multimodal token 수, VLM 연산, 반복적인 Action 생성 비용을 함께 고려해야 합니다. 본 연구의 질문은 **Action 예측 오차 증가를 제한하면서 end-to-end 추론 지연과 메모리를 얼마나 줄일 수 있는가?** 입니다.

- 사전학습 소형 VLM을 활용하고 backbone을 동결하여 학습 비용을 제한합니다.
- Visual Token Reduction과 Flow Matching ODE step을 조절하여 Action Expert 연산량을 줄입니다.
- 실제 프로파일링을 통해 모델 외부의 전처리 병목까지 최적화합니다.

## 2. Architecture

```mermaid
flowchart TD
    I[Base / wrist RGB] --> P[SmolVLM2 processor]
    L[Language instruction] --> P
    P --> V[Frozen SmolVLM2-500M / 16 text layers]
    V --> R[Uniform visual token selection / 64]
    V --> T[Non-image text tokens / max 128]
    S[Robot state / padded 32D] --> M[State projection / 960D]
    R --> C[Masked multimodal context]
    T --> C
    M --> C
    C --> E[Gemma-shaped action expert / cross-attention]
    N[Gaussian noise and timestep] --> E
    E --> O[Flow ODE / 10 steps]
    O --> A[Action chunk / 50 x 32]
```

| Component | Configuration |
|---|---|
| Backbone | HuggingFaceTB/SmolVLM2-500M-Video-Instruct |
| Text decoder | 16 layers, physically truncated |
| Backbone training | Frozen, BF16 |
| Context dimension | 960 |
| Visual reduction | Uniform, 64 tokens across observation |
| State projection | LayerNorm → Linear → SiLU → Linear |
| Action Expert | Gemma `gemma_300m` configuration, 18 layers |
| Action/state dimensions | 32 (padded) |
| Action horizon | 50 |
| ODE steps | 10 |

이 구조는 원본 π₀.₅의 joint attention을 그대로 재현한 것이 아니라 별도 cross-attention을 사용하는 연구용 hybrid입니다. `gemma_300m`은 variant 이름이며 실제 expert 파라미터 수는 AdaRMS 등을 포함해 약 431M입니다(후기 LIBERO 구현 기준, 전체 VLA 파라미터 수 아님). Action Expert는 사전학습된 로봇 정책을 그대로 이식한 것이 아닙니다.

### Flow Matching

정규화된 정답 action `a`, Gaussian noise `ε`, timestep `t`에 대해 `x_t = t ε + (1-t) a`, target velocity `u = ε - a`를 사용합니다. 유효 action mask를 적용한 MSE로 학습하고, 추론에서는 `t=1`에서 `t=0`까지 Euler integration으로 action chunk를 생성합니다. Context K/V는 ODE 반복에서 재사용합니다.

## 3. DROID — Main experiment

### 3.1 Dataset and evaluation

DROID carrot pick-and-place의 LeRobot 포맷 subset을 사용했습니다. 전체 DROID benchmark에 대한 결과는 아닙니다.

| Split | Episodes | Frames |
|---|---:|---:|
| Train | 40 | 7,789 |
| Validation | 10 | 1,945 |
| Total | 50 | 9,734 |

입력은 224×224 RGB 두 장(base/wrist), language instruction, robot state입니다. Action은 horizon 50, padded 32D로 구성하고 유효 7차원을 평가합니다. 동일 checkpoint와 샘플별 고정 noise를 이용해 설정별 오프라인 MAE/RMSE를 비교했습니다. 지표는 정규화된 action 공간의 값이며 물리 단위 오차나 task success rate가 아닙니다.

### 3.2 Data pipeline

LeRobot adapter(`prepare_droid_lerobot.py`)와 별도의 TFDS/RLDS adapter(`prepare_droid_lite.py`)를 구현했습니다. 후자는 실제 DROID 평가에 사용한 LeRobot 경로와 구분됩니다. TFDS/RLDS adapter는 episode-level split, train-only normalization statistics, episode 경계 action padding, 명시적 action/image mask 및 preprocessing manifest를 지원합니다. 데이터 버전별 camera mapping과 action convention은 별도 확인이 필요합니다.

### 3.3 Training checkpoint comparison

| Checkpoint | MAE ↓ | RMSE ↓ |
|---|---:|---:|
| Step 100 | 0.945972 | 1.229362 |
| Step 400 | 0.864177 | 1.134709 |
| Relative improvement | 8.65% | 7.70% |

Step 400을 이후 최적화 실험의 기준 checkpoint로 사용했습니다. 학습 진행에 따라 offline prediction error가 감소했지만 실제 로봇 성공률을 입증하는 결과는 아닙니다.

### 3.4 Visual Token Reduction

| Visual tokens | MAE ↓ |
|---:|---:|
| 32 | 0.864589 |
| 64 | 0.864177 |
| 128 | 0.864435 |

정확도 차이는 작았고 추론 속도 개선은 일관되지 않았습니다. Visual Token Reduction이 VLM의 마지막 hidden state를 얻은 뒤 수행되므로 Action Expert의 context는 줄지만 VLM 자체의 앞선 연산량은 줄지 않습니다. 이에 64 tokens를 기준으로 유지했습니다.

### 3.5 ODE step ablation

| ODE steps | Mean latency (ms) ↓ |
|---:|---:|
| 5 | 415.9 |
| 10 | 449.6 |
| 20 | 511.3 |

ODE step을 줄이면 반복 연산이 감소하지만 전체 지연에는 다른 고정 비용도 존재합니다. 10 steps를 실용적인 기준으로 선택했으며 최적값임을 입증한 것은 아닙니다.

### 3.6 Profiling: identifying the actual bottleneck

별도 프로파일링 run에서 전체 추론 시간은 약 517.5 ms였습니다.

| Stage | Time (ms) |
|---|---:|
| Chat template / preprocessing | 338.8 |
| Vision encoder | 89.8 |
| Action ODE | 60.3 |
| Language model | 11.1 |
| Connector | 0.6 |

Chat template 관련 단계가 전체의 약 65.5%를 차지했습니다. 나열한 단계 합계와 전체 시간의 차이는 기타 비용이며, 이 프로파일링 수치는 아래 전체 validation benchmark와 별도 측정입니다.

### 3.7 Image Splitting optimization

SmolVLM2 processor의 image splitting을 비활성화하여 입력 표현 자체의 크기를 줄였습니다. 모델 가중치를 변경하지 않은 추론 설정 비교입니다.

| Input representation | Splitting ON | Splitting OFF |
|---|---:|---:|
| Original RGB images | 2 | 2 |
| Internal image tensors | 34 | 2 |
| Input tokens | 2,272 | 152 |

입력 token 수가 약 93.3% 감소했습니다. Backbone 이후 token selection과 달리 processor 단계에서부터 입력 크기를 줄이는 방식입니다.

### 3.8 Final DROID benchmark

RTX 4090, 동일 Step 400 checkpoint, 1,945 validation frames, 64 visual tokens, 10 ODE steps, 샘플별 동일 noise.

| Metric | Splitting ON | Splitting OFF | Relative change |
|---|---:|---:|---:|
| Mean inference latency | 447.5 ms | **179.9 ms** | −59.79% |
| GPU memory | 3,197.99 MiB | **2,410.98 MiB** | −24.61% |
| Action MAE | 0.864177 | 0.869678 | +0.64% |
| Action RMSE | 1.134709 | 1.140618 | +0.52% |

약 2.49× latency speedup을 얻었습니다. 이는 원본 π₀.₅ 대비 speedup이 아니라 동일 Lite-π₀.₅ checkpoint의 splitting ON/OFF 비교입니다. 주요 성과는 파라미터를 추가로 줄이지 않고 입력 전처리 병목을 개선한 것입니다.

### 3.9 DROID limitations

- Offline MAE/RMSE만 평가했으며 실제 로봇 성공률 및 새로운 환경 일반화는 미검증입니다.
- Splitting OFF는 학습 시와 다른 입력 분포입니다. OFF 조건 재학습 효과는 검증하지 않았습니다.
- 지연과 메모리는 해당 GPU 및 측정 환경에 의존합니다. 워밍업과 측정 순서 영향이 있을 수 있습니다.
- 원본 π₀.₅와 동일 조건의 성능 비교를 수행했다는 의미는 아닙니다.

## 4. LIBERO-Spatial — Closed-loop limitations

DROID offline 결과가 폐루프 제어 성능으로 이어지는지 조사하기 위해 별도로 LIBERO-Spatial을 학습했습니다. DROID Step 400 checkpoint의 직접적인 zero-shot 평가가 아닙니다. 10 tasks × 50 demonstrations, task별 45/5 train/val episode split, 56,170/6,080 samples, 128×128 base/wrist images를 사용했습니다. LIBERO 실험에서는 image splitting ON을 유지했습니다.

| Variant | Change | Best validation flow loss | Rollout success |
|---|---|---:|---:|
| V1 (12K) | Causal action attention, gate 0.1 | 0.775914 | 0/10 |
| V2-A (3K) | Bidirectional action attention | 0.770392 | 0/10 |
| V3-B (3K) | Layer-wise shared cross-attention | 0.821484 | 0/10 |
| V4-Beta (3K) | Beta(1.5,1) timestep sampling | 0.886539 | 0/10 |

평가는 task당 1 episode, 최대 300 steps, replan interval 5, ODE 10 steps, seed 42입니다. V4의 학습 validation loss는 timestep 분포가 달라 V3와 직접 비교하기 어렵습니다. 공통 noise/timestep으로 100개 validation sample을 평가한 별도 실험에서 V3/V4 평균 flow MSE는 0.802724/0.776943이었지만 성공률 개선은 없었습니다.

### 4.1 Observed failure modes and hypotheses

**시각·언어 조건 활용 부족 가능성.** 동일 noise 기반 20개 validation sample의 V4 ablation에서 first XYZ 변화량은 state 제거 0.265216, image blackout 0.085132, prompt 변경 0.018649였습니다. 전체 context 제거 시 chunk XYZ MAE는 0.794396에서 1.047134로 증가했습니다. Context는 유효하지만 관측된 조건에서는 state 변화에 더 민감했습니다. 입력 제거는 OOD perturbation이므로 실제 인과적 기여율을 의미하지 않습니다.

**과도한 visual token reduction 가능성.** 검사한 3개 task에서 원본 visual token 2,176개 중 64개만 유지(34× 압축)했습니다. 물체 위치 및 공간 정보 손실이 의심되지만 token 수 ablation은 수행하지 못했습니다. 3개 task의 instruction은 모두 128 text-token 제한 내에 보존되었습니다.

**Modality 전달 경로의 한계 가능성.** V4의 평균 attention mass는 visual 29.54%, text 58.26%, state 12.20%였습니다. 단일 state token의 평균 weight는 visual token당 약 26.43배였으나 state context RMS는 오히려 더 작았습니다(0.470 vs visual 1.310). 따라서 단순히 state feature 크기가 과도하다는 가설은 지지되지 않습니다. Text에는 special/template tokens가 포함되며 attention weight 자체는 정보 기여도의 증거가 아닙니다. Frozen/truncated VLM, shared K/V 및 단일 scalar gate의 표현 제약은 추가 검증이 필요한 가설입니다.

**정밀한 action 생성 실패.** 한 training demonstration의 descent 구간에서 V2/V3/V4 모두 강한 normalized Z descent를 안정적으로 생성하지 못했습니다(각 0/48, Z ≤ −1 기준). 이 진단은 단일 demo 및 서로 다른 best checkpoint step에 기반하므로 전체 dataset에 일반화하거나 Beta sampling의 인과 효과로 단정할 수 없습니다. Flow loss 감소만으로 closed-loop 성공을 보장하지 않는다는 점을 확인했습니다.

**학습 및 평가 범위의 한계.** 3,000 microsteps는 gradient accumulation 8 기준 375 optimizer updates입니다. 무작위 초기화 expert의 학습량, seed 및 rollout 수가 제한되어 있습니다. 더 긴 V1 학습도 성공률을 개선하지 못했지만 충분한 학습량을 확정할 수는 없습니다.

### 4.2 Expert depth study (synthetic benchmark)

| Expert layers | Parameters | Forward | Backward | Peak GPU |
|---:|---:|---:|---:|---:|
| 18 | 431.02M | 8.69 ms | 11.94 ms | 3.264 GiB |
| 12 | 289.42M | 5.83 ms | 8.08 ms | 2.209 GiB |
| 9 | 218.62M | 4.57 ms | 6.24 ms | 1.681 GiB |
| 6 | 147.83M | 3.30 ms | 4.24 ms | 1.154 GiB |

Synthetic expert-only forward/backward 검사 결과이며 전체 VLA latency나 학습된 정책의 성능은 아닙니다. 12/9/6-layer 정책의 full training 및 rollout은 수행하지 않았습니다.

## 5. Reproduction and configuration

`config.json`은 DROID 최종 추론 설정과 LIBERO 실험 설정을 구분한 연구 기록용 manifest입니다. 기존 CLI가 이 파일을 직접 읽는다고 가정하지 않습니다. `model`과 version override를 해당 버전의 `LitePi0Config`에 전달하거나 CLI 옵션으로 반영해야 합니다. DROID의 정확한 학습 CLI 및 checkpoint 경로는 원본 로그/manifest에서 확인해야 합니다.

주요 구현 파일: `src/openpi/models_pytorch/lite_pi0.py`, `smolvlm2_backbone.py`, `visual_token_reduction.py`, `lite_action_expert.py` 및 V2–V4 버전별 구현. 학습/평가에는 `scripts/train_lite_pi0.py`, `scripts/train_libero_spatial_v3.py`, `scripts/eval_libero_spatial_v3.py` 등의 스크립트를 사용합니다.

LIBERO V3 재학습 예시(새 output directory 사용):

```bash
TOKENIZERS_PARALLELISM=false PYTHONPATH=src:scripts ./libero_env/bin/python scripts/train_libero_spatial_v3.py \
  --data-dir data/libero --output-dir outputs/lite_pi05/v3_reproduction \
  --expert-variant gemma_300m --max-steps 3000 --batch-size 1 --grad-accum 8 \
  --num-workers 2 --lr 1e-4 --gate-init 0.10 --seed 42 \
  --log-every 100 --val-every 500 --val-batches 50 --save-every 1000
```

Checkpoint는 trainable weights 중심으로 저장되므로 frozen backbone 원본이 필요합니다. 버전별 checkpoint guard를 사용하고 서로 다른 architecture의 checkpoint를 혼용하지 않습니다. 데이터와 학습 가중치는 별도로 준비해야 합니다. 실제 로봇 배포 전 action 단위, 좌표계, gripper convention 및 안전 제약을 검증해야 합니다.

## 6. Conclusion and research status

DROID에서 전처리 중심의 end-to-end 최적화 효과를 정량적으로 확인했습니다. 반면 LIBERO에서는 offline flow loss 개선이 성공적인 제어로 이어지지 않았습니다. 연구는 instruction retention 진단(216단계)까지 완료하고 종료했습니다. V5, visual token count ablation, reduced-depth full training은 후속 연구 후보이며 완료된 결과가 아닙니다.

**Evidence:** `Lite_Pi05_Research_Experiments.pptx` (DROID slides 4–13), LIBERO 실험 로그 및 소스 검사 기록(2026-11-28까지). 정리일: 2026-12-08.
