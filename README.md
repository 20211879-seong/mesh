# 연합학습 환경에서 그래디언트 기반 데이터 복원 공격에 대한 통신 경량화 기법의 방어 효과 분석

사물인터넷 Project 2 · 오전반 3팀 **메시** (이대한, 임성주, 신성욱)

연합학습은 원본 데이터 대신 모델 업데이트만 서버로 보내지만, 그 업데이트만으로 학습 데이터를 복원하는 공격(DLG)이 가능합니다.
이 저장소는 DLG를 CIFAR-10에서 재현하고, 두 가지 질문을 실험합니다.

- **축 A:** 통신 경량화(FP16, INT8, Top-k)와 노이즈가 방어가 되는가, 그리고 통신량·학습 정확도 비용은 얼마인가
- **축 B:** 연합학습 설정(로컬 스텝 E, 배치 크기 B) 자체가 방어가 되는가

## 선정 논문과 원본 코드

- 논문: L. Zhu, Z. Liu, S. Han, "Deep Leakage from Gradients," *NeurIPS 2019*
- 원본 코드: https://github.com/mit-han-lab/dlg (MIT License, 출처와 라이선스는 [LICENSE_NOTICE.md](LICENSE_NOTICE.md))
- 더 강한 공격(코사인 손실 + TV): J. Geiping et al., "Inverting Gradients - How easy is it to break privacy in federated learning?," *NeurIPS 2020*

## 저장소 구성

```
src/common_v2.py        공통 코드 (모델, 데이터, 방어, DLG 공격, 평가 지표, 축 B 클라이언트 업데이트)
docs/                   공통 코드 v1→v2 변경 내역, v1 원본(참고용)
notebooks/              Colab 노트북 (A1, A2: 축 A / B1: 축 B)
results/axisA/          축 A 결과 CSV, 표, 그림
results/axisB/          축 B 결과 CSV, 표, 그림, 진단(diag/), 축 A 일관성 비교표
```

## 실행 방법

**환경:** Google Colab, 런타임 T4 GPU. PyTorch, torchvision, scikit-image, scipy, pandas, matplotlib ([requirements.txt](requirements.txt))

**데이터:** CIFAR-10 (torchvision이 자동 다운로드, `ToTensor`만 적용하고 정규화 없음)

**순서**
1. 노트북을 Colab에서 연다 (`notebooks/`)
2. 런타임 → 런타임 유형 변경 → T4 GPU
3. 런타임 → 모두 실행
   - 결과는 구글 드라이브 `MyDrive/meshi_p2/results_A/`, `results_B/`에 저장된다
   - 끊기면 다시 모두 실행하면 끝난 실험은 CSV를 보고 건너뛴다
   - 노트북 첫 부분에 `src/common_v2.py`와 같은 공통 코드 셀이 들어 있다

| 노트북 | 내용 | 결과 파일 |
|---|---|---|
| A1_dlg_defense | 방어 9조건 × 이미지 5장 DLG 공격 | results_A1.csv |
| A2_fedavg_accuracy | 방어 9조건 FedAvg 정확도 (30라운드) | results_A2.csv |
| B1_fl_setting_attack | 로컬 스텝·배치 조건 DLG 공격 (L2, 코사인+TV) + 진단 | results_B1.csv |

## 공통 실험 설정

| 항목 | 설정 |
|---|---|
| 공격 대상 모델 | DLG 공식 LeNet (시그모이드, 합성곱 3층 + 선형 1층, 10클래스), 가중치 U(-0.5, 0.5), 시드 1234 |
| 공격 | L-BFGS 300회, 재시작 시드 [0, 1, 2] 중 **최종 손실이 가장 작은** 결과 채택 |
| 공격 이미지 | 클래스별 첫 이미지 순서 (`image_pool`), 앞 5장 |
| 지표 | MSE, PSNR(최대 60 dB), SSIM, 라벨 정확도. PSNR 20 dB 이상이면 복원 성공. 배치는 원본과 복원을 MSE 기준 1:1 매칭 후 평균 |
| 축 B 클라이언트 | 같은 배치로 η = 0.1 SGD를 E번 → Δw 전송. 공격자는 Δw / (ηE)를 그래디언트로 사용 |
| 코사인+TV 공격 | 손실 1 − 코사인 유사도 + TV(1e-4) 평활화 항 (공통 코드 v2의 `loss="cos", tv=1e-4`) |

## 수행 내역

**직접 구동**
- DLG 공식 코드를 CIFAR-10에 맞게 재현 (방어 없음 5장 중 4장 복원)

**수정**
- CIFAR-100 → CIFAR-10, 이미지 1장 → 클래스별 5장
- 공격 재시작 3회 (최종 손실 기준 선택)
- 정량 지표 추가 (PSNR, SSIM, 라벨 정확도, 복원 성공 기준 20 dB)
- 공통 코드 v2: DLG 공격에 코사인 손실·TV 옵션 추가 (기본값은 원본 L2와 동일, [변경 내역](docs/common_v2_changes.md))

**확장**
- 축 A: 통신 경량화·노이즈 방어 9조건, 업데이트 전송량, FedAvg 정확도 측정
- 축 B: 로컬 스텝 E = 1, 2, 5, 10 / 배치 B = 1, 4, 8 시뮬레이션
- 더 강한 공격(코사인+TV)으로 방어 효과 재검증
- 진단: L2 공격이 E ≥ 5에서 실패한 원인 분석 (`results/axisB/diag/`)

## 주요 결과

### 축 A (L2 공격, 이미지 5장 / 정확도는 FedAvg 30라운드)

| 조건 | 통신 비율 | 평균 PSNR | 복원 성공 | 최종 정확도 |
|---|---|---|---|---|
| none | 1.00 | 46.67 | 4/5 | 0.5705 |
| fp16 | 0.50 | 46.03 | 4/5 | 0.5756 |
| int8 | 0.25 | 25.42 | 4/5 | 0.5727 |
| topk_0.3 | 0.60 | 5.33 | 0/5 | 0.5583 |
| topk_0.1 | 0.20 | 5.10 | 0/5 | 0.5141 |
| topk_0.01 | 0.02 | 4.80 | 0/5 | 0.2959 |
| noise_0.01 | 1.00 | 25.06 | 4/5 | 0.5707 |
| noise_0.03 | 1.00 | 17.55 | 2/5 | 0.5737 |
| noise_0.1 | 1.00 | 10.14 | 0/5 | 0.5713 |

전체 표: [results/axisA/table_A_summary.md](results/axisA/table_A_summary.md)

<!-- TODO: 축 A 코사인+TV 재공격 결과(임성주) 받으면 표와 그림 추가 -->

### 축 B (GPU T4, 이미지 5장 / 배치 3개)

| 조건 | L2 (DLG) 평균 PSNR / 성공 | 코사인+TV 평균 PSNR / 성공 |
|---|---|---|
| E=1, B=1 | 47.04 dB / 4/5 | 39.69 dB / 5/5 |
| E=2, B=1 | 39.86 dB / 4/5 | 38.87 dB / 5/5 |
| E=5, B=1 | 4.74 dB / 0/5 | 39.30 dB / 5/5 |
| E=10, B=1 | 4.93 dB / 0/5 | 38.54 dB / 5/5 |
| E=1, B=4 | 5.75 dB / 0/3 | 24.62 dB / 3/3 |
| E=1, B=8 | 5.72 dB / 0/3 | 19.54 dB / 1/3 |

- **로컬 스텝:** L2는 E ≥ 5에서 실패했지만, 진단 결과 업데이트 방향은 실제 그래디언트와 같고(코사인 유사도 0.9999 이상) 크기만 1/E였음. 학습 1스텝 만에 손실이 0에 가까워져 이후 스텝이 거의 기여하지 않았기 때문. 코사인+TV는 E = 10까지 모두 복원 → **이 설정에서 로컬 스텝은 방어가 아님**
- **배치:** 배치 8은 평균 19.54 dB로 흐려지지만 8장 중 대부분의 형태와 라벨(정확도 1.0)이 드러남 → **시험한 배치 8까지는 방어로 보기 어려움**
- **축 A 일관성:** 축 B의 E=1 L2와 축 A의 none은 5장 모두 성공·실패와 선택 시드가 같음 ([비교표](results/axisB/consistency_A_none_vs_B_E1.csv))

전체 표: [results/axisB/table_B_summary.md](results/axisB/table_B_summary.md)

## 한계

- 작은 모델: 공격은 시그모이드 LeNet, 정확도 실험은 ReLU LeNet(구조·파라미터 수 동일, 활성함수만 다름), 정확도는 시드 1개
- 단순한 로컬 학습: 학습 안 된 모델에 같은 배치를 반복해 첫 스텝에 손실이 0에 가까워짐. 스텝마다 다른 미니배치·학습된 모델에서는 결과가 다를 수 있음
- 적은 표본: 이미지 5장, 배치 3개
- TV 가중치 1e-4는 원본 이미지 1장을 보고 후보 4개 중 고른 값 (실제 공격자는 원본을 모름)
- L2 공격 결과는 실행 장치(GPU/CPU)에 따라 달라질 수 있음 (`results/axisB/diag/diag_B_L2_cpu.csv`)

## 참고문헌

- L. Zhu, Z. Liu, S. Han, "Deep Leakage from Gradients," NeurIPS 2019.
- B. Zhao, K. R. Mopuri, H. Bilen, "iDLG: Improved Deep Leakage from Gradients," arXiv:2001.02610, 2020.
- J. Geiping, H. Bauermeister, H. Dröge, M. Moeller, "Inverting Gradients - How easy is it to break privacy in federated learning?," NeurIPS 2020.
- B. McMahan et al., "Communication-Efficient Learning of Deep Networks from Decentralized Data," AISTATS 2017.
