# 출처 및 라이선스

이 저장소의 공격 대상 모델(LeNet)과 DLG 공격 알고리즘은 아래 공식 구현을 바탕으로 수정·확장했습니다.

- 원본 저장소: https://github.com/mit-han-lab/dlg
- 원본 논문: L. Zhu, Z. Liu, S. Han, "Deep Leakage from Gradients," NeurIPS 2019
- 원본 라이선스: MIT License (원본 저장소의 LICENSE 파일 참고)

## 원본에서 바꾼 점

- 데이터셋 CIFAR-100 → CIFAR-10, 출력 클래스 10개
- 이미지 1장 → 클래스별 이미지 여러 장, 공격 재시작 3회
- PSNR·SSIM·라벨 정확도 평가 추가
- 통신 경량화·노이즈 방어, FedAvg 정확도 실험, 로컬 스텝·배치 시뮬레이션 추가
- 코사인 유사도 손실과 TV 항 옵션 추가 (Geiping et al., NeurIPS 2020의 방식을 참고해 직접 구현)
