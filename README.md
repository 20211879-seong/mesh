주제·선정 논문·원본 저장소: DLG (Zhu et al., NeurIPS 2019), github.com/mit-han-lab/dlg
실행 방법: Colab T4 GPU, 노트북 실행 순서(A1 → A2, B1), 드라이브 경로, 모두 실행하면 되는 점
수행 내역
직접 구동: DLG 공식 코드 재현 (CIFAR-10)
수정: CIFAR-100 → 10, 재시작 3회, PSNR·SSIM·라벨 정확도 지표
확장: 축 A(경량화 방어·통신량·FedAvg 정확도), 축 B(로컬 스텝·배치), 코사인+TV 공격(v2)
주요 결과 요약표 (축 A, 축 B 각각)
한계
라이선스·출처: 원본 MIT 라이선스
