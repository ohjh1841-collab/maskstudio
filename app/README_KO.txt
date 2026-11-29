Mask Studio 10 · GDS Layout Bridge

기존 기능 + 레이아웃 연동 메뉴
- GDS 20 MB 이하, 상위 셀/레이어 선택, 작은 ROI 중심 선택
- wafer-equivalent 0.720 x 0.720 um 고정 영역, 81 x 81 표본, 9 nm 표본 간격
- 계층 구조와 이동/회전 변환 적용; 도형의 구멍 보존
- 표본화를 거친 목표를 기존 작업실로 적용, 원본 GDS 좌표 기록 유지
- 완료 결과의 목표/선택 마스크/예측 출력을 10/0,20/0,30/0 GDS 레이어로 내보내기
- 재입력 시 모든 표본값 일치 검사. 99/0은 ROI 테두리

설치/실행
conda activate torchlitho
cd /d "C:\Users\02pau\TorchLitho\MaskStudio"
python -m pip install klayout==0.30.12
python install_maskstudio_v10.py --root "C:\Users\02pau\TorchLitho"

설치 프로그램은 MaskStudio_v10_날짜시간 새 폴더를 만듭니다.
기존 버전은 유지하며 새 서버는 8581~8605 중 비어 있는 포트를 씁니다.
다음 실행: 새 폴더의 Start_MaskStudio.cmd 더블 클릭.
Python 패키지 klayout은 파일 처리용입니다. KLayout 데스크톱은 별도 설치합니다.
공식 데스크톱 다운로드: https://www.klayout.de/build.html

첫 실험
첫 화면 → 설계 시작 → 왼쪽 레이아웃 연동
연습용 GDS → DEMO_TOP / 1/0 / 중심 X=1,Y=2 um
원본 F자와 계산 목표 방향 확인 → 이 영역을 목표로 적용
작업실 → 자동 역설계 → 완료 후 레이아웃 연동 → 결과 내보내기
GDS 생성 및 재입력 검사 → GDS+좌표 기록 ZIP 다운로드
압축 해제 후 KLayout에서 maskstudio_roi.gds 열기.
10/0,20/0,30/0을 한 개씩 켜며 비교.

한계
- 원본 전체 칩에 결과를 병합하지 않습니다. 선택 ROI만 독립 파일로 만듭니다.
- 파일 치수를 자동 맞춤/확대하지 않습니다. 레티클 4배 변환도 없습니다.
- 표본보다 작은 도형은 사라질 수 있습니다. 검은 여백이 없는 목표는 적용을 막습니다.
- 81칸 중심이 아닌 양 끝 포함 81개 표본입니다. 내보내기는 표본 사이 중간점으로 만든 계단형 복원입니다.
- GDS DBU 0.5 nm는 좌표 기록 정밀도이며 광학/제조 해상도가 아닙니다.
- 파일 재입력 일치는 광학 검증이나 DRC/MRC 통과를 뜻하지 않습니다.
- 인접 영역 영향, 곡선 원본 복원, 현상/식각, 제조 규칙 인증은 포함하지 않습니다.
- 광학/최적화 엔진 코드는 v09와 같습니다.

검증 범위
실제 klayout.db 0.30.12로 GDS 읽기/쓰기, 계층변환, 회전, 구멍,
DBU, 음수 좌표, 가장자리 표본, 임의 이진 배열의 재입력을 검사했습니다.
Streamlit AppTest로 적용/화면 이동/결과 내보내기/저장을 검사했습니다.
개발 환경에는 실제 TorchLitho/PyTorch 실행 환경이 없으므로 새 광학 계산이나 Windows 데스크톱 GUI 실행은 이곳에서 검증하지 않았습니다.
