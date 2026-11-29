# MaskStudio v11 — 마스크 역설계 + 조명 실험실 + 연구 검증

v10 폴더는 그대로 둔다(발표·시연용 백업). v11은 v10을 복사한 뒤 아래 파일만 더하거나 바꾼다.

| 파일 | 구분 | 내용 |
|---|---|---|
| app.py | 수정 (5곳) | 메뉴 2개 추가(조명 실험실, 연구 검증), 결과 분석에 '이 마스크로 조명 비교' 버튼, 제목·바닥글 v11 |
| exposure_page.py | 새 파일 | Exposure Studio 3.0 화면을 MaskStudio 메뉴 안으로 옮김 |
| verify_page.py | 새 파일 | report_* 점검 결과 보기 (읽기 전용) |
| exposure/ | 새 폴더 | Exposure Studio 3.0 계산 코드 원본 그대로 (김찬영 개발, app.py·launch.py 제외) |
| v11_smoke_test.py | 새 파일 | 브라우저 없이 메뉴별 화면 시험 |

조명 실험 결과 저장 위치: <TorchLitho>/results/exposure_studio_v02 (원본 Exposure Studio와 같음)
실행: v11 폴더에서 `python launch.py` (v10과 같은 방식)
