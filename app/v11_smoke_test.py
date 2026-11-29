"""MaskStudio v11 화면 연기 시험 (브라우저 없이 Streamlit AppTest로 각 메뉴를 한 번씩 그려 본다).
계산 작업은 시작하지 않는다. 실행: v11 폴더에서  python v11_smoke_test.py --root ~/Documents/Capstone/TorchLitho
"""
import argparse, os, sys, traceback
from pathlib import Path
from streamlit.testing.v1 import AppTest

ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); a = ap.parse_args()
os.environ['MASKSTUDIO_ROOT'] = str(Path(a.root).expanduser())
HERE = Path(__file__).resolve().parent
pages = ['설계 작업실', '결과 분석', '조명 실험실', '연구 검증', '포토 실험실', '레이아웃 연동', '실험 기록', '작업 보관함']
bad = 0
for page in pages:
    at = AppTest.from_file(str(HERE / 'app.py'), default_timeout=120)
    at.session_state['entry_view'] = 'workspace'; at.session_state['workspace_nav'] = page
    try:
        at.run()
        errs = [e.value if hasattr(e, 'value') else str(e) for e in at.exception] + [e.value for e in at.error]
        print(f'[{"OK " if not at.exception else "ERR"}] {page} | 예외 {len(at.exception)} · 화면 오류 메시지 {len(at.error)}')
        for e in errs: print('      ', str(e)[:400])
        bad += len(at.exception)
    except Exception:
        bad += 1; print(f'[ERR] {page}'); traceback.print_exc()
# 결과 분석 → '이 마스크로 조명 비교' 버튼 → 조명 실험실로 이동하는지
at = AppTest.from_file(str(HERE / 'app.py'), default_timeout=120)
at.session_state['entry_view'] = 'workspace'; at.session_state['workspace_nav'] = '결과 분석'; at.run()
btn = [b for b in at.button if b.key == 'to_light']
if btn:
    btn[0].click().run()
    ok = at.session_state['workspace_nav'] == '조명 실험실' and not at.exception
    print(f'[{"OK " if ok else "ERR"}] 이 마스크로 조명 비교 → {at.session_state["workspace_nav"]} | 연결된 결과 {at.session_state["expo_link"] if "expo_link" in at.session_state else None} | 예외 {len(at.exception)}')
    for e in at.exception: print('      ', str(e.value)[:400])
    bad += 0 if ok else 1
else:
    print('[SKIP] 결과가 없어 버튼 시험 생략')
print('완료: 오류', bad)
sys.exit(1 if bad else 0)
