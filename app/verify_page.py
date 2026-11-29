"""연구 검증: lab/ 점검 스크립트가 만든 report_* 결과를 MaskStudio 안에서 보는 화면 (읽기 전용).

계산은 하지 않고 저장된 CSV·그림만 읽는다. 회절 이론 시험의 '기대값'만 조명 정의로부터 다시 계산한다
(1·2차 판정이 1차원 조건을 써서 틀렸던 것을 2차원 동공 조건으로 바로잡은 값).
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
import streamlit as st

PATTERN_KO = {'밀집 사각형': '3×3 사각형', '십자형': '십자', '선·공간': 'Line & Space', 'L자 코너': 'L자 코너', '분리 사각형': '분리 사각형'}


def _csv(base, rel):
    p = base / rel
    return pd.read_csv(p, encoding='utf-8-sig') if p.is_file() else None


def _missing(rel, how):
    st.info(f'`{rel}` 결과가 없습니다. 생성 방법: {how}')


def render(app_dir):
    with st.expander('결과 폴더 위치', expanded=False):
        base = Path(st.text_input('report_* 폴더가 있는 위치', str(app_dir), key='verify_base')).expanduser()
    st.caption('읽기 전용 화면입니다. 이 화면은 계산을 하지 않고 lab/ 스크립트가 저장한 결과만 보여줍니다. 모든 결과는 시뮬레이션상 예측 출력입니다.')
    tabs = st.tabs(['요약', '36회 실험', '공정성 · 최적 노광량', '초점 공정 윈도우', '조명 6종', '계산 검증'])
    with tabs[0]: _summary(base)
    with tabs[1]: _runs(base)
    with tabs[2]: _fair(base)
    with tabs[3]: _pw(base)
    with tabs[4]: _illum(base)
    with tabs[5]: _checks(base)


def _summary(base):
    t = _csv(base, 'report_lab/threshold_reeval.csv'); pw = _csv(base, 'report_pw/pw_summary.csv')
    il = _csv(base, 'report_illum/illum_eval.csv'); ph = _physics(base)
    c = st.columns(4)
    if t is not None:
        o = t[t['mode'] == 'optimize']; e = t[t['mode'] == 'edge']
        c[0].metric('ILT > 최적 노광량 기준선', f"{int((o.own_nominal_after > o.bestdose_before_iou).sum())} / {len(o)}")
        c[1].metric('경계 보정 > 최적 노광량 기준선', f"{int((e.own_nominal_after > e.bestdose_before_iou).sum())} / {len(e)}")
    if pw is not None:
        g = pw[pw['mode'] == 'optimize']
        c[2].metric('공정 윈도우 칸 (ILT 합계)', f"{int(g.pw_cells_before.sum())} → {int(g.pw_cells_after.sum())}")
    if ph is not None:
        c[3].metric('회절 이론 시험 일치', f"{int(ph.agree.sum())} / {len(ph)}")
    st.markdown("""
| 질문 | 점검 | 결과 폴더 |
|---|---|---|
| 기울기 계산이 맞나? | 자동미분 vs 유한차분 | `report_lab`, `report_lab_cross` |
| 노광 부족이라 이긴 것 아닌가? | 보정 전 마스크에 최적 노광량 부여 | `report_lab/threshold_reeval.csv` |
| 초점이 흔들려도 되나? | 초점 −90 ~ +90 nm 재계산 | `report_pw`, `report_pw1px` |
| 조명만 바꾸면? | 마스크 고정, 조명 6종 | `report_illum` |
| 광학 계산 자체는 맞나? | 회절 이론 정답 시험 | `report_physics_v3` |
""")
    st.caption('주의: 조명 6종 비교의 ILT 마스크는 환형 조명에서 최적화한 것이며, 조명별 재최적화(SMO)와의 비교가 아닙니다. 경계 보정은 상용 OPC 수준이 아닙니다.')


def _runs(base):
    r = _csv(base, 'report_metrics/runs_summary.csv')
    if r is None:
        return _missing('report_metrics/runs_summary.csv', 'python batch_metrics.py')
    cols = [c for c in ['pattern', 'mode', 'iterations', 'tv_weight', 'worst_iou_before', 'worst_iou_after', 'el_before_pct', 'el_after_pct',
                        'el1px_before_pct', 'el1px_after_pct', 'mask_components8', 'mask_small_le3', 'saved_metrics_match', 'folder'] if c in r.columns]
    mode = st.multiselect('방법', sorted(r['mode'].dropna().unique()), default=sorted(r['mode'].dropna().unique()), key='verify_runs_mode')
    st.dataframe(r[r['mode'].isin(mode)][cols], hide_index=True, width='stretch')
    st.caption('worst_iou = 노광량 0.95·1.00·1.05 중 최저 IoU · el = 노광 여유(%, CD ±10%) · el1px = 보조 기준(±1 px, 추가 조각 금지)')


def _fair(base):
    t = _csv(base, 'report_lab/threshold_reeval.csv')
    if t is None:
        return _missing('report_lab/threshold_reeval.csv', 'python lab/lab_check.py threshold --results <maskstudio_jobs>')
    st.markdown('보정 전 마스크에 **0.50 ~ 1.50배 중 가장 유리한 노광량**을 준 IoU와, 보정 후 마스크의 노광량 1.00 IoU를 비교합니다.')
    v = t[['pattern', 'mode', 'bestdose_before_dose', 'bestdose_before_iou', 'own_nominal_after', 'bestdose_edge_of_range', 'ratio_to_common', 'folder']].copy()
    v['보정 후가 높음'] = v.own_nominal_after > v.bestdose_before_iou
    st.dataframe(v.rename(columns={'bestdose_before_dose': '보정 전 최적 노광량', 'bestdose_before_iou': '보정 전 IoU(최적 노광량)',
                                   'own_nominal_after': '보정 후 IoU(1.00)', 'bestdose_edge_of_range': '탐색 범위 끝', 'ratio_to_common': '임계값비'}),
                 hide_index=True, width='stretch')
    st.caption('고정 임계값 모델에서 임계값을 r배 낮추는 것은 노광량을 r배 높이는 것과 같습니다. 그래서 공통 임계값 재평가(임계값비 열)는 '
               '과노광 평가와 같으며, 공정성 판단에는 최적 노광량 비교를 사용합니다.')


def _pw(base):
    a = _csv(base, 'report_pw/pw_summary.csv'); b = _csv(base, 'report_pw1px/pw_summary.csv')
    if a is None:
        return _missing('report_pw/pw_summary.csv', 'python lab/focus_eval.py --root <TorchLitho> --results <maskstudio_jobs> --out report_pw')
    st.markdown('초점 −90 ~ +90 nm(7단계) × 노광량 0.80 ~ 1.20(41단계) = 287칸 중 **연결 유지 + 모든 CD 기준 통과** 칸 수')
    keep = ['pattern', 'mode', 'iterations', 'tv_weight', 'pw_cells_before', 'pw_cells_after', 'dof_at_dose1_before_nm', 'dof_at_dose1_after_nm', 'folder']
    m = a[keep].copy()
    if b is not None:
        m = m.merge(b[['folder', 'pw_cells_before', 'pw_cells_after', 'dof_at_dose1_before_nm', 'dof_at_dose1_after_nm']], on='folder', how='left', suffixes=('', '_1px'))
    st.dataframe(m, hide_index=True, width='stretch')
    st.caption('기본 열: CD ±10% · _1px 열: CD ±1 px + 추가 조각 금지. 작은 선폭에서는 1px 기준이 더 느슨하고, 큰 형상에서는 더 엄격합니다.')
    pngs = sorted((base / 'report_pw').glob('*_process_window.png'))
    if pngs:
        pick = st.selectbox('공정 윈도우 그림', pngs, format_func=lambda p: p.name.replace('_process_window.png', ''), key='verify_pw_png')
        st.image(str(pick), width='stretch')


def _illum(base):
    d = _csv(base, 'report_illum/illum_eval.csv')
    if d is None:
        return _missing('report_illum/illum_eval.csv', 'python lab/illum_eval.py --root <TorchLitho> --results <maskstudio_jobs> --out report_illum')
    st.markdown('마스크를 고정하고 조명 6종에서 다시 계산한 **최저 IoU (노광량 ±5% × 초점 ±40 nm 9조건)**. 마스크는 모두 환형 조명에서 만든 것입니다.')
    mode = st.radio('마스크', ['optimize', 'edge'], horizontal=True, format_func=lambda x: '픽셀 ILT' if x == 'optimize' else '경계 보정', key='verify_illum_mode')
    sel = d[(d['mode'] == mode) & (d.iterations == 60)]
    if mode == 'optimize':
        sel = sel[sel.tv_weight == 0.0001]
    for state, title in (('before', '보정 없음 (목표 = 마스크)'), ('after', '보정 마스크')):
        p = sel[sel.state == state].pivot_table(index='pattern', columns='source', values='worst_iou_dose_focus', aggfunc='first')
        st.write('**' + title + '**'); st.dataframe(p.style.format('{:.3f}').highlight_max(axis=1, color='#cfe8df'), width='stretch')
    flags = d[(d.extra_islands > 0) | (~d.topology_ok.astype(bool))]
    st.caption(f'추가 조각 또는 연결 이상이 있는 행 {len(flags)}개 (추가 조각은 ILT 마스크에서만 발생). 상세는 illum_eval.csv.')
    img = base / 'report_illum/illum_k1.png'
    if img.is_file():
        st.image(str(img), caption='선·공간 피치 스윕: k₁에 따른 조명별 최저 IoU', width='stretch')
    st.caption('해석의 한계: ILT는 환형에 맞춰 최적화했고 조명은 6종 중 선택만 했으므로, 조명 최적화(SMO)보다 낫다는 결론은 아닙니다.')


def _source_points(sid):
    g = np.linspace(-1, 1, 31); X, Y = np.meshgrid(g, g, indexing='ij'); R = np.hypot(X, Y); th = np.arctan2(Y, X)
    if sid == 'annular': return X, Y, (R >= .6) & (R <= .8)
    if sid == 'disk': return X, Y, R <= .6
    if sid.startswith('dipole'):
        rot = 0 if sid == 'dipole_x' else math.pi / 2
        return X, Y, (R >= .6) & (R <= .8) & (np.abs(np.cos(th - rot)) >= math.cos(math.pi / 12))
    rot = 0 if sid == 'quad' else math.pi / 4; m = np.zeros_like(R, bool)
    for i in range(4):
        cx, cy = .7 * math.cos(rot + i * math.pi / 2), .7 * math.sin(rot + i * math.pi / 2); m |= (X - cx) ** 2 + (Y - cy) ** 2 <= .16 ** 2
    return X, Y, m


def _physics(base):
    d = None
    for rel in ('report_physics_v3/physics_check.csv', 'report_physics_v2/physics_check.csv'):
        d = _csv(base, rel)
        if d is not None and 'grating_modulation' in d.columns:
            break
        d = None
    if d is None:
        return None
    n = []
    for _, r in d.iterrows():
        f = 193.368 / (r.pitch_px * 9 * 1.35); X, Y, S = _source_points(r.source)
        sx, sy = (X, Y) if r.orientation == 'vertical' else (Y, X)
        n.append(int((S & (((sx + f) ** 2 + sy ** 2 <= 1) | ((sx - f) ** 2 + sy ** 2 <= 1))).sum()))
    d = d.copy(); d['통과_조명점'] = n; d['이론_명암'] = d['통과_조명점'] > 0
    d['agree'] = np.where(d['이론_명암'], d.grating_modulation > 0.01, d.grating_modulation < 0.01)
    return d


def _checks(base):
    st.subheader('1. 자동미분 기울기 vs 유한차분')
    for rel in ('report_lab/grad_check.csv', 'report_lab_cross/grad_check.csv'):
        g = _csv(base, rel)
        if g is None:
            _missing(rel, 'python lab/lab_check.py grad --root <TorchLitho>'); continue
        sign = int((np.sign(g.autograd) == np.sign(g.finite_diff)).sum())
        st.write(f'`{rel}` · 부호 일치 {sign}/{len(g)} · 경계 픽셀 최대 상대오차 {g[g.kind == "edge_pixel"].rel_error.max():.2e}')
    st.caption('float32 계산이라 유한차분 간격 h가 작을수록 반올림 잡음이 커집니다.')
    st.subheader('2. MaskStudio ↔ 조명 모듈 광도 일치')
    c = _csv(base, 'report_lab/cross_engine.csv')
    if c is not None:
        st.dataframe(c, hide_index=True, width='stretch')
        st.caption('두 모듈 모두 같은 TorchLitho를 호출하므로 연결 확인용이며, 광학 계산 자체의 독립 검증은 아래 3번입니다.')
    st.subheader('3. 회절 이론 정답 시험')
    d = _physics(base)
    if d is None:
        return _missing('report_physics_v3/physics_check.csv', 'python lab/physics_check.py --root <TorchLitho> --out report_physics_v3')
    st.write(f"이론(2차원 동공 조건)과 명암 유무 일치 **{int(d.agree.sum())} / {len(d)}** · "
             f"명암 없어야 할 경우 격자 성분 최대 {d[~d['이론_명암']].grating_modulation.max():.4f} · "
             f"명암 있어야 할 경우 최소 {d[d['이론_명암']].grating_modulation.min():.4f}")
    st.dataframe(d[['orientation', 'pitch_px', 'pitch_nm', 'source', '통과_조명점', '이론_명암', 'grating_modulation', 'contrast_fullrow', 'agree']],
                 hide_index=True, width='stretch')
    st.caption('통과_조명점 = 0차와 1차 회절광이 함께 동공(|σ| ≤ 1) 안에 들어오는 조명점 수. 0이면 이론상 명암이 생길 수 없습니다. '
               '판정은 경계 이음매 영향을 피하려고 가운데 구간의 격자 주파수 성분으로 합니다. 1개뿐인 경우(원형 조명, 피치 10)는 약한 명암이 정상입니다. '
               '판정 문턱 0.01은 결과를 본 뒤 두 그룹 사이에 둔 값이며, 핵심은 두 그룹의 값이 겹치지 않는다는 점입니다.')
