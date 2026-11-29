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
    tabs = st.tabs(['증거 묶음 · 게이트', '모델 검증 (v12)', '벤치마크 ICCAD13', '요약', '36회 실험', '공정성 · 최적 노광량', '초점 공정 윈도우', '조명 6종', '계산 검증'])
    with tabs[0]: _evidence(Path(app_dir))
    with tabs[1]: _v12(Path(app_dir))
    with tabs[2]: _bench(Path(app_dir))
    tabs = tabs[3:]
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


# ---------------------------------------------------------------- v12: 증거 묶음 · 검증 게이트
GATE_KO = dict(hashes_recorded='해시 기록', recompute_match='저장값 재계산 일치', topology_recorded='연결 상태 기록',
               theory_suite='광학 이론 시험', uncertainty='불확도(몬테카를로)')


def _badge(v):
    return '✅ 통과' if v is True else ('❌ 실패' if v is False else '⬜ 미수행')


def _evidence(app_dir):
    import json
    reg = app_dir.parent / 'registry'
    files = sorted(reg.glob('*.evidence.json'))
    if not files:
        return _missing('registry/*.evidence.json', 'python app/evidence.py')
    evs = [json.loads(p.read_text(encoding='utf-8')) for p in files]
    st.markdown('실험마다 **입력·조건·코드·결과의 해시**와 **자동 검증 게이트**를 기록한 증거 묶음입니다. '
                '게이트가 모두 통과해야 검토·승인 단계로 넘어갈 수 있습니다 (승인 흐름은 5단계에서 연결 예정).')
    rows = []
    for e in evs:
        g = e.get('gates', {})
        status = 'failed' if any(v is False for v in g.values()) else ('passed' if all(v is True for v in g.values()) else 'partial')
        rows.append({'실험': e['id'], '방법': e.get('mode'), '게이트': {'passed': '✅ 모두 통과', 'partial': '⬜ 일부 미수행', 'failed': '❌ 실패'}[status],
                     '재계산': f"{sum(c['match'] for c in e['recompute']['checks'])}/{e['recompute']['n']}", '경고': len(e.get('warnings', [])),
                     '조건 키': e['condition_key'][:12], '검토': e.get('review', {}).get('state', 'draft')})
    df = pd.DataFrame(rows)
    c = st.columns(4)
    c[0].metric('증거 묶음', len(evs)); c[1].metric('재계산 일치', f"{sum(e['recompute']['all_match'] for e in evs)} / {len(evs)}")
    c[2].metric('게이트 모두 통과', int((df['게이트'] == '✅ 모두 통과').sum())); c[3].metric('비교 가능한 조건 그룹', df['조건 키'].nunique())
    st.dataframe(df, hide_index=True, width='stretch')
    pick = st.selectbox('자세히 볼 실험', [e['id'] for e in evs], key='ev_pick')
    e = next(x for x in evs if x['id'] == pick)
    a, b = st.columns(2)
    with a:
        st.write('**검증 게이트**')
        for k, v in e['gates'].items():
            st.write(f"{_badge(v)} · {GATE_KO.get(k, k)}")
        for w in e.get('warnings', []):
            st.warning(w)
    with b:
        st.write('**재현 기록 (SHA-256 앞 12자리)**')
        st.write({k: v[:12] for k, v in e['files_sha256'].items()})
        st.caption(f"torch {e['code'].get('torch')} · Python {e['code'].get('python')} · 조건 키 {e['condition_key'][:16]}")
    u = (e.get('validation') or {}).get('uncertainty')
    if u:
        st.write(f"**불확도** 기준 IoU {u['iou_nominal']:.3f} → 몬테카를로 {u['iou_mean']:.3f} ± {u['iou_2sigma']:.3f} (2σ, {u['samples']}표본), 하위 5% {u['iou_p05']:.3f}")
    st.divider(); st.write('**비교 허용 규칙** — 목표·광학 조건·임계값·노광량이 같을 때만 개선량과 순위를 표시합니다.')
    x1, x2 = st.columns(2)
    p1 = x1.selectbox('실험 A', [e['id'] for e in evs], key='cmp_a'); p2 = x2.selectbox('실험 B', [e['id'] for e in evs], index=min(1, len(evs) - 1), key='cmp_b')
    A = next(x for x in evs if x['id'] == p1); B = next(x for x in evs if x['id'] == p2)
    if A['condition_key'] == B['condition_key']:
        na = next(r['iou'] for r in A['metrics']['after'] if abs(r['dose'] - 1) < 1e-9); nb = next(r['iou'] for r in B['metrics']['after'] if abs(r['dose'] - 1) < 1e-9)
        st.success(f'같은 조건 → 비교 허용: 기준 노광량 IoU A {na:.4f} vs B {nb:.4f} (차이 {na - nb:+.4f})')
    else:
        st.error('조건이 달라 비교하지 않습니다 (목표·광학·임계값·노광량 중 하나 이상이 다름).')


def _jload(p):
    import json
    return json.loads(p.read_text(encoding='utf-8')) if p.is_file() else None


def _v12(app_dir):
    R = app_dir / 'validation' / 'results'
    A, B, C, E, F = (_jload(R / f) for f in ('A_theory.json', 'B_independent.json', 'C_convergence.json', 'E_period_diagnosis.json', 'F_sensitivity_mc.json'))
    if not any((A, B, C, F)):
        return _missing('app/validation/results/*.json', 'python app/validation/suite.py')
    rep = app_dir / 'validation' / 'VALIDATION_REPORT.md'
    st.caption('2026-11-29 Mac에서 실행한 검증 묶음(app/validation/suite.py)의 저장 결과입니다. 불통과 항목도 그대로 표시합니다.')
    if A:
        st.subheader('1. 광학 이론 시험')
        p = A['pass']; ka = A['known_answer']
        c = st.columns(4)
        c[0].metric('회절 이론 정답', f"{ka['n']}건", '분리됨' if ka['separated'] else '겹침')
        c[1].metric('90° 회전 대칭 상대오차', f"{A['rotation_90']['rel']:.1e}", '통과' if p['rotation'] else '불통과')
        c[2].metric('평행 이동 상대오차', f"{A['translation_9px']['rel']:.1e}", '통과' if p['translation'] else '불통과 (기준 1e-4)', delta_color='normal' if p['translation'] else 'inverse')
        c[3].metric('투명 마스크 광도 범위', f"{A['clear_field']['min']:.3f}~{A['clear_field']['max']:.3f}", '균일' if p['clear_field'] else '가장자리 인공물', delta_color='normal' if p['clear_field'] else 'inverse')
        if E:
            st.caption('원인 진단: 주기 720 nm와 729 nm 모두 같은 비균일 → 주기 설정 문제 아님. 최대값은 격자 모서리·가장자리 1~2화소에 국한 (TorchLitho 2DPixel 처리 인공물로 판단).')
    if B:
        st.subheader('2. 독립 계산기 교차 검증 (numpy 스칼라 Abbe vs TorchLitho)')
        df = pd.DataFrame(B['cases'])
        sm = df.groupby(['NA', 'grid']).agg(최대_상대차=('rel_diff', 'max'), 최소_상관계수=('corr', 'min'), 배율=('best_scale', 'mean')).reset_index()
        st.dataframe(sm, hide_index=True, width='stretch')
        st.caption(B.get('note', '') + ' · 판정: 형상 상관 0.999 이상으로 일치, 크기 1~3%·국소 최대 5% 차이는 원인 미규명(정규화·화소 스펙트럼·조명 표본 가중 후보).')
    if C:
        st.subheader('3. 격자 수렴 (81 px → 161 px)')
        g = pd.DataFrame([dict(패턴=k, 개선_81px=v['gain_81'], 개선_161px=v['gain_161'], 같은_방향=v['same_sign']) for k, v in C['ilt_gain_81'].items()])
        st.dataframe(g, hide_index=True, width='stretch')
        st.caption(f"IoU 최대 변화 {C['max_abs_iou_change']:.3f} · ILT 개선 방향은 모든 패턴에서 격자와 무관")
    if F:
        st.subheader('4. 불확도 · 민감도')
        mc = pd.DataFrame([dict(패턴=x['pattern'], 상태={'before': '보정 없음', 'after_edge': '경계 보정', 'after_optimize': '픽셀 ILT'}[x['state']],
                                기준=x['iou_nominal'], 평균=x['iou_mean'], 하한=x['iou_mean'] - 2 * x['iou_std'], 상한=x['iou_mean'] + 2 * x['iou_std']) for x in F['mc']])
        base = {'mark': {'type': 'point', 'filled': True, 'size': 70}, 'encoding': {'x': {'field': '상태', 'type': 'nominal', 'title': None, 'sort': ['보정 없음', '경계 보정', '픽셀 ILT']},
                'y': {'field': '평균', 'type': 'quantitative', 'title': 'IoU (평균 ± 2σ)', 'scale': {'domain': [0.4, 1.0]}}, 'color': {'field': '상태', 'type': 'nominal', 'legend': None}}}
        spec = {'facet': {'field': '패턴', 'type': 'nominal', 'title': None}, 'columns': 5,
                'spec': {'layer': [{'mark': {'type': 'rule', 'strokeWidth': 2}, 'encoding': {'x': base['encoding']['x'], 'y': {'field': '하한', 'type': 'quantitative', 'scale': {'domain': [0.4, 1.0]}}, 'y2': {'field': '상한'}, 'color': base['encoding']['color']}}, base],
                         'width': 120, 'height': 200}}
        st.vega_lite_chart(mc, spec)
        sig = pd.DataFrame([dict(패턴=k, 평균_개선=v['mean_gain'], 개선된_표본_비율=v['frac_samples_improved'], 유의=v['significant']) for k, v in F['ilt_significance'].items()])
        st.dataframe(sig, hide_index=True, width='stretch')
        sens = pd.DataFrame(F['sensitivity']); sens['최대_하락'] = sens[['iou_low', 'iou_high']].rsub(sens['iou_nominal'], axis=0).max(axis=1)
        tbl = sens.assign(상태=sens['state'].str.replace('after_', '')).pivot_table(index='상태', columns='factor', values='최대_하락', aggfunc='mean')
        tbl = tbl.rename(columns=dict(dose='노광량 ±5%', focus='초점 ±60 nm', ds='조명 σ ±0.02', tf='임계값 ±5%', bias='마스크 경계 ±2 nm'))
        st.write('**요인별 IoU 최대 하락 (패턴 평균, 한 번에 한 요인)**'); st.dataframe(tbl.round(3), width='stretch')
        st.caption(F.get('note', ''))
    _v12b(R)
    if rep.is_file():
        with st.expander('검증 결과 요약 문서 (VALIDATION_REPORT.md)'):
            st.markdown(rep.read_text(encoding='utf-8'))


# ---------------------------------------------------------------- v12: ICCAD13 벤치마크
METHOD_KO = {'none': '보정 없음', 'simpleilt_20': 'OpenILT SimpleILT 20회', 'simpleilt_60': 'OpenILT SimpleILT 60회',
             'maskstudio_20': 'MaskStudio 20회', 'maskstudio_60': 'MaskStudio 60회'}


def _bench(app_dir):
    import json
    R = app_dir.parent / 'benchmark' / 'iccad13' / 'results'
    files = sorted(R.glob('M1_test*.json'), key=lambda p: int(p.stem.replace('M1_test', '')))
    if not files:
        return _missing('benchmark/iccad13/results', 'python benchmark/iccad13/run.py')
    recs = [json.loads(p.read_text()) for p in files]
    extra = _jload(R / 'extra_simpleilt60.json') or {}
    rows = []
    for r in recs:
        ms = dict(r['methods'])
        if str(r['testcase']) in extra:
            ms['simpleilt_60'] = extra[str(r['testcase'])]
        for k, v in ms.items():
            rows.append(dict(클립=f"M1_test{r['testcase']}", 방법=METHOD_KO.get(k, k), key=k, L2=v['L2'], PVBand=v['PVBand'], EPE=v['EPE'], 초=v['seconds']))
    df = pd.DataFrame(rows)
    st.markdown('**ICCAD 2013 마스크 최적화 벤치마크** — 실제 M1 배선 클립 10개. 리소그래피 모델과 평가 코드는 OpenILT(MIT) 것을 수정 없이 사용하고, '
                '최적화 방법만 바꿔 같은 지표(L2·PVBand·EPE, 낮을수록 좋음)로 비교합니다. 최적화 512×512(4 nm/px), 평가 2048×2048.')
    avg = df.groupby(['key', '방법'])[['L2', 'PVBand', 'EPE', '초']].mean().reset_index()
    order = [k for k in ['none', 'simpleilt_20', 'maskstudio_20', 'simpleilt_60', 'maskstudio_60'] if k in set(avg['key'])]
    avg = avg.set_index('key').loc[order].reset_index()
    st.dataframe(avg.drop(columns='key').round(1), hide_index=True, width='stretch')
    piv = df.pivot_table(index='클립', columns='key', values='L2', aggfunc='first')
    pvb = df.pivot_table(index='클립', columns='key', values='PVBand', aggfunc='first')
    pairs = [('maskstudio_20', 'simpleilt_20'), ('maskstudio_60', 'simpleilt_60'), ('maskstudio_60', 'simpleilt_20')]
    c = st.columns(len(pairs))
    for col, (a, b) in zip(c, pairs):
        if a in piv and b in piv:
            win = int(((piv[a] + pvb[a]) < (piv[b] + pvb[b])).sum())
            col.metric(f"{METHOD_KO[a]} vs {METHOD_KO[b]}", f"{win} / {len(piv)} 클립 우세", f"L2 {(piv[a].mean() / piv[b].mean() - 1) * 100:+.1f}% · PVB {(pvb[a].mean() / pvb[b].mean() - 1) * 100:+.1f}%", delta_color='inverse')
    spec = {'mark': {'type': 'bar'}, 'encoding': {'x': {'field': '클립', 'type': 'nominal', 'sort': [f'M1_test{i}' for i in range(1, 11)], 'title': None},
            'xOffset': {'field': '방법'}, 'y': {'field': 'L2', 'type': 'quantitative', 'title': 'L2 (낮을수록 좋음)'}, 'color': {'field': '방법', 'type': 'nominal'}}, 'height': 260}
    st.vega_lite_chart(df[df['key'] != 'none'], spec)
    st.caption('판정 원칙: 같은 반복 수끼리 비교합니다(20 vs 20, 60 vs 60). 20회에서는 MaskStudio 방식이 SimpleILT보다 나빴고, 이 결과도 그대로 표시합니다. '
               '참고용 공개 수치(NVIDIA arXiv 2411.07311, GPU·다른 설정, ICCAD13 평균): A2-ILT MSE 36,622 / PV 50,157, MultiILT 27,174 / 39,873 — 설정이 달라 직접 순위 비교에는 쓰지 않습니다.')


def _v12b(R):
    """신뢰성 보강(suite2) 결과: 있으면 표시."""
    G, H, I, J = (_jload(R / f) for f in ('G_edge_margin.json', 'H_independent_ablation.json', 'I_subpixel_meef.json', 'J_mc_convergence.json'))
    if not any((G, H, I, J)):
        st.info('신뢰성 보강 검증(가장자리 영향권·독립 계산기 원인 소거·MEEF·몬테카를로 수렴)은 아직 실행 전입니다 — app/validation/suite2.py')
        return
    st.subheader('5. 신뢰성 보강')
    if G:
        mg = G['safe_margin_px']; minpat = min(p['min_edge_distance_px'] for p in G['patterns'])
        c = st.columns(4)
        for col, tol in zip(c, ('0.05', '0.02', '0.01')):
            col.metric(f'광도 편차 ≤ {float(tol) * 100:g}% 영역', f"가장자리에서 {mg.get(tol)} px 이상", '패턴 모두 포함' if G['verdict'].get(tol) else '일부 패턴이 영향권')
        c[3].metric('패턴과 가장자리 최소 거리', f'{minpat} px')
    if H:
        df = pd.DataFrame([{k: v for k, v in c.items() if k != 'per_pattern'} for c in H['cases']])
        st.write('**독립 계산기 원인 소거** (최대 상대차, 낮을수록 일치)'); st.dataframe(df.round(4), hide_index=True, width='stretch')
        b = H['best']; st.caption(f"가장 잘 맞는 조합: NA {b['NA']} · 조명점 {b['source']} · 격자 {b['dx']} · sinc {b['pixel_sinc']} → {b['worst_rel_diff']:.4f}")
    if I:
        df = pd.DataFrame([dict(패턴=c['pattern'], 상태={'before': '보정 없음', 'after_edge': '경계 보정', 'after_optimize': '픽셀 ILT'}[c['state']],
                                MEEF_중앙값=c['meef_median'], MEEF_최대=c['meef_max'], 아화소_CD오차_평균_nm=c['subpixel_cd_abs_error_mean_nm'],
                                아화소_CD오차_최대_nm=c['subpixel_cd_abs_error_max_nm']) for c in I['cases']])
        st.write('**아화소 CD와 MEEF** (MEEF 1 = 마스크 오차가 그대로 전달, 1 초과 = 증폭)'); st.dataframe(df.round(3), hide_index=True, width='stretch')
        st.caption(I.get('note', ''))
    L, M_, N_ = (_jload(R / f) for f in ('L_domain_clear.json', 'M_domain_reeval.json', 'N_domain_reopt.json'))
    if L:
        st.write('**계산 영역 확장과 여백 규칙** — 화소 9 nm 유지, 영역만 확장 · 원래 패턴 영역(81×81)의 투명 마스크 광도 편차')
        st.dataframe(pd.DataFrame(L['cases'])[['canvas_px', 'canvas_nm', 'core81_max_dev', 'pattern_zone_max_dev']].round(4), hide_index=True, width='stretch')
        g = L['guard_rule']; st.caption(f"여백 규칙: 계산 영역 {g['min_canvas_px_for_1pct']} px 이상(패턴 영역 바깥 여백 {g['margin_px']} px)이면 편차 1% 이하")
    if M_:
        sm = M_['summary']
        c = st.columns(3)
        c[0].metric('결론 유지 (개선 방향)', f"{sm['conclusion_kept']} / {sm['n']}")
        c[1].metric('ILT 평균 개선 (81 px → 넓은 영역)', f"{sm['ilt_gain_big_mean']:+.3f}", f"{sm['ilt_gain_big_mean'] - sm['ilt_gain_81_mean']:+.3f}")
        c[2].metric('경계 보정 평균 개선', f"{sm['edge_gain_big_mean']:+.3f}", f"{sm['edge_gain_big_mean'] - sm['edge_gain_81_mean']:+.3f}")
        st.caption(M_.get('note', ''))
    if N_:
        st.write('**넓은 영역(161 px)에서 ILT 재최적화** — 최저 노광량 IoU')
        st.dataframe(pd.DataFrame(N_['rows'])[['pattern', 'before_worst', 'old_mask_worst', 'reopt_worst', 'gain_old_mask', 'gain_reopt', 'seconds']].round(3), hide_index=True, width='stretch')
    K = _jload(R / 'K_boundary_cause.json')
    if K:
        kd = pd.DataFrame(K['cases']).groupby('NA').max(numeric_only=True).reset_index()
        st.write('**독립 계산기 차이의 원인 확인** — 가장자리를 뺀 안쪽만 비교 / TorchLitho 광도를 투명 마스크 광도로 평탄화한 뒤 비교')
        st.dataframe(kd.round(4), hide_index=True, width='stretch'); st.caption(K.get('note', ''))
    if J:
        df = pd.DataFrame([dict(패턴=k, 평균_개선=v['mean_gain'], 신뢰하한_95=v['ci95_low'], 개선_표본_비율=v['frac_improved']) for k, v in J['significance'].items()])
        st.write(f"**몬테카를로 수렴** ({J['samples']}표본, 다른 난수)"); st.dataframe(df.round(3), hide_index=True, width='stretch')
