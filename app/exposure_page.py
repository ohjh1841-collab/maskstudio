"""조명 실험실: Exposure Studio 3.0 (김찬영 개발, 인수인계)을 MaskStudio 안에서 실행하는 화면.

원본 exposure/ 폴더의 계산·저장 코드(core, research_core, worker, jobs, views 등)는 수정하지 않고 그대로 사용한다.
이 파일은 원본 exposure app.py의 화면 부분만 옮긴 것이며, 바뀐 점은 다음뿐이다.
  - set_page_config, 독립 사이드바, 소개(홈) 화면 제거 → MaskStudio 사이드바 안의 메뉴 하나로 동작
  - 프로젝트 경로(ROOT)는 MaskStudio 사이드바의 TorchLitho 경로를 그대로 사용
  - '저장 결과 연결'은 경로 직접 입력 대신 MaskStudio 실험 목록에서 선택 (결과 분석의 '이 마스크로 조명 비교' 버튼과 연결)
  - 세션 키 이름 앞에 expo_ 를 붙여 MaskStudio 화면과 충돌하지 않게 함
  - MaskStudio의 jobs.py와 이름이 겹치므로 exposure/jobs.py는 'expo_jobs'라는 이름으로 불러옴
"""
from pathlib import Path
from datetime import datetime
import sys, math, importlib.util
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

EXPO = Path(__file__).resolve().with_name('exposure')
# MaskStudio 폴더에 'replay/'(화면 자원 폴더)가 있어 exposure의 replay.py와 이름이 겹친다.
# exposure 모듈을 불러오는 동안만 exposure 폴더를 검색 경로 맨 앞에 두고, 끝나면 원래대로 돌린다.
sys.path.insert(0, str(EXPO))
try:
    for _name in ('core', 'research_core', 'replay', 'views', 'live'):
        _m = sys.modules.get(_name)
        if _m is not None and not str(getattr(_m, '__file__', '') or '').startswith(str(EXPO)):
            del sys.modules[_name]                     # 다른 위치에서 같은 이름으로 불러온 것이 있으면 버림
    from core import pattern, read_input, binary, preview_source, write_json, digest   # noqa: E402  (exposure/core.py)
    from research_core import VERSION, FOCUS, candidates, validate_source              # noqa: E402
    from views import image, results                                                   # noqa: E402
    from live import live_html                                                          # noqa: E402
finally:
    sys.path.remove(str(EXPO))

_spec = importlib.util.spec_from_file_location('expo_jobs', EXPO / 'jobs.py')
expo_jobs = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(expo_jobs)
launch, get_active, read_json = expo_jobs.launch, expo_jobs.get_active, expo_jobs.read_json

SUBPAGES = ['조명 설계', '결과 분석', '실험 기록', '연구 노트']
_SKIP_CSS = ('.stApp', 'html,body', '[data-testid="stSidebar"]', '[data-testid="stHeader"]', '.block-container')


def _css():
    """Exposure 전용 클래스만 적용 (MaskStudio 전체 배경·사이드바·폭 규칙은 건너뜀)."""
    keep = [ln for ln in (EXPO / 'style.css').read_text(encoding='utf-8').splitlines() if not ln.strip().startswith(_SKIP_CSS)]
    st.markdown('<style>' + '\n'.join(keep) + '</style>', unsafe_allow_html=True)


def _uploaded(file, is_mask=False):
    if file.name.lower().endswith('.csv'):
        return binary(np.loadtxt(file, delimiter=','))
    im = Image.open(file).convert('RGBA')
    if is_mask and im.size != (81, 81):
        raise ValueError('고정 마스크 PNG는 정확히 81×81이어야 합니다.')
    bg = Image.new('RGBA', im.size, (0, 0, 0, 255)); bg.alpha_composite(im)
    return (np.asarray(bg.convert('L').resize((81, 81), Image.Resampling.NEAREST)) >= 128).astype(np.float32)


def _submit(store, root, config, arrays):
    if arrays['main'][0].sum() in (0, 6561):
        raise ValueError('목표에 흰색과 검은색이 모두 필요합니다.')
    trainhash = [digest(arrays[x['id']][0]) for x in config['patterns']]
    if len(set(trainhash)) != len(trainhash):
        raise ValueError('탐색에 같은 목표 패턴이 중복되어 있습니다. 추가 패턴을 변경하세요.')
    if config.get('holdout') and digest(arrays[config['holdout']['id']][0]) in trainhash:
        raise ValueError('검증용 패턴은 탐색에 사용한 패턴과 달라야 합니다.')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out = store / ('exp_' + stamp); out.mkdir(parents=True, exist_ok=False)
    config.update(version=VERSION, root=str(root), out=str(out), created=datetime.now().isoformat())
    for pid, (t, m) in arrays.items():
        np.save(out / (pid + '_target.npy'), binary(t)); np.save(out / (pid + '_mask.npy'), binary(m))
    write_json(out / 'config.json', config); launch(out); st.session_state['expo_selected'] = str(out)


def _ms_name(p):
    return p.parent.name if p.name == 'result' else p.name


def render(root, ms_folders):
    root = Path(root); store = root / 'results' / 'exposure_studio_v02'
    _css()
    if '_expo_next' in st.session_state:
        st.session_state['expo_sub'] = st.session_state.pop('_expo_next')
    if st.session_state.get('expo_link'):
        st.session_state.setdefault('expo_sub', '조명 설계')
    sub = st.radio('조명 실험실 메뉴', SUBPAGES, horizontal=True, key='expo_sub', label_visibility='collapsed')
    active, state = get_active()
    st.caption('FIXED MASK · VARIABLE LIGHT — 마스크를 고정하고 조명과 공정 변화의 영향을 비교합니다. (Exposure Studio 3.0 · 김찬영 개발)'
               + ('  ·  조명 실험 진행 중' if state.get('state') in ('queued', 'running') else ''))
    if sub == '조명 설계':
        _design(root, store, ms_folders, state)
    elif sub in ('결과 분석', '실험 기록'):
        _library(store, sub)
    else:
        st.markdown((EXPO / 'RESEARCH_KO.md').read_text(encoding='utf-8'))


def _design(root, store, ms_folders, state):
    busy = state.get('state') in ('queued', 'running')
    if busy:
        st.info('실험을 진행하고 있습니다. 설정은 완료 후 변경할 수 있습니다.')
    target = mask = None; origin = ''; mainname = '주 패턴'; mask_note = ''
    link = st.session_state.get('expo_link')
    with st.expander('패턴과 조명 설정', expanded=not busy):
        left, right = st.columns([1.05, 1], gap='large')
        with left:
            st.subheader('목표 패턴')
            methods = ['MaskStudio 실험 결과', '예시 패턴', '파일 업로드']
            kw = {} if 'expo_method' in st.session_state else {'index': 0 if link or ms_folders else 1}
            method = st.radio('입력 방법', methods, horizontal=True, disabled=busy, key='expo_method', **kw)
            folder = None
            try:
                if method == '예시 패턴':
                    name = st.selectbox('예시', ['평행선', '십자', 'L자', '콘택트'], disabled=busy, key='expo_preset')
                    target = pattern(name); origin = 'preset:' + name; mainname = name
                elif method == '파일 업로드':
                    file = st.file_uploader('목표 PNG / 0·1 CSV', type=['png', 'csv'], disabled=busy, key='expo_target_file')
                    if file:
                        target = _uploaded(file); origin = file.name; mainname = file.name
                else:
                    if not ms_folders:
                        raise ValueError('MaskStudio 실험 결과가 없습니다. 설계 작업실에서 먼저 실험을 실행하세요.')
                    idx = next((i for i, p in enumerate(ms_folders) if str(p) == link), 0)
                    folder = st.selectbox('MaskStudio 실험', ms_folders, index=idx, format_func=_ms_name, disabled=busy, key='expo_ms_folder')
                    target = read_input(folder / 'target.csv'); origin = str(folder); mainname = _ms_name(folder)
                    meta = read_json(folder / 'settings.json', {})
                    if meta.get('coordinate_version') not in (None, 'pixel_spectrum_yx_to_xy_v1'):
                        raise ValueError('지원하지 않는 좌표 규약의 결과입니다.')
                    src = (meta.get('optics') or {}).get('source', 'annular')
                    if src != 'annular':
                        st.warning(f'이 실험은 {src} 조명에서 만든 마스크입니다. 비교 기준(환형)과 조건이 다릅니다.')
                kinds = (['MaskStudio 최종 마스크'] if folder is not None else []) + ['목표와 같은 마스크', '마스크 파일 업로드']
                kind = st.selectbox('고정할 마스크', kinds, disabled=busy, key='expo_mask_kind_' + str(methods.index(method)))
                if target is not None:
                    if kind == '목표와 같은 마스크':
                        mask = target.copy()
                    elif kind == 'MaskStudio 최종 마스크':
                        path = next((p for p in (folder / 'best_binary_mask.csv', folder / 'fixed_mask.csv') if p.exists()), None)
                        if path is None:
                            raise ValueError('best_binary_mask.csv 또는 fixed_mask.csv가 없습니다.')
                        mask = read_input(path); origin += ' | mask=' + path.name
                        mask_note = '마스크 지문 ' + digest(mask)[:12]
                    else:
                        mf = st.file_uploader('고정 마스크 · 81×81 PNG / 0·1 CSV', type=['png', 'csv'], disabled=busy, key='expo_mask_file')
                        if mf:
                            mask = _uploaded(mf, True)
                    for col, a, caption in zip(st.columns(2), [target, mask], ['목표 패턴', '고정 마스크']):
                        with col:
                            if a is not None:
                                image(a, caption)
                    if mask_note:
                        st.caption(mask_note + ' · MaskStudio 결과 폴더의 마스크를 변환 없이 그대로 사용합니다.')
            except Exception as e:
                st.error(str(e)); target = mask = None
        with right:
            st.subheader('실험 목적')
            mode_label = st.radio('조명 탐색', ['기본 비교 · 6개', '확장 탐색 · 18개', '직접 설계 · 기준과 비교'], disabled=busy, key='expo_mode')
            mode = {'기본 비교 · 6개': 'standard', '확장 탐색 · 18개': 'expanded', '직접 설계 · 기준과 비교': 'custom'}[mode_label]
            custom = None
            if mode == 'custom':
                shape = st.selectbox('조명 형태', ['환형', '두 방향', '네 방향'], disabled=busy, key='expo_shape')
                if shape in ('환형', '두 방향'):
                    inner, outer = st.slider('내부 / 외부 σ', 0., .95, (.6, .8), .05, disabled=busy, key='expo_sigma')
                    custom = dict(Shape='annular' if shape == '환형' else 'dipolecirc', SigmaIn=inner, SigmaOut=outer)
                    if shape == '두 방향':
                        angle = st.slider('회전각 (°)', -90, 90, 0, 15, disabled=busy, key='expo_rot2')
                        opening = st.slider('개방각 매개변수 (°)', 10, 80, 30, 5, disabled=busy, key='expo_open')
                        custom.update(RotateAngle=math.radians(angle), OpenAngle=math.radians(opening))
                else:
                    center = st.slider('극 중심 σ', .2, .8, .65, .05, disabled=busy, key='expo_center')
                    radius = st.slider('극 반경 σ', .05, .3, .15, .05, disabled=busy, key='expo_radius')
                    angle = st.slider('회전각 (°)', -90, 90, 0, 15, disabled=busy, key='expo_rot4')
                    custom = dict(Shape='multipole', SigmaCenter=center, SigmaRadius=radius, PoleNumber=4, RotateAngle=math.radians(angle))
                try:
                    validate_source(custom)
                    with st.columns([1, 1, 1])[1]:
                        image(preview_source(custom), '조명 개념 미리보기', True)
                except Exception as e:
                    st.error(str(e)); custom = None
            robust = st.toggle('초점 변화까지 고려', value=True, disabled=busy, key='expo_robust')
            st.caption('초점 −40 / 0 / +40 nm에서 후보를 평가합니다.' if robust else '후보 선택은 초점 0에서 수행합니다. 선택 후 정밀 검증은 별도로 진행합니다.')
            st.markdown('**상대 노광량**　0.95 · 1.00 · 1.05')
            extras = []; hold = '사용 안 함'; objective = 'robust'; cutoff = .85
            with st.expander('고급 설정 · 다중 패턴 / 검증 / 선택 기준'):
                obj = st.radio('후보 선택 우선순위', ['최저 성능 우선', '정초점 평균 성능 우선'], disabled=busy, key='expo_obj')
                objective = 'robust' if obj == '최저 성능 우선' else 'nominal'
                extras = st.multiselect('추가 탐색 패턴 · 각 목표와 같은 마스크', ['평행선', '십자', 'L자', '콘택트'], max_selections=3, disabled=busy, key='expo_extras')
                hold = st.selectbox('선택에 쓰지 않는 검증용 패턴', ['사용 안 함', '평행선', '십자', 'L자', '콘택트'], disabled=busy, key='expo_hold')
                cutoff = st.slider('보고서의 표본 합격 IoU', .5, 1., .85, .01, disabled=busy, key='expo_cutoff')
                st.caption('추가 패턴을 넣으면 여러 패턴에서 공통으로 좋은 조명을 선택합니다. 검증용 패턴은 순위에 영향을 주지 않습니다.')
            title = st.text_input('실험 이름', value=('조명 비교 · ' + mainname) if target is not None else '조명 설계 실험', max_chars=80, disabled=busy, key='expo_title')
            valid = target is not None and mask is not None and (mode != 'custom' or custom is not None)
            n = len(candidates(mode, custom)) if mode != 'custom' or custom else 2
            st.caption(f'후보 {n}개 · 탐색 광학 계산 {n * (len(extras) + 1) * (3 if robust else 1)}회 + 기준 계산·재검증. 추가 패턴마다 계산량이 늘어납니다.')
            if st.button('조명 설계 실행 →', type='primary', width='stretch', disabled=busy or not valid, key='expo_run'):
                try:
                    items = [dict(id='main', name=mainname)]; arrays = {'main': (target, mask)}
                    for i, name in enumerate(extras):
                        pid = 'extra' + str(i); items.append(dict(id=pid, name=name)); a = pattern(name); arrays[pid] = (a, a.copy())
                    holdout = None
                    if hold != '사용 안 함':
                        holdout = dict(id='holdout', name=hold); a = pattern(hold); arrays['holdout'] = (a, a.copy())
                    _submit(store, root, dict(mode=mode, custom=custom, objective=objective, focus=FOCUS if robust else [0.], patterns=items,
                                              holdout=holdout, accept_iou=cutoff, title=title or '조명 실험', origin=origin), arrays)
                    st.session_state.pop('expo_link', None)
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

    @st.fragment(run_every=1 if busy else None)
    def monitor():
        out, s = get_active()
        if not out:
            return
        state_now = s.get('state'); st.divider()
        st.subheader('실험 관측실')
        st.caption('주 패턴의 광학 계산이 완료될 때마다 갱신됩니다. 화면 사이의 가상 계산값은 만들지 않습니다.')
        freeze = st.toggle('화면 고정 · 계산은 계속', key='expo_freeze_live')
        dose = st.slider('표시할 상대 노광량 · 후보 선택에는 영향 없음', .90, 1.10, 1., .005, key='expo_live_dose')
        animate = not st.checkbox('화면 전환 효과 줄이기', key='expo_reduce_live')
        live_key = 'expo_live_snapshot_' + str(out)
        if not freeze or live_key not in st.session_state:
            snapshot = read_json(out / 'live.json', {})
            if snapshot:
                st.session_state[live_key] = snapshot
        snapshot = st.session_state.get(live_key)
        if snapshot:
            components.html(live_html(snapshot, dose, animate), height=440, scrolling=True)
            st.caption('마지막 완료 표본을 표시합니다. 강도 색상은 기준 이미지의 최대 강도로 고정하며, 표시 범위를 넘는 값은 포화됩니다.')
        else:
            st.info('기준 계산을 준비하고 있습니다. 첫 조명 계산이 완료되면 실제 결과가 나타납니다.')
        progress = read_json(out / 'progress.json', {})
        if progress.get('trajectory'):
            last = progress['trajectory'][-1]
            a, b, c = st.columns(3)
            a.metric('평가 완료 후보', str(len(progress['trajectory'])))
            b.metric('현재 선택 후보 · 최저 IoU', f"{last['best_worst']:.4f}")
            c.metric('현재 선택 후보 · 정초점 평균', f"{last['best_nominal']:.4f}")
        if state_now in ('running', 'queued'):
            st.progress(min(s.get('completed', 0) / max(s.get('total', 1), 1), 1), text=s.get('message', '준비 중'))
            st.caption(f"광학 계산 {s.get('calls', 0)}회 · 캐시 재사용 {s.get('cache_hits', 0)}회 · {s.get('elapsed', 0):.0f}초")
            if st.button('현재 계산 후 일시정지', key='expo_pause'):
                (out / 'STOP').touch(); st.info('현재 광학 계산을 마치고 일시정지합니다.')
        elif state_now == 'complete':
            if busy:
                st.rerun()
            st.success('조명 설계와 정밀 검증을 완료했습니다.')
            st.session_state['expo_selected'] = str(out)
            if st.button('결과 분석으로 이동 →', type='primary', key='expo_open_result'):
                st.session_state['_expo_next'] = '결과 분석'; st.rerun()
        elif state_now in ('error', 'stopped', 'interrupted'):
            if busy:
                st.rerun()
            st.warning(s.get('message', '실행이 중단되었습니다.'))
            a, b = st.columns(2)
            if a.button('완료된 계산에서 이어하기', key='expo_resume'):
                try:
                    launch(out); st.rerun()
                except Exception as e:
                    st.error(str(e))
            if b.button('이 실행 화면 닫기', key='expo_dismiss'):
                (EXPO / 'active.json').unlink(missing_ok=True); st.rerun()
            if (out / 'worker.log').exists():
                with st.expander('진단 로그'):
                    st.code((out / 'worker.log').read_text(encoding='utf-8', errors='replace')[-16000:])
    monitor()


def _library(store, sub):
    folders = sorted(store.glob('exp_*/summary.json'), reverse=True) if store.exists() else []
    if not folders:
        st.info('아직 완료된 조명 실험이 없습니다. 조명 설계에서 첫 실험을 시작하세요.'); return
    index = next((i for i, p in enumerate(folders) if str(p.parent) == st.session_state.get('expo_selected')), 0)
    selected = st.selectbox('실험 선택', folders, index=index,
                            format_func=lambda p: (read_json(p, {}).get('config', {}).get('title', '실험') + ' · ' + p.parent.name), key='expo_history_select')
    out = selected.parent; report = read_json(selected)
    if sub == '결과 분석':
        cfg = report.get('config', {})
        if cfg.get('origin'):
            st.caption('입력 출처: ' + str(cfg['origin']))
        results(out, report); return
    col1, col2 = st.columns(2)
    if col1.button('선택한 결과 분석', type='primary', key='expo_lib_open'):
        st.session_state['expo_selected'] = str(out); st.session_state['_expo_next'] = '결과 분석'; st.rerun()
    if (out / 'report.html').exists():
        col2.download_button('실험 보고서 다운로드', (out / 'report.html').read_bytes(), file_name=out.name + '.html', mime='text/html', key='expo_lib_html')
    rows = []
    for p in folders:
        r = read_json(p, {})
        try:
            rows.append(dict(실험=r['config']['title'], 시간=p.parent.name, 조명=r['selected'],
                             최저_IoU=round(next(c['worst'] for c in r['candidates'] if c['id'] == r['selected']), 4)))
        except (KeyError, StopIteration, TypeError):
            pass
    st.dataframe(rows, hide_index=True, width='stretch')
