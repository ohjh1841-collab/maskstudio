from pathlib import Path
import io, json, os, re, subprocess, sys, tempfile, zipfile
from html import escape
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from analysis_core import PATTERNS, make_pattern, audit_arrays
from geometry_metrics import calculate_epe, calculate_cd, calculate_epe_map
from comparison_view import initial_output, comparison_png
from tool_views import input_preflight,show_inspector,compare_versions
from process_views import process_lab
from layout_views import layout_lab

st.set_page_config(page_title='Mask Studio 11 · 마스크와 빛을 함께 설계', page_icon='◈', layout='wide',initial_sidebar_state='auto')
from visuals import LOGO, header
st.markdown('<style>'+Path(__file__).with_name('design.css').read_text(encoding='utf-8')+'</style>',unsafe_allow_html=True)

# The entry page is a self-contained component. Only explicit actions enter the workbench.
import streamlit.components.v1 as entry_components
from replay_data import replay, home_example
HOME=entry_components.declare_component('maskstudio_home',path=str(Path(__file__).parent/'home'))
if st.session_state.get('entry_view','home')=='home':
    st.markdown("""<style>
    [data-testid="stSidebar"],[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stSidebarCollapsedControl"]{display:none!important}
    .block-container{padding:0!important;max-width:none!important} [data-testid="stMain"]{overflow:hidden!important}
    [data-testid="stVerticalBlock"]{gap:0!important} iframe[title*="maskstudio_home"]{height:100dvh!important;width:100%!important;display:block;border:0}
    [data-testid="stElementContainer"]:has(iframe[title*="maskstudio_home"]){height:100dvh!important}
    </style>""",unsafe_allow_html=True)
    patterns=[dict(name=n,pixels=make_pattern(n).ravel().tolist()) for n in PATTERNS]
    entry=HOME(pixels=make_pattern('십자형').ravel().tolist(),patterns=patterns,example=home_example(),key='motion_home',default=None)
    if entry and entry.get('commit')!=st.session_state.get('entry_commit'):
        action=entry.get('action')
        if action in ('start','library'):
            st.session_state['entry_commit']=entry['commit']
            st.session_state['entry_view']='workspace'
            st.session_state['workspace_nav']='설계 작업실' if action=='start' else '작업 보관함'
            if entry.get('preset') in PATTERNS:st.session_state['entry_preset']=entry['preset']
            st.rerun()
    st.stop()



def read_summary(p):
    return json.loads((p/'summary.json').read_text(encoding='utf-8-sig'))


def selection_caption(summary):
    """Initial masks are already binary and legitimately have no threshold."""
    candidate = summary.get('candidate')
    threshold = summary.get('mask_threshold')
    if threshold is None:
        threshold_text = ('해당 없음 · 초기 이진 마스크'
                          if candidate == 'initial' else '해당 없음 · 경계 이진 보정' if summary.get('mode')=='edge' else '기록 없음')
    else:
        threshold_text = f'{float(threshold):.2f}'
    resist = summary.get('fixed_resist_threshold')
    resist_text = '기록 없음' if resist is None else f'{float(resist):.6f}'
    iteration = summary.get('iteration')
    iteration_text = '기록 없음' if iteration is None else str(iteration)
    return (f'선택 반복 {iteration_text} · 마스크 이진화 {threshold_text}'
            f' · 출력 고정 임계값 {resist_text}')


def image2d(a):
    a=np.asarray(a).squeeze()
    if a.ndim!=2 or not np.isfinite(a).all():
        raise ValueError('유효한 2차원 이미지가 필요합니다.')
    return a


def load_array(p, name):
    return image2d(np.loadtxt(p/name,delimiter=','))


def picture(a):
    return Image.fromarray((np.clip(a,0,1)*255).astype('uint8')).resize((486,486),Image.Resampling.NEAREST)


def metrics(pred,target):
    pred=pred>.5; target=target>.5
    union=np.logical_or(pred,target).sum()
    return float(np.logical_and(pred,target).sum()/max(1,union)),int((target & ~pred).sum()),int((pred & ~target).sum())


def bundle(p):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(p.iterdir()):
            if f.is_file(): z.write(f,f.name)
    return b.getvalue()


# v12-web: 저장소 안에 src/models/litho가 있으면 저장소 루트를 TorchLitho 프로젝트 경로로 사용 (클라우드 배포용)
_REPO_ROOT=Path(__file__).resolve().parent.parent
_DEFAULT_ROOT=_REPO_ROOT if (_REPO_ROOT/'src/models/litho').is_dir() else Path.home()/'TorchLitho'

with st.sidebar:
    if st.button('← 첫 화면',key='back_home'):
        st.session_state['entry_view']='home';st.rerun()
    st.markdown('<div class="ms-brand">'+LOGO+'<div><div class="ms-word">Mask Studio</div><div class="ms-brand-sub">PRECISION THROUGH DESIGN</div></div></div><div class="rail-label">WORKSPACE / 10</div>',unsafe_allow_html=True)
    st.divider()
    page=st.radio('워크스페이스',['설계 작업실','결과 분석','조명 실험실','연구 검증','포토 실험실','레이아웃 연동','실험 기록','작업 보관함'],label_visibility='collapsed',key='workspace_nav')  # v11: 조명 실험실·연구 검증 추가
    st.divider()
    st.markdown('<div class="rail-label">PROJECT / CONNECTION</div>',unsafe_allow_html=True)
    with st.expander('프로젝트 경로'):
        root=Path(st.text_input('TorchLitho 프로젝트',os.environ.get('MASKSTUDIO_ROOT',str(_DEFAULT_ROOT)),key='project_root')).expanduser()
    connected=(root/'src/models/litho').is_dir()
    st.markdown('<div class="connection '+('' if connected else 'off')+'"><i></i>'+('프로젝트 폴더 연결됨' if connected else '프로젝트 경로 확인 필요')+'</div>',unsafe_allow_html=True)
    st.caption('프로젝트 경로 연결 · 계산 시 엔진 확인')
    with st.expander('고정 광학 조건'):
        st.write('파장 193.368 nm · NA 1.35')
        st.write('Annular 0.6–0.8 · Vector Abbe')
        st.write('81 × 81 격자 · 초점 0')
    st.caption('연구용 시뮬레이션 · 실제 공정 및 제조 가능성 인증은 포함하지 않습니다.')
    st.markdown('<div class="rail-footer">LOCAL / RESEARCH PROTOTYPE<br>DESIGNED FOR ITERATION.</div>',unsafe_allow_html=True)

folders=sorted([p for p in (root/'results').glob('fixed_*') if (p/'summary.json').is_file()]+[p/'result' for p in (root/'maskstudio_jobs').glob('job_*') if (p/'result/summary.json').is_file()],key=lambda p:p.parent.name if p.name=='result' else p.name,reverse=True)
st.markdown('<div class="workspace-heading"><span>MASK STUDIO / WORKSPACE</span><h1>'+escape(page)+'</h1></div>',unsafe_allow_html=True)


def results(p,key):
    s=read_summary(p); rows=s['metrics']; nom=next(r for r in rows if abs(r['dose']-1)<1e-6)
    kind=s.get('mode','optimize')
    st.info({'forward':'목표 마스크의 노광 계산 결과 · 자동 최적화를 수행하지 않았습니다.','manual':'사용자가 수정한 마스크의 노광 계산 결과 · 입력 마스크를 그대로 평가했습니다.','optimize':'자동 역설계 결과 · 평가 후보에서 선택한 마스크입니다.','edge':'연구용 경계 스트립 보정 결과 · 상용 OPC 재현이 아닙니다.'}.get(kind,'저장된 실험 결과'))
    if s.get('stopped'):st.warning('중지 요청 후 평가가 완료된 최선 후보를 저장한 결과입니다.')
    if s.get('coordinate_version') == 'pixel_spectrum_yx_to_xy_v1':
        st.caption('확인된 픽셀 좌표 규약 적용')
        if (p/'orientation_check.png').exists():
            with st.expander('비대칭 F자 좌표 확인',expanded=False):
                st.image(str(p/'orientation_check.png'),width='stretch')
                st.caption('오른쪽 출력이 왼쪽 F자와 같은 방향인지 확인하세요. 이 그림은 방향 진단이며 물리 모델 정확도를 보증하지 않습니다.')
    else:
        st.warning('이전 좌표 규약으로 저장된 실험입니다. v04 결과와 성능 향상 수치를 직접 비교하지 마세요.')
    cards=st.columns(4)
    for col,label,value in zip(cards,['기준 노광량 IoU','저장된 노광량 표본 최저 IoU','누락 / 추가 픽셀','계산 시간'],[f"{nom['iou']:.4f}",f"{min(r['iou'] for r in rows):.4f}",f"{nom['missing']} / {nom['extra']}",f"{s.get('elapsed_seconds',0):.1f} s"]): col.metric(label,value)
    st.caption(f"{p.name} · {selection_caption(s)}")
    if kind in ('optimize','edge') and s.get('candidate') == 'initial':
        st.info('이번 실험은 초기 이진 마스크가 최종 후보로 선택되었습니다. '
                '평가한 후보 중 선택 기준(표본 최저 IoU, 동률이면 기준 노광량 IoU)을 '
                '넘는 후보가 없었으므로 초기 결과를 유지했습니다. '
                '초기 마스크에는 이진화 임계값이 적용되지 않습니다.')
    target=load_array(p,'target.csv');mask=load_array(p,'best_binary_mask.csv');printed=load_array(p,'best_printed_pattern.csv')
    before=None
    if (p/'initial_aerial_raw.csv').exists() and s.get('fixed_resist_threshold') is not None:
        before=initial_output(load_array(p,'initial_aerial_raw.csv'),s['fixed_resist_threshold'],target.shape)
    comparison_bytes=comparison_png(target,before,mask,printed,mode='optimize' if kind=='edge' else kind)
    if (p/'best_aerial_raw.csv').exists() and s.get('fixed_resist_threshold') is not None:
        check=audit_arrays(target,mask,printed,load_array(p,'best_aerial_raw.csv'),s['fixed_resist_threshold'])
        mismatch=check['saved_output_mismatch']
        if mismatch:
            st.error(f'저장 출력과 광학 이미지 재임계화 결과가 {mismatch}픽셀 다릅니다. 파일 구성을 확인하세요.')
        elif abs(check['iou']-float(nom['iou']))>1e-6 or check['missing']!=nom['missing'] or check['extra']!=nom['extra']:
            st.error('저장 요약 지표와 배열에서 다시 계산한 지표가 일치하지 않습니다.')
        else:
            st.success('저장 파일 일치 확인: 출력 재구성 및 IoU·누락·추가 지표 일치')
        st.caption(f"목표와 비교한 선택 마스크 변경 픽셀: {check['mask_changed_pixels']:,} / {target.size:,}")
    if s.get('baseline_metrics'):
        base=s['baseline_metrics'];bn=next(r for r in base if abs(r['dose']-1)<1e-6)
        a,b=st.columns(2)
        a.metric('초기 대비 기준 IoU 변화',f"{nom['iou']-bn['iou']:+.4f}")
        b.metric('초기 대비 표본 최저 IoU 변화',f"{min(r['iou'] for r in rows)-min(r['iou'] for r in base):+.4f}")
    
    # EPE 및 CD 분석
    st.subheader("EPE / CD 패턴 형상 분석")
    st.caption("기준 노광량 1.00의 출력 패턴을 평가합니다. 단위: pixel")

    epe = calculate_epe(target, printed)

    e1, e2 = st.columns(2)
    e1.metric(
        "Mean EPE (근사값)",
        f"{epe['mean_epe']:.2f} px"
        if epe["mean_epe"] is not None else "측정 불가"
    )
    e2.metric(
        "Max EPE (근사값)",
        f"{epe['max_epe']:.2f} px"
        if epe["max_epe"] is not None else "측정 불가"
    )

    st.markdown("**CD 선폭 측정**")

    c1, c2, c3 = st.columns(3)
    row = c1.number_input(
        "측정 행 (Y)",
        min_value=0,
        max_value=int(target.shape[0] - 1),
        value=int(target.shape[0] // 2),
        key="cd_row"
    )
    col = c2.number_input(
        "측정 열 (X)",
        min_value=0,
        max_value=int(target.shape[1] - 1),
        value=int(target.shape[1] // 2),
        key="cd_col"
    )
    direction = c3.selectbox(
        "측정 방향",
        ["horizontal", "vertical"],
        key="cd_direction"
    )

    cd = calculate_cd(target, printed, row, col, direction)

    if cd["cd_error"] is None:
        st.warning("해당 위치에서는 CD를 측정할 수 없습니다. 다른 위치를 선택하세요.")
    else:
        d1, d2, d3 = st.columns(3)
        d1.metric("목표 CD", f"{cd['target_cd']} px")
        d2.metric("출력 CD", f"{cd['printed_cd']} px")
        d3.metric(
            
            "CD Error",
            f"{cd['cd_error']:+d} px",
            delta=f"{cd['cd_error_percent']:+.1f}%",
            delta_color="off"
        )


    # 최적화 전후 EPE/CD 비교
    st.subheader("최적화 전후 EPE / CD 비교")

    if before is None:
        st.info(
            "최적화 전 출력 데이터가 없어 비교할 수 없습니다. "
            "initial_aerial_raw.csv와 레지스트 임계값을 확인하세요."
        )
    else:
        before_epe = calculate_epe(target, before)
        after_epe = calculate_epe(target, printed)

        before_cd = calculate_cd(target, before, row, col, direction)
        after_cd = calculate_cd(target, printed, row, col, direction)

        comparison_rows = []

        for label, key in [
            ("Mean EPE (px)", "mean_epe"),
            ("Max EPE (px)", "max_epe"),
        ]:
            old = before_epe[key]
            new = after_epe[key]

            comparison_rows.append({
                "평가 지표": label,
                "최적화 전": old,
                "최적화 후": new,
                "개선량": old - new if old is not None and new is not None else None
            })

        old_cd = before_cd["cd_error"]
        new_cd = after_cd["cd_error"]

        comparison_rows.append({
            "평가 지표": "CD 절대오차 (px)",
            "최적화 전": abs(old_cd) if old_cd is not None else None,
            "최적화 후": abs(new_cd) if new_cd is not None else None,
            "개선량": (
                abs(old_cd) - abs(new_cd)
                if old_cd is not None and new_cd is not None
                else None
            )
        })

        comparison_df = pd.DataFrame(comparison_rows)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

        st.caption(
            "개선량 = 최적화 전 오차 - 최적화 후 오차. "
            "양수이면 개선, 음수이면 악화입니다. "
            "EPE는 최근접 경계 거리 기반 근사값이며, "
            "CD는 선택한 위치에서 측정합니다."
        )

        # 최적화 전후 EPE Error Map
        st.subheader("최적화 전후 EPE Error Map")

        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize

        before_map = calculate_epe_map(target, before)
        after_map = calculate_epe_map(target, printed)

        valid_before = before_map[np.isfinite(before_map)]
        valid_after = after_map[np.isfinite(after_map)]

        if valid_before.size == 0 or valid_after.size == 0:
            st.warning("경계 데이터가 없어 EPE Error Map을 표시할 수 없습니다.")
        else:
            vmax = max(
                float(np.max(valid_before)),
                float(np.max(valid_after)),
                0.01
            )

            fig, axes = plt.subplots(1, 2, figsize=(11, 5))
            norm = Normalize(vmin=0, vmax=vmax)

            for ax, data, title in zip(
                axes,
                [before_map, after_map],
                ["Before Optimization", "After Optimization"]
            ):
                img = ax.imshow(
                    np.ma.masked_invalid(data),
                    cmap="turbo",
                    norm=norm,
                    interpolation="nearest"
                )
                ax.set_title(title)
                ax.set_xlabel("X (pixel)")
                ax.set_ylabel("Y (pixel)")

            fig.colorbar(
                img,
                ax=axes,
                label="Nearest-boundary distance (px)",
                shrink=0.75
            )

            st.pyplot(fig)
            plt.close(fig)

            st.caption(
                "두 그림은 동일한 색상 범위를 사용합니다. "
                "목표 패턴 경계에서 가장 가까운 출력 경계까지의 거리이며, "
                "실제 공정의 법선 방향 EPE와는 다른 근사 지표입니다."
            )



    
    t1,ti,t2,t3=st.tabs(['패턴 비교','클릭 정밀 탐색','노광량 탐색','학습 및 내보내기'])
    with t1:
        st.caption('두 출력은 모두 노광량 1.00배와 이 실험의 동일한 고정 출력 임계값으로 비교합니다.')
        cols=st.columns(4)
        panels=[(target,'01  목표 패턴','만들고 싶은 출력 모양'),
                (before,'02  보정 전 출력','목표와 동일한 마스크를 사용한 예측 출력'),
                (mask,'03  '+('수정 마스크' if kind=='manual' else '목표 마스크' if kind=='forward' else '선택된 마스크'),'직접 입력한 이진 마스크' if kind not in ('optimize','edge') else '최적화 후보 중 선택된 이진 마스크'),
                (printed,'04  계산 출력' if kind not in ('optimize','edge') else '04  보정 후 출력','세 번째 마스크를 사용한 예측 출력')]
        for index,(c,(array,label,description)) in enumerate(zip(cols,panels)):
            with c:
                with st.container(border=True):
                    st.markdown('**'+label+'**')
                    if array is None:
                        st.info('초기 광학 이미지가 저장되지 않은 실험입니다. 보정 전 출력을 재구성할 수 없습니다.')
                    else:
                        st.image(picture(array),width='stretch')
                    st.caption(description)
                    if index in (1,3) and array is not None:
                        v,m,e=metrics(array,target)
                        st.markdown(f'**IoU {v:.4f}**')
                        st.caption(f'누락 {m:,} · 추가 {e:,} 픽셀')
        st.download_button('4단계 비교 이미지 PNG 다운로드',comparison_bytes,file_name='comparison_4stage.png',mime='image/png',key=key+'fourstage')
        with st.expander('오차 지도와 좌우 비교',expanded=False):
            a,b=st.columns(2)
            rgb=np.ones((*target.shape,3),dtype=float)*.95
            rgb[(target>.5)&(printed>.5)]=[.20,.29,.43]
            rgb[(target>.5)&(printed<=.5)]=[.18,.38,.90]
            rgb[(target<=.5)&(printed>.5)]=[.94,.36,.25]
            a.image(Image.fromarray((rgb*255).astype('uint8')).resize((486,486),Image.Resampling.NEAREST),caption='파랑: 누락 · 주황: 추가 · 짙은 회색: 일치',width='stretch')
            with b:
                split=st.slider('왼쪽 목표 / 오른쪽 출력 경계',0,81,40,key=key+'split')
                mixed=printed.copy();mixed[:,:split]=target[:,:split]
                st.image(picture(mixed),caption='슬라이더로 비교 영역을 조절하세요',width='stretch')
    with ti:
        show_inspector(p,key+'_linked')
    with t2:
        raw_path=p/'best_aerial_raw.csv'
        if raw_path.exists() and s.get('fixed_resist_threshold') is not None:
            raw=load_array(p,'best_aerial_raw.csv'); threshold=float(s['fixed_resist_threshold'])
            dose=st.slider('노광량 배율',.90,1.10,1.00,.005,key=key+'dose',format='%.3f')
            pred=(raw*dose>=threshold).astype(float)
            iou,missing,extra=metrics(pred,target)
            left,right=st.columns([1,2])
            left.image(picture(pred),caption=f'노광량 {dose:.3f}배 · 예측 출력',width='stretch')
            with right:
                c=st.columns(3);c[0].metric('현재 IoU',f'{iou:.4f}');c[1].metric('누락',missing);c[2].metric('추가',extra)
                sweep=[]
                for d in np.linspace(.9,1.1,41):
                    v,m,e=metrics(raw*d>=threshold,target);sweep.append({'dose':round(float(d),3),'IoU':v,'누락':m,'추가':e})
                frame=pd.DataFrame(sweep)
                st.line_chart(frame.set_index('dose')[['IoU']],color='#156570')
                center=frame[(frame.dose>=.95)&(frame.dose<=1.05)]
                st.caption(f"±5% 구간 21개 표본 최저 IoU: {center.IoU.min():.4f}. 상단 카드는 저장된 평가 표본 기준으로, 이 값과 다를 수 있습니다.")
            st.info('저장된 광학 이미지에 노광량 배율을 적용한 탐색입니다. 새 광학 계산이나 초점 변화 시뮬레이션은 수행하지 않습니다.')
            st.download_button('노광량 표본 CSV',frame.to_csv(index=False).encode('utf-8-sig'),file_name='dose_exploration.csv',key=key+'dosecsv')
        else: st.info('저장된 광학 이미지 또는 출력 고정 임계값이 없어 노광량 탐색을 표시할 수 없습니다. 패턴 비교와 기존 평가 결과는 다른 탭에서 확인하세요.')
    with t3:
        with st.expander('마스크 변화 다시 보기',expanded=False):
            try:REPLAY(data=replay(p),key=key+'_replay',default=None)
            except (ValueError,OSError,KeyError,TypeError):st.caption('이 실험의 중간 마스크를 불러올 수 없습니다.')
        training=p/'training.csv'
        if training.exists():
            frame=pd.read_csv(training)
            if {'iteration','loss'}.issubset(frame):
                st.markdown('**경계 보정 목적값 · 1 − 표본 최저 IoU**' if kind=='edge' else '**최적화 손실**');st.line_chart(frame.set_index('iteration')[['loss']],color='#156570')
        if (p/'candidates.csv').exists():
            with st.expander('후보별 성능·마스크 변화 진단',expanded=True):
                candidates=pd.read_csv(p/'candidates.csv')
                if {'candidate','dose','iou'}.issubset(candidates.columns):
                    overview=candidates.groupby('candidate',sort=False)['iou'].agg(['min','mean']).rename(columns={'min':'표본 최저 IoU','mean':'표본 평균 IoU'})
                    st.dataframe(overview,width='stretch')
                    if 'changed_pixels' in candidates:
                        changed=int(candidates['changed_pixels'].max())
                        st.caption(f'평가 후보 중 목표 대비 최대 마스크 변경 픽셀: {changed}')
                        if changed==0: st.warning('평가한 이진 후보가 모두 초기 패턴과 같습니다. 손실 감소만으로 이진 마스크 개선을 판단하지 마세요.')
                st.download_button('후보 평가 CSV',candidates.to_csv(index=False).encode('utf-8-sig'),file_name='candidates.csv',key=key+'candidates')
        st.markdown('**저장된 노광량 평가**');st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
        st.download_button('실험 전체 ZIP 다운로드',bundle(p),file_name=p.name+'.zip',mime='application/zip',key=key+'zip')
        st.download_button('발표용 4단계 비교 이미지 PNG',comparison_bytes,file_name='comparison_4stage.png',mime='image/png',key=key+'png')
        with st.expander('실험 설정과 저장 위치'):
            st.code(str(p));st.json(s)
            if (p/'settings.json').exists():st.json(json.loads((p/'settings.json').read_text(encoding='utf-8-sig')))


# Workbench page is appended to the shared results renderer.
import streamlit.components.v1 as components
from workspace_core import binary,document,parse_document,save_document,MODES,digest,atomic_json
from jobs import start_job,list_jobs,read_status
import uuid,time
EDITOR=components.declare_component('maskstudio_pixel_editor',path=str(Path(__file__).parent/'editor'))
PICKER=components.declare_component('maskstudio_pattern_picker',path=str(Path(__file__).parent/'picker'))
REPLAY=components.declare_component('maskstudio_evolution',path=str(Path(__file__).parent/'replay'))

def png_bytes(a):
    buf=io.BytesIO();Image.fromarray(binary(a)*255).save(buf,format='PNG');return buf.getvalue()

def set_workspace(d):
    st.session_state['target_pixels']=binary(d['target'])
    st.session_state['mask_pixels']=binary(d['mask'])
    st.session_state['work_name']=d.get('name','새 설계')
    st.session_state['work_note']=d.get('note','')
    st.session_state['iter_setting']=d.get('iterations',60)
    st.session_state['tv_setting']=d.get('tv_weight',.0001)
    st.session_state['target_revision']=uuid.uuid4().hex
    st.session_state['mask_revision']=uuid.uuid4().hex
    st.session_state['input_preparation']=d.get('input_preparation')
    st.session_state['parent_result']=d.get('parent_result')

def current_document():
    meta=st.session_state.get('input_preparation')
    if meta and meta.get('target_sha256')!=digest(st.session_state['target_pixels']):meta=None
    return document(st.session_state.get('work_name','새 설계'),st.session_state.get('work_note',''),st.session_state['target_pixels'],st.session_state['mask_pixels'],st.session_state.get('iter_setting',60),st.session_state.get('tv_setting',.0001),input_preparation=meta,parent_result=st.session_state.get('parent_result'))

if 'target_pixels' not in st.session_state:
    initial=make_pattern('십자형');set_workspace(document('새 설계','',initial,initial,60,.0001))

# Retain widget-owned settings when navigating to pages where those widgets are absent.
for field in ('work_name','work_note','iter_setting','tv_setting','run_mode'):
    if field in st.session_state:st.session_state[field]=st.session_state[field]

def import_png(data):
    with Image.open(io.BytesIO(data)) as im:
        rgba=im.convert('RGBA');bg=Image.new('RGBA',rgba.size,'black');bg.alpha_composite(rgba)
        return (np.asarray(bg.convert('L').resize((81,81),Image.Resampling.NEAREST))>=128).astype(np.uint8)

def editor(kind):
    state=st.session_state
    result=EDITOR(pixels=state[kind+'_pixels'].ravel().tolist(),revision=state[kind+'_revision'],key=kind+'_canvas',default=None)
    if result and result.get('revision')==state[kind+'_revision'] and state.get(kind+'_commit')!=result.get('commit'):
        a=np.asarray(result['pixels']).reshape(81,81);state[kind+'_pixels']=binary(a)
        state[kind+'_commit']=result['commit']
        st.rerun()
    return state[kind+'_pixels']

def apply_result_as_workspace(p):
    existing=p/'workspace.json'
    if existing.exists():d=parse_document(existing.read_bytes())
    else:
        a=load_array(p,'target.csv');b=load_array(p,'best_binary_mask.csv')
        d=document(p.name,'결과에서 복제한 작업',a,b,60,.0001)
    d['mask']=binary(load_array(p,'best_binary_mask.csv')).tolist()
    d['parent_result']=str(p.resolve())
    set_workspace(d)

def pattern_label(a):
    return next((n for n in PATTERNS if np.array_equal(a,make_pattern(n))),'사용자 패턴')

def choose_pattern(name):
    a=make_pattern(name)
    st.session_state['target_pixels']=a
    st.session_state['mask_pixels']=a.copy()
    st.session_state['target_revision']=uuid.uuid4().hex
    st.session_state['mask_revision']=uuid.uuid4().hex
    st.session_state['input_preparation']=None
    st.session_state['parent_result']=None

if st.session_state.get('entry_preset') in PATTERNS:
    choose_pattern(st.session_state.pop('entry_preset'))

# Navigate before rendering the sidebar radio on the next rerun.
def go_analysis():
    st.session_state['workspace_nav']='결과 분석'

def monitor():
    job_path=st.session_state.get('active_job')
    if not job_path:return
    job=Path(job_path)
    try:s=read_status(job)
    except (OSError,ValueError) as e:st.info('계산 상태를 준비하고 있습니다. 잠시 후 갱신됩니다.');return
    running=s['status'] in ('queued','running');done=s['status'] in ('completed','stopped')
    with st.container(border=True,key='live_panel'):
        title='마스크를 설계하고 있어요.' if running else '설계가 완료되었습니다.' if done else '계산 상태 확인'
        st.markdown('<div class="live-title"><h3>'+title+'</h3><span>'+('<i class="live-dot"></i> LIVE / COMPUTING' if running else 'SAVED / REPLAY')+'</span></div>',unsafe_allow_html=True)
        # Always bind the stage to this job, never a different or latest experiment.
        spec=json.loads((job/'request.json').read_text(encoding='utf-8'))
        target=np.asarray(spec['workspace']['target'])
        try:
            state=replay(Path(s.get('result') or str(job/'result')),live=not done,target=target,mode=spec['mode'],identity=job.name)
            if s['status']=='failed':state['state']='failed'
            REPLAY(data=state,key='evolution_'+job.name,default=None)
        except (OSError,ValueError,KeyError,TypeError):
            # A final file set may still be being written; keep the initial mask visible.
            state=dict(id=job.name,state='live',frames=[dict(values=target.ravel().tolist(),kind='binary',iteration=0,label='초기 마스크')],note='저장된 마스크를 기다리고 있습니다.')
            if s['status']=='failed':state['state']='failed'
            REPLAY(data=state,key='evolution_'+job.name,default=None)
        it=int(s.get('iteration',0));total=int(s.get('iterations',60))
        if running:
            st.progress(min(.98,it/max(1,total)),text=('중지 요청 처리 중 · 현재 평가 후 저장합니다.' if (job/'STOP').exists() else f'최근 평가 {it} / {total} · 실제 저장 시점마다 마스크를 갱신합니다.'))
            if st.button('계산 중지 요청',key='stop_'+job.name,disabled=(job/'STOP').exists()):
                (job/'STOP').write_text('stop',encoding='utf-8');st.info('현재 평가가 끝나면 최선 후보를 저장합니다.')
        elif done:
            st.session_state['result']=s['result']
            try:
                summary=read_summary(Path(s['result']));rows=summary['metrics'];nom=next(r for r in rows if abs(r['dose']-1)<1e-6)
                st.markdown('<div class="completion-strip"><div><small>기준 노광량 IoU</small><b>'+f"{nom['iou']:.4f}"+'</b></div><div><small>표본 최저 IoU</small><b>'+f"{min(r['iou'] for r in rows):.4f}"+'</b></div></div>',unsafe_allow_html=True)
                if summary.get('candidate')=='initial':st.caption('이번 실험은 초기 이진 마스크가 선택되었습니다. 실제 선택 결과에 맞춰 재생합니다.')
            except (OSError,ValueError,KeyError,StopIteration):pass
            st.button('상세 결과 분석 →',type='primary',on_click=go_analysis,key='analyze_'+job.name)
            if s['status']=='stopped':st.caption('중지 후 평가가 완료된 최선 후보를 저장했습니다.')
        if s['status']=='failed':st.error(s.get('error','계산에 실패했습니다. 로그를 확인하세요.'))
        with st.expander('계산 기록 · 실행 로그',expanded=s['status']=='failed'):
            st.caption('시각화는 저장된 실제 마스크 값을 사용합니다. 저장 시점 사이의 움직임은 화면용 보간입니다.')
            training=job/'result/training.csv'
            if training.exists():
                try:
                    frame=pd.read_csv(training)
                    if len(frame):st.line_chart(frame.set_index('iteration')[['loss']],color='#a75b3e')
                except (pd.errors.EmptyDataError,KeyError,ValueError):pass
            logs=job/'execution.log'
            if logs.exists():
                content=logs.read_text(encoding='utf-8',errors='replace');st.code('\n'.join(content.splitlines()[-18:]),language='text')
                if s['status']=='failed':st.download_button('오류 로그 저장',content,file_name='maskstudio_error.log',key='log_'+job.name)
    if not hasattr(st,'fragment'):st.button('진행 상태 새로고침',key='refresh_monitor')

if page=='레이아웃 연동':
    layout_lab(root,folders)

if page=='설계 작업실':
    busy=False
    for j in list_jobs(root):
        try:
            status=read_status(j)
            if status['status'] in ('queued','running'):busy=True;st.session_state['active_job']=str(j);break
        except (OSError,ValueError):pass
    if 'run_mode' not in st.session_state:st.session_state['run_mode']=MODES[1]
    active=st.session_state.get('active_job')
    if active:
        if hasattr(st,'fragment'):st.fragment(run_every=2)(monitor)()
        else:monitor()
        if not busy and st.button('다른 패턴으로 새 설계',key='new_design'):
            del st.session_state['active_job'];st.rerun()
    else:
        l,r=st.columns([1.12,1],gap='large')
        with l:
            with st.container(border=True,key='intake_panel'):
                st.markdown('<div class="section-top"><span>01</span> CHOOSE YOUR PATTERN</div>',unsafe_allow_html=True)
                st.subheader('어떤 모양을 만들까요?')
                tab1,tab2=st.tabs(['예시 패턴','PNG 업로드'])
                with tab1:
                    value=PICKER(patterns=[dict(name=n,pixels=make_pattern(n).ravel().tolist()) for n in PATTERNS],selected=pattern_label(st.session_state['target_pixels']),revision=st.session_state['target_revision'],key='pattern_picker',default=None)
                    if value and value.get('commit')!=st.session_state.get('picker_commit') and value.get('name') in PATTERNS:
                        st.session_state['picker_commit']=value['commit'];choose_pattern(value['name']);st.rerun()
                with tab2:
                    upload=st.file_uploader('목표 PNG를 놓아주세요',type=['png'],key='simple_upload')
                    if upload:
                        prepared=input_preflight(upload)
                        if prepared is not None:
                            a,metadata=prepared
                            st.session_state['target_pixels']=a;st.session_state['mask_pixels']=a.copy()
                            st.session_state['target_revision']=uuid.uuid4().hex;st.session_state['mask_revision']=uuid.uuid4().hex
                            st.session_state['input_preparation']=metadata;st.session_state['parent_result']=None
                            st.rerun()
                    else:st.caption('입력 후 원본과 계산용 패턴을 확인하고 적용하세요.')
                if st.session_state.get('input_preparation',{} ) and st.session_state['input_preparation'].get('target_sha256')==digest(st.session_state['target_pixels']):
                    st.caption('입력 준비 설정이 작업과 함께 기록됩니다. 아래 적용된 목표를 확인하세요.')
                gds=(st.session_state.get('input_preparation') or {}).get('gds')
                if gds and (st.session_state.get('input_preparation') or {}).get('target_sha256')==digest(st.session_state['target_pixels']):
                    st.caption(f"GDS 목표 · {gds['cell']} · {gds['layer']}/{gds['datatype']} · 720 nm 영역 / 9 nm 표본 간격")
                with st.container(key='pattern_preview'):
                    st.image(picture(st.session_state['target_pixels']),caption=pattern_label(st.session_state['target_pixels'])+' · 적용된 목표',width='stretch')
        with r:
            with st.container(border=True,key='ready_panel'):
                st.markdown('<div class="ready-kicker">02 / READY TO DESIGN</div>',unsafe_allow_html=True)
                st.subheader('패턴을 고르고,\n설계를 시작하세요.')
                st.markdown('<p class="ready-copy">목표와 같은 마스크에서 시작해,<br>빛을 통과한 출력이 목표에 가까워지도록<br>마스크를 설계합니다.</p>',unsafe_allow_html=True)
                valid=0<int(st.session_state['target_pixels'].sum())<6561
                st.markdown('<div class="ready-status"><i></i>'+('목표 준비 완료 · 81 × 81' if valid else '검은색과 흰색이 모두 필요합니다.')+'</div>',unsafe_allow_html=True)
                mode=st.session_state['run_mode']
                if mode!=MODES[1]:st.info('선택 모드: '+mode)
                if st.button('설계 시작 →' if mode==MODES[1] else '경계 보정 실행 →' if mode==MODES[3] else '노광 검사 시작 →',type='primary',width='stretch',disabled=busy or not connected or not valid,key='launch_design'):
                    try:
                        job=start_job(root,current_document(),['forward','optimize','manual','edge'][MODES.index(mode)])
                        st.session_state['active_job']=str(job);st.rerun()
                    except Exception as e:st.error('계산을 시작하지 못했습니다: '+str(e))
                st.caption('완료되면 이 자리에서 마스크 변화가 재생됩니다.')
                with st.expander('계산 설정 · 다른 검사 모드',expanded=False):
                    st.radio('작업 모드',MODES,key='run_mode')
                    st.select_slider('후보 평가 예산' if st.session_state['run_mode']==MODES[3] else '최적화 반복 수',options=[20,60,120],key='iter_setting',disabled=st.session_state['run_mode'] not in (MODES[1],MODES[3]))
                    if st.session_state['run_mode']==MODES[3]:st.caption('최대 8픽셀 길이의 축 정렬 경계 구간을 1픽셀씩 안팎으로 탐색합니다. 숫자는 추가 후보 평가 상한이며 ILT 반복 수와 같은 계산량을 뜻하지 않습니다.')
                    st.selectbox('마스크 복잡도 억제 · TV 가중치',[.0001,.003,.01],key='tv_setting',format_func=lambda x:f'{x:g}',disabled=st.session_state['run_mode']!=MODES[1])
                    st.caption('평가 노광량 0.95 / 1.00 / 1.05 · 출력 임계값은 초기 노광 계산에서 한 번 고정합니다.')
                    st.caption('반복 수·TV 가중치를 늘려도 모든 패턴의 성능이 좋아지는 것은 아닙니다.')
            st.markdown('<div class="studio-note">DESIGN → EVOLUTION → ANALYSIS<br>계산은 별도 프로세스에서 실행됩니다. PC는 켜두세요.</div>',unsafe_allow_html=True)
        with st.expander('직접 편집 · 수정 마스크 검사',expanded=False):
            tabt,tabm=st.tabs(['목표 패턴 편집','수정 마스크 편집'])
            with tabt:
                st.caption('수정한 뒤 ‘변경 적용’을 누르세요. 자동 역설계는 적용된 목표에서 시작합니다.');editor('target')
            with tabm:
                if st.button('현재 목표를 수정 마스크로 복사'):
                    st.session_state['mask_pixels']=st.session_state['target_pixels'].copy();st.session_state['mask_revision']=uuid.uuid4().hex;st.rerun()
                mask_upload=st.file_uploader('다른 마스크 PNG 가져오기',type=['png'],key='mask_upload')
                if mask_upload and st.button('PNG를 수정 마스크로 불러오기'):
                    try:st.session_state['mask_pixels']=import_png(mask_upload.getvalue());st.session_state['mask_revision']=uuid.uuid4().hex;st.rerun()
                    except Exception as e:st.error(str(e))
                editor('mask');st.caption('수정 마스크를 평가하려면 계산 설정에서 ‘수정 마스크 노광 계산’를 선택하세요.')
            if folders:
                source=st.selectbox('완료 결과에서 마스크 가져오기',folders,format_func=lambda p:p.parent.name if p.name=='result' else p.name,key='import_result')
                if st.button('이 결과를 새 설계로 복제'):
                    try:apply_result_as_workspace(source);st.rerun()
                    except Exception as e:st.error(str(e))
        with st.expander('작업 저장 · 내보내기',expanded=False):
            c1,c2=st.columns([1,2]);c1.text_input('작업 이름',key='work_name');c2.text_input('작업 메모',key='work_note')
            doc=current_document()
            if st.button('이름·메모·패턴·설정 함께 저장',width='stretch'):
                try:p=save_document(root,doc);st.success('작업 보관함에 저장했습니다.');st.caption(str(p))
                except Exception as e:st.error(str(e))
            st.download_button('작업 JSON 다운로드',json.dumps(doc,ensure_ascii=False,indent=2).encode('utf-8'),file_name='maskstudio_workspace.json',mime='application/json')
            a,b=st.columns(2);a.download_button('목표 PNG',png_bytes(st.session_state['target_pixels']),file_name='target_81.png');b.download_button('수정 마스크 PNG',png_bytes(st.session_state['mask_pixels']),file_name='edited_mask_81.png')

elif page=='포토 실험실':
    process_lab(root,folders)

elif page=='조명 실험실':  # v11 추가: Exposure Studio 3.0 통합
    import exposure_page
    exposure_page.render(root,folders)

elif page=='연구 검증':  # v11 추가: lab/ 점검 결과 보기 (읽기 전용)
    import verify_page
    verify_page.render(Path(__file__).resolve().parent)

elif page=='작업 보관함':
    st.subheader('저장한 설계를 이어서 여세요')
    imported=st.file_uploader('다른 PC에서 가져온 작업 JSON',type=['json'])
    if imported and st.button('JSON 작업 열기'):
        try:set_workspace(parse_document(imported.getvalue()));st.success('불러왔습니다. 설계 작업실로 이동하세요.')
        except Exception as e:st.error(str(e))
    projects=sorted((root/'maskstudio_projects').glob('workspace_*.json'),reverse=True)
    if projects:
        entries={}
        for p in projects:
            try:entries[p]=parse_document(p.read_bytes())
            except Exception as e:st.warning(p.name+': '+str(e))
        if entries:
            choice=st.selectbox('저장한 작업',list(entries),format_func=lambda p:entries[p]['name']+' · '+p.stem.removeprefix('workspace_'))
            doc=entries[choice];st.write(doc['note'] or '메모 없음')
            c=st.columns(2);c[0].image(picture(binary(doc['target'])),caption='목표',width=260);c[1].image(picture(binary(doc['mask'])),caption='수정 마스크',width=260)
            if st.button('선택한 작업 열기',type='primary'):
                set_workspace(doc);st.success('작업을 불러왔습니다. 설계 작업실로 이동하세요.')
    else:st.info('작업실에서 이름과 메모를 입력하고 작업 저장을 누르세요.')
    st.divider();st.subheader('계산 작업 기록')
    for job in list_jobs(root)[:30]:
        try:
            s=read_status(job);st.write(f"{job.name} · {s['status']}")
            if st.button('이 작업 진행 상태 보기',key='open_'+job.name):st.session_state['active_job']=str(job);st.info('설계 작업실 아래에서 상태를 확인하세요.')
        except Exception:pass

elif page=='결과 분석':
    if not folders:st.info('아직 완료된 실험이 없습니다. 설계 작업실에서 계산을 실행하세요.')
    else:
        single,versions=st.tabs(['실험 분석','설계 버전 비교'])
        with single:
            preferred=Path(st.session_state.get('result',str(folders[0])));idx=folders.index(preferred) if preferred in folders else 0
            choice=st.selectbox('분석할 실험',folders,index=idx,format_func=lambda p:p.parent.name if p.name=='result' else p.name)
            def _to_light(p=choice):  # v11 추가: 이 결과의 마스크를 조명 실험실로 전달
                st.session_state['expo_link']=str(p);st.session_state['expo_sub']='조명 설계'
                st.session_state['expo_method']='MaskStudio 실험 결과';st.session_state['expo_mask_kind_0']='MaskStudio 최종 마스크'
                st.session_state.pop('expo_ms_folder',None);st.session_state['workspace_nav']='조명 실험실'
            st.button('이 마스크로 조명 비교 →',key='to_light',on_click=_to_light,help='이 실험의 최종 마스크를 고정하고 조명 6종을 비교합니다 (조명 실험실).')
            try:results(choice,'analysis')
            except Exception as e:st.error('결과를 읽지 못했습니다: '+str(e))
        with versions:compare_versions(folders)
else:
    st.subheader('완료된 실험 기록')
    records=[]
    for p in folders:
        try:
            s=read_summary(p);rows=s['metrics'];nom=next(r for r in rows if abs(r['dose']-1)<1e-6)
            records.append({'실험':str(p.relative_to(root)),'작업':s.get('mode','optimize'),'기준 IoU':nom['iou'],'표본 최저 IoU':min(r['iou'] for r in rows),'중지 후 저장':s.get('stopped',False)})
        except Exception as e:st.warning(p.name+': '+str(e))
    if records:
        frame=pd.DataFrame(records);st.dataframe(frame,hide_index=True,width='stretch');st.download_button('실험 목록 CSV',frame.to_csv(index=False).encode('utf-8-sig'),file_name='experiment_index.csv')
        st.caption('서로 다른 목표나 출력 임계값의 IoU는 단순 순위로 비교하지 마세요.')
    else:st.info('완료된 실험이 없습니다.')
st.markdown('<div class="foot"><span>MASK STUDIO / 11 — MASK + LIGHT WORKSPACE</span><span>시뮬레이션 기반 포토마스크 설계 작업실</span></div>',unsafe_allow_html=True)
