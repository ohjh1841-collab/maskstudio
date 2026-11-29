"""Small-field GDS intake and audited file exchange with KLayout."""
from pathlib import Path
import io,json,uuid
import numpy as np
from PIL import Image
import streamlit as st
from layout_core import (backend,demo_gds,read_layout,inventory,field_box,import_target,
                         export_bundle,FIELD,LIMITATION)
from workspace_core import digest
from design_tools import load_result

@st.cache_data(show_spinner=False)
def prepared(data,name,cell,layer,box):
    return import_target(data,name,cell,layer,box)

def apply_target(a,meta):
    state=st.session_state
    state['target_pixels']=a.copy();state['mask_pixels']=a.copy()
    state['target_revision']=uuid.uuid4().hex;state['mask_revision']=uuid.uuid4().hex
    state['input_preparation']=meta;state['parent_result']=None
    state['work_name']='GDS · '+meta['gds']['cell']
    state.pop('active_job',None)
    state['workspace_nav']='설계 작업실'

def show_export(root,folders):
    st.subheader('설계 결과를 GDS로 내보내기')
    st.write('GDS에서 적용한 목표로 새 계산을 완료한 뒤 선택하세요. 원본 파일에 덮어쓰지 않고 ROI만 별도 파일로 만듭니다.')
    candidates=[]
    for p in folders:
        try:
            w=json.loads((p/'workspace.json').read_text(encoding='utf-8'))
            if w.get('input_preparation',{}).get('gds'):candidates.append(p)
        except (OSError,ValueError,TypeError,AttributeError):pass
    if not candidates:
        st.info('GDS 좌표 기록이 있는 완료 결과가 아직 없습니다. 입력 탭에서 GDS를 적용하고 역설계를 실행하세요.');return
    p=st.selectbox('완료된 GDS 실험',candidates,format_func=lambda p:p.parent.name if p.name=='result' else p.name,key='gds_export_result')
    try:
        r=load_result(p);w=json.loads((p/'workspace.json').read_text(encoding='utf-8'));meta=w['input_preparation']
        if meta['target_sha256']!=digest(r['target']):raise ValueError('완료 결과와 GDS 목표 기록 불일치')
        if float(r['settings'].get('optics',{}).get('period',0))!=720:raise ValueError('720 nm 광학 조건 기록이 필요합니다.')
        for col,a,title in zip(st.columns(3),[r['target'],r['mask'],r['output']],['10/0 목표','20/0 선택 마스크','30/0 예측 출력']):
            col.image(Image.fromarray(a*255).resize((324,324),Image.Resampling.NEAREST),caption=title,width='stretch')
        st.caption('원본 ROI 좌표를 유지합니다. 마스크 레티클 4배 확대는 적용하지 않습니다. 99/0은 ROI 테두리입니다.')
        st.warning('GDS 폴리곤은 표본값을 계단형 도형으로 복원한 연구용 결과입니다. 이 도형을 다시 광학 계산한 검증이나 제작 규칙 검사를 수행한 것은 아닙니다.')
        # Scope downloads to this exact immutable result identity, not a previous selection.
        key=str(p.resolve())
        if st.button('GDS 생성 및 재입력 검사',key='gds_generate',type='primary'):
            data,bundle,manifest=export_bundle(r['target'],r['mask'],r['output'],meta,
                dict(result=str(p),fixed_resist_threshold=r['threshold'],settings=r['settings']))
            st.session_state['gds_ready']=(key,data,bundle,manifest)
        ready=st.session_state.get('gds_ready')
        if ready and ready[0]==key:
            _,data,bundle,manifest=ready
            st.success('GDS를 다시 읽어 3개 레이어 모두 81×81 표본값이 일치함을 확인했습니다.')
            a,b=st.columns(2)
            a.download_button('GDS 다운로드 ↓',data,file_name='maskstudio_roi.gds',mime='application/octet-stream')
            b.download_button('GDS + 좌표 기록 ZIP ↓',bundle,file_name='maskstudio_gds_bundle.zip',mime='application/zip')
            if st.button('프로젝트 결과 폴더에도 저장',key='gds_save'):
                from datetime import datetime
                dest=Path(root)/'maskstudio_gds_exports'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');dest.mkdir(parents=True)
                (dest/'maskstudio_roi.gds').write_bytes(data);(dest/'maskstudio_gds_bundle.zip').write_bytes(bundle)
                (dest/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
                st.success('저장 완료: '+str(dest))
    except Exception as e:st.error('내보내기 확인: '+str(e))

def layout_lab(root,folders):
    st.markdown('**LAYOUT BRIDGE / 10** · 회로 도형에서 설계 작업실로')
    st.write('GDS의 셀·레이어·작은 영역을 선택해 목표 패턴으로 사용하고, 계산 후 선택 마스크를 GDS로 돌려받습니다.')
    try:db=backend()
    except RuntimeError as e:st.error(str(e));return
    st.caption('KLayout Python 엔진 '+db.__version__+' · 데스크톱 KLayout 실행 여부와 독립적으로 파일을 읽고 씁니다.')
    intake,out,help_tab=st.tabs(['01 · GDS 목표 입력','02 · 결과 내보내기','사용 순서·좌표 규약'])
    with intake:show_intake(root)
    with out:show_export(root,folders)
    with help_tab:
        st.write('① 연습용 GDS 선택 → 1/0 확인 → 목표 적용 → 설계 작업실에서 자동 역설계 시작')
        st.write('② 계산 완료 → 레이아웃 연동 → 결과 내보내기 → GDS 생성 → 다운로드')
        st.write('③ 데스크톱 KLayout에서 GDS 열기 → 레이어 10/0·20/0·30/0을 하나씩 켜서 비교')
        st.write('GDS의 길이는 wafer-equivalent um로 해석합니다. 4배 레티클 도면은 사전에 단위와 축척을 확인해야 합니다. 현재 파일을 제작용 마스크로 해석하지 마세요.')
        st.write('81개 표본을 720 nm 양 끝에 배치하므로 표본 간격은 9 nm입니다. 내보내기는 표본 사이 중간점을 경계로 사용하며 양 끝 도형 폭은 절반입니다. GDS 저장 DBU 0.5 nm는 좌표 표현 정밀도이며 광학 해상도가 아닙니다.')
        st.write('재입력 검사는 GDS와 배열 사이의 표현 일치 검사입니다. 원본 곡선의 정확한 복원, 이웃 영역 영향, 연속 도형 광학 재검증, 제조 가능성 검사는 별도입니다.')
        st.markdown('[KLayout 공식 다운로드](https://www.klayout.de/build.html) · [공식 Python 모듈 안내](https://www.klayout.org/klayout-pypi/)')


def show_intake(root):
    mode=st.radio('입력 선택',['연습용 GDS','내 GDS 업로드'],horizontal=True,key='gds_mode')
    if mode=='연습용 GDS':
        data=demo_gds();name='maskstudio_demo.gds'
        st.download_button('연습용 GDS 다운로드 ↓',data,file_name=name,mime='application/octet-stream')
        st.caption('DEMO_TOP · 1/0 비대칭 F자 · 2/0 밀집 사각형 · ROI 중심 (1.000, 2.000) um. 하위 셀과 이동 변환을 포함합니다.')
    else:
        uploaded=st.file_uploader('20 MB 이하 GDS · wafer-equivalent um 좌표',type=['gds','gds2'],key='gds_file')
        if uploaded is None:st.info('처음에는 연습용 GDS로 시작해도 됩니다.');return
        if uploaded.size>20*1024*1024:st.error('20 MB 이하 파일을 선택하세요.');return
        data=uploaded.getvalue();name=uploaded.name
    try:
        ly=read_layout(data);tops,layers=inventory(ly)
        a,b=st.columns(2)
        cell=a.selectbox('상위 셀',tops,key='gds_cell')
        li=b.selectbox('입력 레이어',layers,format_func=lambda d:f"{d['layer']} / {d['datatype']}",key='gds_layer')
        bounds=ly.cell(cell).dbbox()
        st.caption(f'원본 DBU {ly.dbu:g} um · 셀 범위 x={bounds.left:g}…{bounds.right:g}, y={bounds.bottom:g}…{bounds.top:g} um')
        st.write('**계산 영역은 0.720 × 0.720 um로 고정**됩니다. 도형을 자동 확대하거나 축소하지 않습니다.')
        # Widget keys include source/cell identity to avoid a previous file center leaking into a new file.
        import hashlib
        identity=hashlib.sha256(data).hexdigest()[:12]+'_'+cell
        a,b=st.columns(2)
        cx=a.number_input('ROI 중심 X (um)',min_value=-100000.0,max_value=100000.0,value=float((bounds.left+bounds.right)/2),step=.009,format='%.6f',key='gds_x_'+identity)
        cy=b.number_input('ROI 중심 Y (um)',min_value=-100000.0,max_value=100000.0,value=float((bounds.bottom+bounds.top)/2),step=.009,format='%.6f',key='gds_y_'+identity)
        box=field_box(cx,cy)
        target,meta,source=prepared(data,name,cell,li['index'],box)
        a,b=st.columns(2);a.image(source,caption='선택 영역의 원본 도형 · 위쪽이 GDS +Y',width='stretch')
        b.image(Image.fromarray(target*255).resize((520,520),Image.Resampling.NEAREST),caption='엔진으로 전달할 81×81 목표 · 동일 방향',width='stretch')
        white=int(target.sum());border=meta['gds']['border_samples']
        a,b,c=st.columns(3);a.metric('표본 간격','9 nm');b.metric('흰색 표본',f'{white:,}');c.metric('가장자리 흰색',str(border))
        st.caption(f'ROI: {box} um · 81개 표본 / 80개 간격 · 행 0은 y_max · 중심은 0.5 nm 격자로 반올림')
        busy=False
        for job in (Path(root)/'maskstudio_jobs').glob('job_*'):
            try:
                status=json.loads((job/'status.json').read_text(encoding='utf-8')).get('status')
                if status in ('queued','running'):busy=True;break
            except (OSError,ValueError):pass
        if busy:st.info('진행 중인 계산을 완료하거나 중지한 뒤 새 GDS 목표를 적용하세요.')
        valid=0<white<6561 and border==0 and not busy
        if not 0<white<6561:st.warning('선택 영역에 흰색과 검은색 표본이 모두 필요합니다. 레이어 또는 중심을 바꾸세요.')
        if border:st.warning('이 버전은 주기 경계에서 잘린 목표를 받지 않습니다. 패턴 전체가 검은 여백 안에 들어오도록 중심·입력을 선택하세요.')
        st.caption('자동 크기 맞춤 없음 · 표본보다 작은 구조는 사라질 수 있음 · 주변 칩 영역의 광학 영향은 포함하지 않음')
        st.button('이 영역을 목표로 적용 →',type='primary',disabled=not valid,key='gds_apply',on_click=apply_target,args=(target,meta))
    except Exception as e:st.error('GDS 입력 확인: '+str(e))
