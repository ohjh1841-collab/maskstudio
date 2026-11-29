from pathlib import Path
from datetime import datetime
import io,json,hashlib
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
import streamlit as st
from design_tools import load_result,metric
from workspace_core import atomic_json,digest
from process_core import gauge,topology,sweep

def annotated(a,x,y,axis,span):
    image=Image.fromarray(a.astype(np.uint8)*255).convert('RGB').resize((486,486),Image.Resampling.NEAREST);draw=ImageDraw.Draw(image);S=6
    if axis=='row':draw.line((0,(y+.5)*S,486,(y+.5)*S),fill='#d29159',width=1)
    else:draw.line(((x+.5)*S,0,(x+.5)*S,486),fill='#d29159',width=1)
    draw.ellipse(((x+.5)*S-4,(y+.5)*S-4,(x+.5)*S+4,(y+.5)*S+4),outline='#f2b27e',width=2)
    if span:
        if axis=='row':draw.line((span['start']*S,(y+.5)*S,span['end']*S,(y+.5)*S),fill='#fa764b',width=3)
        else:draw.line(((x+.5)*S,span['start']*S,(x+.5)*S,span['end']*S),fill='#fa764b',width=3)
    return image

def process_lab(root,folders):
    st.markdown('<div class="photo-flow"><div><small>01 / PREPARE</small><b>기판·PR 준비</b><span>공정 설명</span></div><div><small>02 / EXPOSE</small><b>마스크와 노광</b><span>저장 광도 연결</span></div><div><small>03 / DEVELOP</small><b>전사 패턴 근사</b><span>고정 임계값</span></div><div><small>04 / INSPECT</small><b>구간·연결 검사</b><span>픽셀 격자 검사</span></div></div>',unsafe_allow_html=True)
    st.caption('노광 예측에서 패턴 검사까지 연결하는 연구용 실험실입니다. PR 도포·베이크·현상 화학을 계산하는 모델은 포함하지 않습니다.')
    if not folders:st.info('먼저 설계 또는 노광 검사를 실행하세요. 완료된 실험의 광학 이미지를 불러옵니다.');return
    p=st.selectbox('검사할 완료 실험',folders,format_func=lambda p:p.parent.name if p.name=='result' else p.name,key='lab_source')
    try:r=load_result(p)
    except (ValueError,OSError,KeyError,TypeError) as e:st.error('저장 결과를 확인하세요: '+str(e));return
    t1,t2,t3=st.tabs(['전사 패턴 검사','노광량 민감도','공정 범위·사용 방법'])
    with t1:
        st.markdown('### 원하는 구간이 얼마나 변했는지 확인하세요')
        a,b,c=st.columns([1,1,1]);dose=a.slider('노광량 배율',.90,1.10,1.,.01,key='lab_dose');axis=b.selectbox('측정 방향',['가로 행','세로 열'],key='lab_axis');kind=c.selectbox('측정할 구간',['흰색 패턴 구간','검은색 배경 구간'],key='lab_kind');axis='row' if axis=='가로 행' else 'col';kind=1 if kind.startswith('흰') else 0
        a,b=st.columns(2);x=a.slider('기준 x 좌표',0,80,40,key='lab_x');y=b.slider('기준 y 좌표',0,80,40,key='lab_y')
        output=(r['raw']*dose>=r['threshold']).astype(np.uint8);g=gauge(r['target'],output,x,y,axis,kind);top=topology(r['target'],output);m=metric(output,r['target'])
        cols=st.columns(2);cols[0].image(annotated(r['target'],x,y,axis,g['target']),caption='목표 · 주황 구간이 측정 대상',width='stretch');cols[1].image(annotated(output,x,y,axis,g['output']),caption=f'예측 전사 패턴 · 노광량 {dose:.2f}배',width='stretch')
        a,b,c,d=st.columns(4)
        a.metric('목표 구간 길이',str(g['target']['width'])+' px' if g['target'] else '해당 구간 없음');b.metric('출력 구간 길이',str(g['output']['width'])+' px' if g['output'] else '해당 구간 없음');c.metric('출력 − 목표',f"{g['delta_px']:+d} px" if g['delta_px'] is not None else '측정 불가');d.metric('전체 IoU',f"{m['iou']:.4f}")
        if g['start_shift_px'] is not None:st.caption(f"구간 시작·끝 경계 이동: {g['start_shift_px']:+d} / {g['end_shift_px']:+d} px")
        if g['status']=='anchor_not_in_target':st.info('선택한 좌표가 목표의 해당 흑백 구간에 없습니다. 좌표 또는 구간 종류를 바꾸세요.')
        elif g['status']=='target_feature_missing_at_anchor':st.warning('기준 좌표에서 목표 구간이 사라지거나 다른 흑백 상태로 바뀌었습니다. 가까운 다른 구간으로 대신 측정하지 않습니다.')
        if kind==0 and g['target'] and (g['target']['start']==0 or g['target']['end']==81):st.caption('선택한 검은 구간은 계산 영역 끝에 닿는 외부 배경입니다. 내부 선 간격으로 해석하지 마세요.')
        st.caption('길이는 선택 좌표를 포함하는 연속 픽셀 수입니다. CD-SEM 측정값, 보정된 nm 선폭 또는 EPE가 아닙니다.')
        a,b,c=st.columns(3);a.metric('분할된 목표 연결 영역',len(top['split_components']));b.metric('합쳐진 목표 연결 영역',len(top['merged_components']));c.metric('완전히 사라진 목표 영역',len(top['lost_components']))
        with st.expander('연결 상태 검사 해석'):
            st.write(top['note']);st.caption('추가 조각 수: '+str(len(top['extra_components'])));st.json(top)
        with st.expander('검사 기준·결과 저장',expanded=False):
            tol=st.slider('구간 길이 오차 허용치 · px',0,10,2,key='lab_tol');connectivity=st.checkbox('분할·병합·소실이 없어야 함',value=True,key='lab_conn');alignment=st.checkbox('구간 시작·끝 경계 이동도 허용치 이내',value=True,key='lab_alignment')
            ok=g['delta_px'] is not None and abs(g['delta_px'])<=tol and (not alignment or max(abs(g['start_shift_px']),abs(g['end_shift_px']))<=tol) and (not connectivity or not(top['split_components'] or top['merged_components'] or top['lost_components']))
            st.write('지정한 표본 검사 기준: '+('충족' if ok else '미충족'));st.caption('사용자가 정한 연구용 기준이며 공정·전기적 기능 합격 판정이 아닙니다.')
            record=dict(schema='maskstudio.photo_inspection.v1',created=datetime.now().isoformat(),source_result=str(p),source_aerial_sha256=hashlib.sha256(r['raw'].tobytes()).hexdigest(),target_sha256=digest(r['target']),dose=dose,fixed_output_threshold=r['threshold'],gauge=g,topology=top,metrics=m,criteria=dict(length_tolerance_px=tol,no_component_split_merge_loss=connectivity,check_start_end_shifts=alignment),criteria_met=bool(ok),limitation='Pixel-grid inspection of a threshold-model prediction, not calibrated resist chemistry or fab signoff.')
            blob=json.dumps(record,ensure_ascii=False,indent=2).encode('utf-8')
            if st.button('검사 기록을 프로젝트에 저장',key='lab_save'):
                dest=Path(root)/'maskstudio_inspections'/('inspection_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json');atomic_json(dest,record);st.success('검사 기록을 저장했습니다.');st.caption(str(dest))
            st.download_button('검사 기록 JSON',blob,file_name='photo_inspection.json',mime='application/json',key='lab_json')
    with t2:
        st.markdown('### 고정 마스크의 노광량 민감도')
        st.caption('저장된 광학 이미지 × 노광량 배율을 같은 출력 임계값으로 평가합니다. 새 초점 계산이나 현상 화학 계산은 수행하지 않습니다.')
        rows=sweep(r['target'],r['raw'],r['threshold'],np.linspace(.9,1.1,21));table=pd.DataFrame(rows)
        st.line_chart(table.set_index('dose')[['iou']],color='#b36945')
        st.line_chart(table.set_index('dose')[['split_count','merge_count','lost_count']])
        with st.expander('위에서 정한 구간·연결 기준의 표본별 충족 여부',expanded=True):
            samples=[]
            for row in rows:
                pred=(r['raw']*row['dose']>=r['threshold']).astype(np.uint8);result=gauge(r['target'],pred,x,y,axis,kind)
                passed=result['delta_px'] is not None and abs(result['delta_px'])<=tol and (not alignment or max(abs(result['start_shift_px']),abs(result['end_shift_px']))<=tol) and (not connectivity or row['split_count']==row['merge_count']==row['lost_count']==0)
                samples.append(dict(**row,gauge_length_px=None if result['output'] is None else result['output']['width'],gauge_delta_px=result['delta_px'],start_shift_px=result['start_shift_px'],end_shift_px=result['end_shift_px'],criteria_met=bool(passed)))
            frame=pd.DataFrame(samples);st.dataframe(frame,hide_index=True,width='stretch');st.caption(f"지정 기준을 충족한 노광량 표본: {sum(s['criteria_met'] for s in samples)} / {len(samples)}. 표본 사이의 연속 구간이나 실제 공정창을 인증하지 않습니다.")
            st.download_button('노광량·형상 검사 CSV',frame.to_csv(index=False).encode('utf-8-sig'),file_name='photo_dose_inspection.csv',key='lab_sweep')
    with t3:
        st.markdown('### 실제 포토 공정에서 어디까지 연결했나요?')
        st.dataframe(pd.DataFrame([{'단계':'PR 도포·베이크','현재 범위':'공정 설명','필요한 확장':'재료·막 두께·열처리 모델과 보정 데이터'}, {'단계':'정렬·노광','현재 범위':'고정 광학 모델의 aerial image와 노광량 배율 탐색','필요한 확장':'초점·정렬·다층 overlay 모델'}, {'단계':'현상','현재 범위':'고정 임계값 기반 이진 전사 패턴 근사','필요한 확장':'레지스트 반응·확산·현상 모델과 실측 보정'}, {'단계':'패턴 검사','현재 범위':'픽셀 구간 길이·4연결 분할/병합/소실 검사','필요한 확장':'물리 좌표·측정 정의를 검증한 CD/EPE·검사 데이터 연동'}]),hide_index=True,width='stretch')
        st.markdown('공정 순서는 [TOK 공식 설명](https://www.tok.co.jp/eng/products/semiconductor-pre)과 [ASML 공식 설명](https://www.asml.com/en/technology/all-about-microchips/how-microchips-are-made)을 참고했습니다.')
        st.caption('Mask Studio에서 밝은 픽셀은 일관되게 목표/예측 출력 영역을 뜻합니다. 양성·음성 레지스트의 잔류 영역과 자동으로 동일시하지 않습니다.')
