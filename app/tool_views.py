"""Input, linked inspection and comparable experiment views."""
from pathlib import Path
import io,json
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components
from design_tools import prepare_input,geometry,load_result,comparability,inspector_data
INSPECTOR=components.declare_component('maskstudio_linked_inspector',path=str(Path(__file__).parent/'inspector'))

def input_preflight(upload):
    with st.expander('입력 크기 · 흑백 기준 조절',expanded=False):
        fit=st.radio('계산 격자로 맞추기',['종횡비 유지 · 여백 추가','정사각형으로 늘리기'],key='prep_fit')
        threshold=st.slider('흑백 분리 기준',1,254,128,key='prep_threshold')
        invert=st.checkbox('흑백 반전',key='prep_invert')
        crop=st.checkbox('패턴 주변으로 자동 자르기',key='prep_crop')
    try:
        a,original,meta,warnings=prepare_input(upload.getvalue(),threshold, invert,'contain' if fit.startswith('종횡비') else 'stretch',crop)
    except Exception as exc:st.error('PNG를 읽지 못했습니다: '+str(exc));return None
    c1,c2=st.columns(2)
    original.thumbnail((360,360));c1.image(original,caption=f"원본 명암 · {meta['original_size'][0]} × {meta['original_size'][1]}",width='stretch')
    c2.image(Image.fromarray(a*255).resize((324,324),Image.Resampling.NEAREST),caption='실제 계산 입력 · 81 × 81',width='stretch')
    stats=meta['stats'];st.caption(f"흰색 {stats['white_pixels']:,} px · 면적 {stats['area_fraction']:.1%} · 연결 영역 {stats['components_8']}개 (8연결)")
    for text in warnings:st.warning(text)
    st.caption('입력 격자의 형태 점검입니다. 실제 공정의 선폭·간격 규칙을 검사한 결과는 아닙니다.')
    if st.button('이 입력을 목표로 적용',type='primary',disabled=not 0<int(a.sum())<6561,key='apply_prepared_input'):return a,meta
    return None

def show_inspector(path,key):
    try:
        r=load_result(path)
        st.caption('클릭하면 네 화면과 확대 영역이 같은 위치를 가리킵니다. 방향키로도 이동할 수 있습니다.')
        INSPECTOR(data=inspector_data(r),key=key,default=None)
    except (OSError,ValueError,KeyError,TypeError) as e:st.warning('정밀 탐색에 필요한 저장 파일을 확인하세요: '+str(e))

def compare_versions(folders):
    st.markdown('### 같은 조건의 설계를 나란히 비교하세요')
    st.caption('원본 배열에서 지표를 확인하고, 평가 조건이 모두 확인될 때만 개선량을 표시합니다.')
    if len(folders)<2:st.info('완료된 실험이 두 개 이상 필요합니다. 같은 목표로 설정을 바꿔 실행한 뒤 비교하세요.');return
    fmt=lambda p:p.parent.name if p.name=='result' else p.name
    a,b=st.columns(2)
    pa=a.selectbox('설계 A · 기준',folders,index=min(1,len(folders)-1),format_func=fmt,key='compare_a')
    remaining=[p for p in folders if p!=pa]
    pb=b.selectbox('설계 B · 비교',remaining,format_func=fmt,key='compare_b')
    try:ra,rb=load_result(pa),load_result(pb)
    except (OSError,ValueError,KeyError,TypeError) as e:st.error('비교 데이터를 확인하세요: '+str(e));return
    names={'optimize':'픽셀 역설계','edge':'연구용 경계 스트립 보정','forward':'무보정 목표 노광','manual':'수정 마스크 노광'}
    execution=[]
    for tag,result in [('A',ra),('B',rb)]:
        mode=result['summary'].get('mode','optimize');cfg=result['settings'].get('config',{})
        execution.append({'설계':tag,'방법':names.get(mode,mode),'탐색 설정':('추가 후보 예산 ' if mode=='edge' else '반복 수 ')+str(result['summary'].get('edge_candidate_budget',cfg.get('iterations','기록 없음'))),'광학 호출 수':result['summary'].get('simulator_calls','기록 없음')})
    st.dataframe(pd.DataFrame(execution),hide_index=True,width='stretch')
    st.caption('후보 평가 수와 역설계 반복 수는 같은 계산량이 아닙니다. 방법·광학 호출 수·시간을 함께 확인하세요.')
    policy=comparability(ra,rb);allowed=policy['comparable']
    if allowed:st.success('평가 조건 일치 · B − A의 지표 차이를 표시합니다.')
    else:st.warning('조건이 다르거나 기록이 부족합니다. 각 결과는 볼 수 있지만 개선량·우열은 표시하지 않습니다.')
    with st.expander('비교 조건 확인',expanded=not allowed):
        st.dataframe(pd.DataFrame([{'확인 항목':r['criterion'],'상태':r['status']} for r in policy['checks']]),hide_index=True,width='stretch')
        st.caption(policy['policy'])
    labels=['기준 IoU','평가 표본 최저 IoU','누락 픽셀','추가 픽셀','마스크 연결 영역 · 8연결','마스크 격자 둘레 · px','계산 시간 · s']
    def vals(r):return [r['metrics']['iou'],min(float(x['iou']) for x in r['summary']['metrics']),r['metrics']['missing'],r['metrics']['extra'],r['geometry']['components_8'],r['geometry']['grid_perimeter_px'],float(r['summary'].get('elapsed_seconds',0))]
    va,vb=vals(ra),vals(rb);rows=[]
    for name,x,y in zip(labels,va,vb):
        row={'지표':name,'A':x,'B':y}
        if allowed and name!='계산 시간 · s':row['B − A']=y-x
        rows.append(row)
    st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
    st.caption('연결 영역과 격자 둘레는 픽셀 형상 지표이며 제조 가능성 판정이 아닙니다. 계산 시간은 기록값으로, 하드웨어·부하를 통제한 속도 비교가 아닙니다.')
    if allowed:
        payload=dict(id='compare|'+str(pa)+'|'+str(pb),panels=[dict(name=name,pixels=a.ravel().tolist()) for name,a in [('A 마스크',ra['mask']),('A 출력',ra['output']),('B 마스크',rb['mask']),('B 출력',rb['output'])]],raws=[dict(name='A 광도',values=ra['raw'].ravel().tolist(),threshold=ra['threshold']),dict(name='B 광도',values=rb['raw'].ravel().tolist(),threshold=rb['threshold'])],description='동일 목표와 평가 조건의 저장 결과 비교입니다. 좌표·범위는 픽셀 단위입니다.')
        INSPECTOR(data=payload,key='version_inspector',default=None)
    else:
        cols=st.columns(4)
        for col,(arr,name) in zip(cols,[(ra['mask'],'A 마스크'),(ra['output'],'A 출력'),(rb['mask'],'B 마스크'),(rb['output'],'B 출력')]):col.image(Image.fromarray(arr*255).resize((324,324),Image.Resampling.NEAREST),caption=name,width='stretch')
    with st.expander('실행 설정 차이'):
        def settings(r):return r['settings'].get('config',{})
        ca,cb=settings(ra),settings(rb);keys=sorted(set(ca)|set(cb));st.dataframe(pd.DataFrame([dict(설정=k,A=json.dumps(ca.get(k),ensure_ascii=False),B=json.dumps(cb.get(k),ensure_ascii=False)) for k in keys]),hide_index=True,width='stretch')
        st.caption('반복 수·TV 가중치 같은 탐색 설정은 달라도 됩니다. 광학·평가 조건과 별도로 표시합니다.')
    export=dict(schema='maskstudio.comparison.v1',experiment_a=str(pa),experiment_b=str(pb),comparability=policy,metrics=rows)
    st.download_button('비교 기록 JSON 다운로드',json.dumps(export,ensure_ascii=False,indent=2).encode('utf-8'),file_name='design_version_comparison.json',mime='application/json',key='compare_json')
    st.download_button('비교 표 CSV 다운로드',pd.DataFrame(rows).to_csv(index=False).encode('utf-8-sig'),file_name='design_version_comparison.csv',key='compare_csv')
