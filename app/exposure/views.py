from pathlib import Path
import html
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from core import metrics
from research_core import edge_metrics
from replay import replay_html

def image(a,caption='',tint=False):
    a=np.asarray(a)
    if tint:
        a=np.clip(a,0,1);lo=np.array([17,43,51]);hi=np.array([157,224,190]);a=(lo+(hi-lo)*a[...,None]).astype('uint8')
    else:a=(np.clip(a,0,1)*255).astype('uint8')
    st.image(a,caption=caption,width='stretch')

def aerial(out,pid,sid,focus=0.,mask='mask'):
    return np.load(out/'aerial'/(pid+'_'+mask+'_'+sid+'_'+str(float(focus))+'.npy'),allow_pickle=False)

def heatmap(rows,acceptance=False,threshold=.85):
    data=[dict(focus=r['focus'],dose=r['dose'],iou=r['iou'],value=int(r['iou']>=threshold) if acceptance else r['iou'],missing=r['missing'],extra=r['extra']) for r in rows]
    spec={'mark':{'type':'rect','cornerRadius':2},'encoding':{
      'x':{'field':'dose','type':'ordinal','title':'상대 노광량','axis':{'labelAngle':0}},
      'y':{'field':'focus','type':'ordinal','title':'초점 오프셋 (nm)','sort':'descending'},
      'color':{'field':'value','type':'quantitative','title':'합격' if acceptance else 'IoU','scale':{'domain':[0,1],'range':['#e9eeeb','#147a6c']}},
      'tooltip':[{'field':'focus','title':'초점 nm'},{'field':'dose','title':'노광량'},{'field':'iou','format':'.4f'},{'field':'missing'},{'field':'extra'}]},'height':270,'config':{'view':{'stroke':None}}}
    st.vega_lite_chart(pd.DataFrame(data),spec,use_container_width=True)

def results(out,r,compact=False):
    best=next(c for c in r['candidates'] if c['id']==r['selected']);base=r['candidates'][0]
    st.markdown('<div class="eyebrow">RESEARCH RESULTS / FIXED MASK</div>',unsafe_allow_html=True)
    st.title('빛을 바꾼 결과를 확인하세요.')
    st.caption(r['config']['title']+' · '+out.name)
    m=st.columns(3)
    m[0].metric('탐색 표본 최저 IoU',f"{best['worst']:.4f}",f"{best['worst']-base['worst']:+.4f}")
    m[1].metric('정초점 평균 IoU',f"{best['nominal']:.4f}",f"{best['nominal']-base['nominal']:+.4f}")
    m[2].metric('선택 조명',best['name'])
    if best['id']=='annular':st.info('기준 환형 조명이 선택되었습니다. 이번 후보에서 더 나은 조명을 찾지 못했습니다.')
    primary=r['config']['patterns'][0]['id'];t=np.load(out/(primary+'_target.npy'));mk=np.load(out/(primary+'_mask.npy'));th=r['thresholds'][primary]
    for col,a,title in zip(st.columns(4),[t,mk,aerial(out,primary,'annular')>=th,aerial(out,primary,best['id'])>=th],['목표 패턴','고정 마스크','기준 조명 출력','선택 조명 출력']):
        with col:image(a,title)
    st.caption('위 출력은 주 패턴 · 초점 0 nm · 노광량 1.00입니다. 상단 지표는 탐색에 포함한 모든 패턴을 기준으로 합니다.')
    tabs=st.tabs(['탐색 재생','초점 × 노광량','조명 비교','마스크 × 조명','기록 · 내보내기'])
    with tabs[0]:
        components.html(replay_html(out,r),height=405,scrolling=False)
        progress=pd.DataFrame(r['trajectory'])
        st.line_chart(progress.set_index('step')[['best_worst','best_nominal']],x_label='평가한 조명 후보 수',y_label='현재까지 선택된 후보의 IoU')
        st.caption('후보 평가 순서를 재생합니다. 연속 학습이나 실제 광학 장비의 동작 영상은 아닙니다.')
    with tabs[1]:
        patterns=r['config']['patterns']+([r['config']['holdout']] if r['config'].get('holdout') else [])
        item=st.selectbox('분석할 패턴',patterns,format_func=lambda p:p['name']+(' · 선택에 사용하지 않은 검증용' if p==r['config'].get('holdout') else ''),key='audit_pattern_'+out.name)
        pid=item['id'];threshold=r['thresholds'][pid]
        acceptance=st.toggle('합격 기준으로 보기',value=False,key='pass_'+out.name)
        cutoff=st.slider('표본 합격 IoU 기준',.50,1.,float(r['config']['accept_iou']),.01,key='cutoff_'+out.name)
        st.caption('이 기준은 표본 합격 여부 표시용입니다. 선택된 조명이나 탐색 순위를 바꾸지 않습니다.')
        for col,sid,title in zip(st.columns(2),['annular',best['id']],['기준 조명','선택 조명']):
            with col:
                st.markdown('**'+title+'**');rows=[x for x in r['audit'] if x['pattern']==pid and x['source']==sid]
                heatmap(rows,acceptance,cutoff)
                st.write(f"최저 IoU **{min(x['iou'] for x in rows):.4f}** · 합격 **{sum(x['iou']>=cutoff for x in rows)} / {len(rows)} 표본**")
        st.caption('선택 후 평가한 7×9 격자입니다. 표본 합격 비율은 실제 공정창 면적·수율을 뜻하지 않습니다.')
        fcol,dcol=st.columns(2)
        focus=fcol.select_slider('출력 확인 초점 (nm)',options=[-60.,-40.,-20.,0.,20.,40.,60.],value=0.,key='focus_'+out.name)
        dose=dcol.slider('출력 확인 상대 노광량',.9,1.1,1.,.005,key='dose_'+out.name)
        target=np.load(out/(pid+'_target.npy'));a=aerial(out,pid,best['id'],focus);pr=a.astype('float64')*dose>=threshold
        err=np.full((81,81,3),245,np.uint8);err[(target==1)&~pr]=[48,106,226];err[(target==0)&pr]=[232,107,74]
        for col,title in zip(st.columns(3),['예측 출력','누락 / 추가','수치 확인']):
            with col:
                if title=='예측 출력':image(pr,title)
                elif title=='누락 / 추가':st.image(err,caption='파랑: 누락 / 주황: 추가',width='stretch')
                else:
                    row=metrics(a,target,threshold,[dose])[0];edge=edge_metrics(pr,target)
                    st.write(f"IoU **{row['iou']:.4f}**\n\n누락 **{row['missing']}** · 추가 **{row['extra']}**")
                    st.write('경계 거리 P95:',f"{edge['p95_px']:.2f} px" if edge['p95_px'] is not None else '경계 없음')
                    st.caption('양방향 최근접 경계 거리입니다. 산업용 contour-normal EPE와 구분합니다.')
        with st.expander('광학 강도 단면'):
            rowidx=st.slider('가로 단면 Y 픽셀',0,80,40,key='profile_'+out.name)
            aa=a.astype('float64')*dose;bb=aerial(out,pid,'annular',focus).astype('float64')*dose
            st.line_chart(pd.DataFrame({'기준 조명':bb[rowidx],'선택 조명':aa[rowidx],'고정 임계값':np.full(81,threshold)}),x_label='X 픽셀',y_label='모델 광학 강도')
    with tabs[2]:
        st.dataframe([dict(조명=c['name'],정초점_평균_IoU=round(c['nominal'],4),최저_IoU=round(c['worst'],4),비지배후보='●' if c['id'] in r['pareto'] else '',선택='✓' if c['id']==best['id'] else '') for c in r['candidates']],hide_index=True,width='stretch')
        data=pd.DataFrame([dict(name=c['name'],nominal=c['nominal'],worst=c['worst'],status='선택' if c['id']==best['id'] else '후보') for c in r['candidates']])
        st.vega_lite_chart(data,{'mark':{'type':'point','filled':True,'size':120},'encoding':{'x':{'field':'nominal','type':'quantitative','title':'정초점 평균 IoU','scale':{'zero':False}},'y':{'field':'worst','type':'quantitative','title':'탐색 표본 최저 IoU','scale':{'zero':False}},'color':{'field':'status','scale':{'domain':['선택','후보'],'range':['#df8757','#207d75']}},'tooltip':[{'field':'name'},{'field':'nominal'},{'field':'worst'}]},'height':270},use_container_width=True)
        st.caption('비지배 후보: 정초점과 최저 IoU 두 지표에서 동시에 더 좋은 다른 후보가 없는 조명입니다.')
        pick=st.selectbox('조명 상세',r['candidates'],format_func=lambda c:c['name'],key='source_'+out.name)
        points=np.loadtxt(out/(pick['id']+'_source.csv'),delimiter=',',skiprows=1,ndmin=2);l,rr=st.columns(2)
        with l:
            st.vega_lite_chart(pd.DataFrame(points,columns=['x','y','weight']),{'mark':{'type':'square','size':30,'color':'#267e74'},'encoding':{'x':{'field':'x','type':'quantitative','scale':{'domain':[-1,1]}},'y':{'field':'y','type':'quantitative','scale':{'domain':[-1,1]}},'tooltip':[{'field':'x'},{'field':'y'},{'field':'weight'}]},'height':300},use_container_width=True)
        with rr:
            st.json(pick['parameters']);st.caption('실제 TorchLitho 광원 샘플입니다. 회전각과 개방각의 저장 단위는 rad입니다.')
    with tabs[3]:
        st.markdown('### 마스크 효과와 조명 효과를 나눠 봅니다.')
        st.caption('동일한 주 패턴, 초점 0, 노광량 1, 공통 임계값으로 비교합니다.')
        for maskkey,title in [('target','목표와 같은 단순 마스크'),('mask','이번 실험의 고정 마스크')]:
            st.markdown('**'+title+'**')
            for col,sid in zip(st.columns(2),['annular',best['id']]):
                with col:
                    aa=aerial(out,primary,sid,0,maskkey);row=metrics(aa,t,th,[1.])[0]
                    image(aa>=th,('기준 조명' if sid=='annular' else best['name'])+f" · IoU {row['iou']:.4f}")
        if np.array_equal(t,mk):st.info('이번 실험에서는 단순 마스크와 고정 마스크가 같습니다. Mask Studio의 최적화 마스크를 불러오면 두 마스크를 비교할 수 있습니다.')
    with tabs[4]:
        st.download_button('독립 HTML 보고서 다운로드',(out/'report.html').read_bytes(),file_name=out.name+'.html',mime='text/html',key='html_'+out.name)
        st.download_button('원시 데이터 포함 전체 ZIP',(out/'exposure_result.zip').read_bytes(),file_name=out.name+'.zip',mime='application/zip',key='zip_'+out.name)
        st.code(str(out),language=None)
        with st.expander('재현 조건과 한계'):
            st.json({k:r[k] for k in ['version','thresholds','identity','normalization','limitations']});st.json(r['config'])
            st.caption('목표별 임계값을 기준 환형 + 목표 마스크로 한 번 정합니다. 조명별 개방 영역 정규화를 유지하며, 동일 레이저 입력 전력·처리량 비교가 아닙니다.')
