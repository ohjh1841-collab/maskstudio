"""Pixel-grid transfer inspection. Not calibrated CD-SEM, resist chemistry or fab signoff."""
import numpy as np
from edge_core import runs
from workspace_core import binary

def labels(a):
    a=binary(a)>0;lab=np.zeros(a.shape,np.int32);n=0
    for y,x in zip(*np.where(a)):
        if lab[y,x]:continue
        n+=1;lab[y,x]=n;stack=[(int(y),int(x))]
        while stack:
            yy,xx=stack.pop()
            for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
                Y,X=yy+dy,xx+dx
                if 0<=Y<81 and 0<=X<81 and a[Y,X] and not lab[Y,X]:lab[Y,X]=n;stack.append((Y,X))
    return lab,n

def topology(target,output):
    t=binary(target);p=binary(output);tl,nt=labels(t);pl,np_=labels(p)
    # Count only target-overlapping components; extra isolated print islands are separate.
    splits=[];lost=[];merges=[];extras=[]
    for k in range(1,nt+1):
        ids=np.unique(pl[tl==k]);ids=ids[ids>0]
        if len(ids)==0:lost.append(k)
        elif len(ids)>1:splits.append(dict(target_component=k,output_components=ids.tolist()))
    for k in range(1,np_+1):
        ids=np.unique(tl[pl==k]);ids=ids[ids>0]
        if len(ids)>1:merges.append(dict(output_component=k,target_components=ids.tolist()))
        elif len(ids)==0:extras.append(k)
    return dict(connectivity=4,target_components=nt,output_components=np_,split_components=splits,lost_components=lost,merged_components=merges,extra_components=extras,
                note='목표와 출력의 4연결 성분 겹침 검사입니다. 전기적 연결·브리징 위치를 확정하는 검사는 아닙니다.')

def anchored_span(line,anchor,kind=1):
    values=np.asarray(line)==bool(kind)
    if not values[int(anchor)]:return None
    start=int(anchor);end=int(anchor)+1
    while start>0 and values[start-1]:start-=1
    while end<81 and values[end]:end+=1
    return dict(start=start,end=end,width=end-start)

def gauge(target,output,x=40,y=40,axis='row',kind=1):
    t=binary(target);p=binary(output)
    if axis not in ('row','col') or not 0<=x<81 or not 0<=y<81 or kind not in (0,1):raise ValueError('게이지 설정 오류')
    line_t=t[y] if axis=='row' else t[:,x];line_p=p[y] if axis=='row' else p[:,x];anchor=x if axis=='row' else y
    reference=anchored_span(line_t,anchor,kind);measured=anchored_span(line_p,anchor,kind)
    # No nearest-feature substitution when the expected center has disappeared/filled.
    return dict(axis=axis,x=int(x),y=int(y),kind='white_span' if kind else 'black_gap',target=reference,output=measured,
                delta_px=None if reference is None or measured is None else measured['width']-reference['width'],
                start_shift_px=None if reference is None or measured is None else measured['start']-reference['start'],
                end_shift_px=None if reference is None or measured is None else measured['end']-reference['end'],
                status='anchor_not_in_target' if reference is None else 'target_feature_missing_at_anchor' if measured is None else 'measured')

def sweep(target,raw,threshold,doses):
    target=binary(target);raw=np.asarray(raw)
    if raw.shape!=(81,81) or not np.isfinite(raw).all() or not np.isfinite(threshold) or threshold<=0:raise ValueError('저장 광도 또는 임계값 오류')
    rows=[]
    for d in doses:
        p=(raw*float(d)>=threshold).astype(np.uint8);union=((target>0)|(p>0)).sum();top=topology(target,p)
        rows.append(dict(dose=float(d),iou=float(((target>0)&(p>0)).sum()/max(1,union)),missing=int(((target>0)&(p==0)).sum()),extra=int(((target==0)&(p>0)).sum()),split_count=len(top['split_components']),merge_count=len(top['merged_components']),lost_count=len(top['lost_components']),extra_component_count=len(top['extra_components'])))
    return rows
