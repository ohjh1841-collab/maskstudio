"""Bounded, reproducible parameter search. All metrics in pixel coordinates."""
import hashlib,json,math
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
from core import PRESETS,binary,metrics,pattern
VERSION='3.0.0'
FOCUS=[-40.,0.,40.]
DOSES=[.95,1.,1.05]
AUDIT_FOCUS=[-60.,-40.,-20.,0.,20.,40.,60.]
AUDIT_DOSES=[round(.90+.025*i,3) for i in range(9)]

def candidates(mode='standard',custom=None):
    rows=[p.copy() for p in PRESETS]
    if mode=='custom':
        validate_source(custom);p=dict(custom,id='custom',name='사용자 조명');return [rows[0],p]
    if mode=='expanded':
        for inner,outer in [(.3,.7),(.4,.8),(.5,.9),(.7,.9)]:
            rows.append(dict(id=f'ann_{inner}_{outer}',name=f'환형 {inner:.1f}–{outer:.1f}',Shape='annular',SigmaIn=inner,SigmaOut=outer))
        for rot,width in [(0,20),(0,45),(90,20),(90,45),(45,30),(-45,30)]:
            rows.append(dict(id=f'dip_{rot}_{width}',name=f'2방향 {rot}° / {width}°',Shape='dipolecirc',SigmaIn=.6,SigmaOut=.8,OpenAngle=math.radians(width),RotateAngle=math.radians(rot)))
        for rot in [0,45]:
            rows.append(dict(id=f'quad_wide_{rot}',name=f'4방향 {rot}° / 넓게',Shape='multipole',SigmaCenter=.65,SigmaRadius=.23,PoleNumber=4,RotateAngle=math.radians(rot)))
    if mode not in ('standard','expanded'):raise ValueError('지원하지 않는 탐색 모드')
    for p in rows:validate_source(p)
    return rows

def validate_source(p):
    if not isinstance(p,dict):raise ValueError('조명 설정이 필요합니다.')
    allowed={'id','name','Shape','SigmaIn','SigmaOut','OpenAngle','RotateAngle','SigmaCenter','SigmaRadius','PoleNumber'}
    if set(p)-allowed:raise ValueError('지원하지 않는 조명 속성')
    for k,v in p.items():
        if k not in ('id','name','Shape') and (not isinstance(v,(int,float)) or not math.isfinite(v)):raise ValueError('조명 수치는 유한해야 합니다.')
    shape=p.get('Shape')
    if shape in ('annular','dipolecirc'):
        if not 0<=p['SigmaIn']<p['SigmaOut']<=.95:raise ValueError('0 ≤ 내부 σ < 외부 σ ≤ 0.95 필요')
        if shape=='dipolecirc' and not .1<=p['OpenAngle']<=math.pi/2:raise ValueError('조명 개방각이 범위를 벗어났습니다.')
    elif shape=='multipole':
        if p.get('PoleNumber')!=4 or not .05<=p['SigmaRadius']<=.35 or not .2<=p['SigmaCenter']<=.85 or p['SigmaCenter']+p['SigmaRadius']>1:raise ValueError('4방향 조명 반경 조건을 확인하세요.')
    else:raise ValueError('지원하지 않는 조명 형상')
    if abs(p.get('RotateAngle',0))>math.pi/2:raise ValueError('회전각 범위: -90°~90°')

def rank(rows,objective='robust'):
    nominal=[r['iou'] for r in rows if r['focus']==0 and r['dose']==1]
    if not rows or not nominal:raise ValueError('정초점·기준 노광량 결과가 필요합니다.')
    w=min(r['iou'] for r in rows);n=float(np.mean(nominal))
    if objective=='robust':return w,n
    if objective=='nominal':return n,w
    raise ValueError('잘못된 선택 기준')

def aggregate(cid,name,rows,objective):
    w,n=rank(rows,'robust')
    return dict(id=cid,name=name,worst=w,nominal=n,mean=float(np.mean([r['iou'] for r in rows])),score=list(rank(rows,objective)),rows=rows)

def evaluate(a,t,threshold,focus,pattern_id,doses=DOSES):
    return [dict(pattern=pattern_id,focus=float(focus),**r) for r in metrics(a,t,threshold,doses)]

def pareto(items):
    return [x['id'] for x in items if not any(y['nominal']>=x['nominal'] and y['worst']>=x['worst'] and (y['nominal']>x['nominal'] or y['worst']>x['worst']) for y in items)]

def edge_metrics(pred,target):
    # Symmetric nearest-boundary distance, not industry contour-normal EPE.
    pred=np.asarray(pred,bool);target=np.asarray(target,bool)
    pe=pred & ~binary_erosion(pred,border_value=0);te=target & ~binary_erosion(target,border_value=0)
    if not pe.any() or not te.any():return dict(mean_px=None,p95_px=None,max_px=None,reason='empty_boundary')
    distances=np.concatenate([distance_transform_edt(~pe)[te],distance_transform_edt(~te)[pe]])
    return dict(mean_px=float(distances.mean()),p95_px=float(np.percentile(distances,95)),max_px=float(distances.max()),reason=None)

def fingerprint(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def validate_job(c):
    if c.get('version')!=VERSION:raise ValueError('실험 버전이 다릅니다.')
    if c.get('objective') not in ('robust','nominal'):raise ValueError('선택 기준 오류')
    if not 1<=len(c.get('patterns',[]))<=4:raise ValueError('탐색 패턴은 1~4개입니다.')
    ids=[x['id'] for x in c['patterns']]
    if len(set(ids))!=len(ids) or any(not x.replace('_','').isalnum() for x in ids):raise ValueError('패턴 ID 오류')
    if c.get('holdout') and c['holdout']['id'] in ids:raise ValueError('검증 패턴 ID 중복')
    candidates(c['mode'],c.get('custom'))
    if c.get('focus') not in ([0.],FOCUS):raise ValueError('초점 표본 오류')
    if not .1<=c['accept_iou']<=1:raise ValueError('합격 IoU 범위 오류')
