"""UI-only reads of real simulator snapshots. Never simulates or changes results."""
from pathlib import Path
import json,re
import numpy as np

def array(path):
    a=np.loadtxt(path,delimiter=',')
    if a.shape!=(81,81) or not np.isfinite(a).all():raise ValueError('81×81 배열이 필요합니다.')
    return a

def pack(a,label,iteration,kind):
    if a.min()<0 or a.max()>1:raise ValueError('마스크 값 범위 오류')
    return dict(values=np.asarray(a).round(5).ravel().tolist(),label=label,iteration=iteration,kind=kind)

def replay(path, *, live=False, target=None, mode='optimize', identity=None):
    p=Path(path);summary={}
    if not live:
        summary=json.loads((p/'summary.json').read_text(encoding='utf-8-sig'))
        if not isinstance(summary,dict):raise ValueError('잘못된 결과 요약')
        mode=summary.get('mode',mode)
    initial=np.asarray(target) if target is not None else array(p/'target.csv')
    frames=[pack(initial,'초기 마스크',0,'binary')]
    end=summary.get('iteration')
    names=[]
    if mode=='optimize':
        for f in sorted(p.glob('continuous_*.csv')):
            m=re.fullmatch(r'continuous_(\d+)\.csv',f.name)
            if m and (live or end is None or int(m[1])<=int(end)):names.append((int(m[1]),f))
        if len(names)>30:names=[names[i] for i in np.linspace(0,len(names)-1,30).astype(int)]
        for iteration,f in names:
            try:frames.append(pack(array(f),'중간 연속 마스크',iteration,'continuous'))
            except (OSError,ValueError):
                # The worker may be in the middle of writing this one file.
                if not live:raise
    if mode=='edge':
        for f in sorted(p.glob('edge_*.csv')):
            m=re.fullmatch(r'edge_(\d+)\.csv',f.name)
            if m and (live or end is None or int(m[1])<=int(end)):
                try:frames.append(pack(array(f),'채택된 경계 마스크',int(m[1]),'binary'))
                except (OSError,ValueError):
                    if not live:raise
    if not live:frames.append(pack(array(p/'best_binary_mask.csv'),'선택된 이진 마스크',end,'binary'))
    return dict(id=identity or str(p.resolve()),state='live' if live else 'complete',mode=mode,frames=frames,
                selected_iteration=end,mask_threshold=summary.get('mask_threshold'),
                note='격자 높이와 밝기는 마스크 값을 표현합니다. 저장 시점 사이의 움직임은 화면용 보간이며 광학 계산 결과가 아닙니다.')

def home_example():
    data=json.loads(Path(__file__).with_name('morph_demo.json').read_text(encoding='utf-8'))
    target=np.asarray(data['frames'][0]['pixels'])
    initial=np.asarray(data.get('panels',{}).get('initial_aerial',target))
    return dict(target=target.tolist(),before=(initial>=initial.max()*.5).astype(int).tolist())
