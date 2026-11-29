"""Validated workspace documents. Arrays use [y,x]; no resampling on save/load."""
from pathlib import Path
from datetime import datetime
import json, hashlib, os, uuid
import numpy as np
VERSION='10.0'
MODES=['목표 마스크 노광 계산','자동 마스크 역설계','수정 마스크 노광 계산','연구용 경계 보정 기준']
def binary(value):
    a=np.asarray(value)
    if a.shape!=(81,81) or not np.isfinite(a).all() or not np.isin(a,[0,1]).all():
        raise ValueError('81×81 크기의 0/1 이진 배열이 필요합니다.')
    return a.astype(np.uint8)
def digest(a):return hashlib.sha256(binary(a).tobytes()).hexdigest()
def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,path)
def document(name,note,target,mask,iterations,tv,input_preparation=None,parent_result=None):
    iterations=int(iterations);tv=float(tv)
    if iterations not in (20,60,120) or tv not in (.0001,.003,.01):raise ValueError('지원하지 않는 실행 설정입니다.')
    extras={}
    if input_preparation is not None:
        if not isinstance(input_preparation,dict) or input_preparation.get('schema')!='maskstudio.input.v1' or input_preparation.get('target_sha256')!=digest(target):raise ValueError('입력 준비 기록과 목표가 일치하지 않습니다.')
        if len(json.dumps(input_preparation,allow_nan=False))>12000:raise ValueError('입력 준비 기록이 너무 큽니다.')
        extras['input_preparation']=input_preparation
    if parent_result is not None:
        if not isinstance(parent_result,str) or len(parent_result)>1500:raise ValueError('원본 실험 참조 오류')
        extras['parent_result']=parent_result
    return dict(**extras,schema='maskstudio.workspace.v1',app_version=VERSION,name=str(name)[:120],note=str(note)[:4000],saved_at=datetime.now().isoformat(),target=binary(target).tolist(),mask=binary(mask).tolist(),iterations=iterations,tv_weight=tv)
def parse_document(content):
    if len(content)>250000:raise ValueError('작업 파일이 너무 큽니다. 250 KB 이하 JSON을 선택하세요.')
    d=json.loads(content)
    if not isinstance(d,dict) or d.get('schema')!='maskstudio.workspace.v1':raise ValueError('Mask Studio 작업 JSON이 아닙니다.')
    return document(d.get('name','불러온 작업'),d.get('note',''),d['target'],d['mask'],d['iterations'],d['tv_weight'],input_preparation=d.get('input_preparation'),parent_result=d.get('parent_result'))
def save_document(root,d):
    p=Path(root)/'maskstudio_projects'/('workspace_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
    atomic_json(p,d);return p
