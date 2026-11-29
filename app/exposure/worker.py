"""Resumable source search. Raw aerial cache is bound to inputs, code and optics."""
from pathlib import Path
import argparse,json,time,os,traceback,csv,zipfile,html,io
import numpy as np
from PIL import Image
from core import OPTICS,binary,digest,write_json
from research_core import VERSION,DOSES,AUDIT_FOCUS,AUDIT_DOSES,candidates,validate_job,evaluate,aggregate,edge_metrics,fingerprint,pareto
class Stopped(Exception):pass

def run(config,engine_factory=None):
    validate_job(config)
    if engine_factory is None:
        from engine import Engine
        engine_factory=Engine
    out=Path(config['out']);out.mkdir(parents=True,exist_ok=True)
    # O_EXCL prevents concurrent workers writing a shared experiment.
    lock=out/'worker.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError('이 실험의 실행 잠금이 남아 있습니다. 실행 중인지 확인하세요.')
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    started=time.time();calls=0;cache_hits=0;completed=0
    def status(state,message,**kwargs):
        write_json(out/'status.json',dict(state=state,message=message,pid=os.getpid(),updated=time.time(),elapsed=time.time()-started,calls=calls,cache_hits=cache_hits,completed=completed,total=len(candidates(config['mode'],config.get('custom'))),**kwargs))
    def checkpoint():
        if (out/'STOP').exists():raise Stopped()
    try:
        status('running','광학 엔진과 입력 검증 중')
        engine=engine_factory(config['root']);sources=candidates(config['mode'],config.get('custom'));ids={p['id']:p for p in sources}
        inputs={}
        for item in config['patterns']+([config['holdout']] if config.get('holdout') else []):
            pid=item['id'];t=binary(np.load(out/(pid+'_target.npy'),allow_pickle=False));m=binary(np.load(out/(pid+'_mask.npy'),allow_pickle=False))
            if t.sum() in (0,t.size):raise ValueError('흰색/검은색 영역이 모두 있는 목표가 필요합니다.')
            inputs[pid]=(t,m)
        identity=dict(config={k:v for k,v in config.items() if k not in ('out','root','title','created')},
            arrays={k:[digest(t),digest(m)] for k,(t,m) in inputs.items()},optics=OPTICS,source_hashes=engine.hashes,
            code={f:fingerprint((Path(__file__).parent/f).read_text(encoding='utf-8')) for f in ['worker.py','engine.py','core.py','research_core.py','coordinate_adapter.py']})
        sig=fingerprint(identity)
        if (out/'identity.json').exists():
            if json.loads((out/'identity.json').read_text(encoding='utf-8'))['fingerprint']!=sig:raise RuntimeError('입력·설정·광학 소스가 변경되어 이전 계산을 재사용할 수 없습니다. 새 실험을 시작하세요.')
        else:write_json(out/'identity.json',dict(fingerprint=sig,details=identity))
        cache=out/'aerial';cache.mkdir(exist_ok=True)
        def publish_live(pid,maskkey,p,focus,a,cached):
            if pid!=config['patterns'][0]['id'] or maskkey!='mask' or pid not in thresholds:return
            t,m=inputs[pid]
            write_json(out/'live.json',dict(name=p['name'],source_id=p['id'],focus=float(focus),threshold=thresholds[pid],aerial=a.tolist(),target=t.tolist(),mask=m.tolist(),source=engine.source(p).tolist(),cached=cached,updated=time.time()))
        def aerial(pid,maskkey,p,focus,fresh=False):
            nonlocal calls,cache_hits
            checkpoint();file=cache/(pid+'_'+maskkey+'_'+p['id']+'_'+str(float(focus))+'.npy')
            if file.exists() and not fresh:
                a=np.load(file,allow_pickle=False)
                if a.shape!=(81,81) or not np.isfinite(a).all():raise ValueError('저장된 광학 배열 오류')
                cache_hits+=1;publish_live(pid,maskkey,p,focus,a,True);return a
            t,m=inputs[pid];a=engine.simulate(t if maskkey=='target' else m,p,float(focus));calls+=1
            if not fresh:
                temp=file.with_suffix('.tmp')
                with temp.open('wb') as f:np.save(f,a,allow_pickle=False)
                temp.replace(file)
            publish_live(pid,maskkey,p,focus,a,False)
            return a
        thresholds={}
        for pid in inputs:
            status('running',pid+' 기준 임계값 계산 중');thresholds[pid]=float(aerial(pid,'target',sources[0],0).max())*.5
            if thresholds[pid]<=0:raise ValueError('양의 기준 임계값을 얻지 못했습니다.')
        all_candidates=[];trajectory=[];best=None
        for p in sources:
            rows=[]
            for item in config['patterns']:
                pid=item['id']
                for focus in config['focus']:
                    status('running',f"{p['name']} · {item['name']} · 초점 {focus:g} nm",candidate=p['id'])
                    a=aerial(pid,'mask',p,focus)
                    rows+=evaluate(a,inputs[pid][0],thresholds[pid],focus,pid)
            c=aggregate(p['id'],p['name'],rows,config['objective']);c['parameters']=p
            all_candidates.append(c)
            if best is None or tuple(c['score'])>tuple(best['score']):best=c
            completed+=1
            trajectory.append(dict(step=completed,candidate=p['id'],name=p['name'],best_id=best['id'],best_worst=best['worst'],best_nominal=best['nominal']))
            write_json(out/'progress.json',dict(candidates=all_candidates,trajectory=trajectory,thresholds=thresholds,best=best['id']))
        # Independent fresh execution validates selected nominal result for every search pattern.
        for item in config['patterns']:
            pid=item['id'];status('running',item['name']+' 선택 조명 재계산 검증 중')
            expected=aerial(pid,'mask',ids[best['id']],0)
            actual=aerial(pid,'mask',ids[best['id']],0,True)
            if not np.allclose(expected,actual,rtol=1e-5,atol=1e-6):raise RuntimeError('최선 조명의 독립 재계산 결과가 일치하지 않습니다.')
        # Audit ALL search patterns, plus optional holdout. This does not re-rank sources.
        audit=[]
        for item in config['patterns']+([config['holdout']] if config.get('holdout') else []):
            pid=item['id'];role='holdout' if item==config.get('holdout') else 'search'
            for sid in dict.fromkeys([sources[0]['id'],best['id']]):
                for focus in AUDIT_FOCUS:
                    status('running',f"정밀 검증 · {item['name']} · {ids[sid]['name']} · {focus:g} nm")
                    a=aerial(pid,'mask',ids[sid],focus)
                    for row in evaluate(a,inputs[pid][0],thresholds[pid],focus,pid,AUDIT_DOSES):audit.append(dict(source=sid,role=role,**row))
        # Controlled 2x2 comparison on main target: mask effect vs illumination effect.
        main=config['patterns'][0]['id'];comparison=[]
        for mk in ['target','mask']:
            for sid in dict.fromkeys([sources[0]['id'],best['id']]):
                status('running','마스크 × 조명 교차 비교 중')
                a=aerial(main,mk,ids[sid],0);row=evaluate(a,inputs[main][0],thresholds[main],0,main,[1.])[0]
                comparison.append(dict(mask=mk,source=sid,edge=edge_metrics(a>=thresholds[main],inputs[main][0]),**row))
        for p in sources:
            samples=engine.source(p);np.savetxt(out/(p['id']+'_source.csv'),samples,delimiter=',',header='x,y,weight',comments='')
        for pid,(t,m) in inputs.items():
            for label,arr in [('target',t),('mask',m)]:
                np.savetxt(out/(pid+'_'+label+'.csv'),arr,delimiter=',',fmt='%d')
                Image.fromarray((arr*255).astype('uint8')).save(out/(pid+'_'+label+'.png'))
        save_csv(out/'search_metrics.csv',[dict(source=c['id'],**r) for c in all_candidates for r in c['rows']])
        save_csv(out/'audit_metrics.csv',audit)
        report=dict(version=VERSION,config=config,identity=sig,thresholds=thresholds,candidates=all_candidates,selected=best['id'],trajectory=trajectory,
                    pareto=pareto(all_candidates),audit=audit,comparison=comparison,calls=calls,cache_hits=cache_hits,elapsed_seconds=time.time()-started,
                    coordinate_version='pixel_spectrum_yx_to_xy_v1',normalization='TorchLitho source-specific open-field normalization; no image maximum normalization',
                    limitations='Bounded parameter search, not gradient SMO. Sampled IoU acceptance, not calibrated production process window. Edge metric is symmetric boundary distance in pixels, not industry EPE.')
        write_json(out/'summary.json',report)
        from reporting import build_report
        build_report(out,report)
        with zipfile.ZipFile(out/'exposure_result.zip','w',zipfile.ZIP_DEFLATED) as z:
            for file in out.rglob('*'):
                if file.is_file() and file.name not in ['exposure_result.zip','worker.lock','STOP','worker.log','status.json'] and file.suffix in ('.csv','.json','.npy','.png','.html'):
                    z.write(file,file.relative_to(out))
        status('complete','검증과 결과 저장 완료',selected=best['id'])
    except Stopped:
        status('stopped','일시정지됨 · 완료된 광학 계산에서 이어서 실행할 수 있습니다.')
    except Exception as e:
        status('error',str(e),traceback=traceback.format_exc());raise
    finally:lock.unlink(missing_ok=True)

def save_csv(path,rows):
    if not rows:return
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    config=json.loads(Path(args.config).read_text(encoding='utf-8'))
    try:run(config)
    except Exception:traceback.print_exc();raise SystemExit(1)
