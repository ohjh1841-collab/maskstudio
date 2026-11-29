"""Background supervisor: local job logs, atomic status, cooperative stop flag."""
from pathlib import Path
import subprocess,sys,os,json,time,re,traceback
from workspace_core import atomic_json

def run(job):
    job=Path(job).resolve();spec=json.loads((job/'request.json').read_text(encoding='utf-8'))
    state=dict(status='running',iteration=0,iterations=spec['iterations'],started=time.time(),mode=spec['mode'],result=None)
    atomic_json(job/'status.json',state)
    cmd=[sys.executable,'-u',str(Path(__file__).with_name('edge_worker.py' if spec['mode']=='edge' else 'worker.py')),'--root',spec['root'],'--image',str(job/'target.png'),'--iterations',str(spec['iterations']),'--tv-weight',str(spec['tv_weight']),'--mode',spec['mode'],'--destination',str(job/'result'),'--stop-file',str(job/'STOP')]
    if spec['mode']=='manual':cmd+=['--mask-image',str(job/'mask.png')]
    try:
        with (job/'execution.log').open('w',encoding='utf-8') as log:
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=os.environ|{'PYTHONIOENCODING':'utf-8'},cwd=Path(__file__).parent)
            state['worker_pid']=proc.pid;atomic_json(job/'status.json',state)
            for line in proc.stdout:
                log.write(line);log.flush()
                m=re.search(r'반복\s+(\d+)\s*\|',line)
                if m:state['iteration']=int(m[1]);atomic_json(job/'status.json',state)
                if line.startswith('MASKSTUDIO_RESULT='):state['result']=line.strip().split('=',1)[1]
            code=proc.wait()
        summary=Path(state['result'])/'summary.json' if state['result'] else None
        if code==0 and summary and summary.exists():
            s=json.loads(summary.read_text(encoding='utf-8'));state['status']='stopped' if s.get('stopped') else 'completed'
            state['iteration']=s.get('completed_iteration',state['iteration'])
            atomic_json(Path(state['result'])/'workspace.json',spec['workspace'])
        else:state.update(status='failed',error=f'계산 프로세스 종료 코드: {code}. 실행 로그를 확인하세요.')
    except Exception:
        state.update(status='failed',error=traceback.format_exc())
    state['finished']=time.time();atomic_json(job/'status.json',state)
if __name__=='__main__':run(sys.argv[1])
