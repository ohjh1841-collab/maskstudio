from pathlib import Path
from datetime import datetime
import os,sys,json,subprocess,time
from PIL import Image
from workspace_core import binary,atomic_json

def start_job(root,workspace,mode):
    root=Path(root).resolve();job=root/'maskstudio_jobs'/('job_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));job.mkdir(parents=True,exist_ok=False)
    Image.fromarray(binary(workspace['target'])*255).save(job/'target.png');Image.fromarray(binary(workspace['mask'])*255).save(job/'mask.png')
    request=dict(root=str(root),workspace=workspace,mode=mode,iterations=workspace['iterations'],tv_weight=workspace['tv_weight'])
    atomic_json(job/'request.json',request);atomic_json(job/'status.json',dict(status='queued',iteration=0,iterations=workspace['iterations'],mode=mode,started=time.time()))
    flags=(subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.DETACHED_PROCESS) if os.name=='nt' else 0
    try:
        with (job/'supervisor.log').open('wb') as log:
            subprocess.Popen([sys.executable,str(Path(__file__).with_name('job_runner.py')),str(job)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,cwd=Path(__file__).parent,creationflags=flags,start_new_session=os.name!='nt',env=os.environ|{'PYTHONIOENCODING':'utf-8'})
    except Exception as exc:
        atomic_json(job/'status.json',dict(status='failed',error=str(exc),finished=time.time()));raise
    return job

def list_jobs(root):
    return sorted((Path(root)/'maskstudio_jobs').glob('job_*'),reverse=True)
def read_status(job):return json.loads((Path(job)/'status.json').read_text(encoding='utf-8'))
