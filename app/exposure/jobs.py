from pathlib import Path
import os,sys,json,time,subprocess
from core import write_json
HERE=Path(__file__).resolve().parent

def alive(pid):
    if not isinstance(pid,int) or pid<=0:return False
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        k=ctypes.WinDLL('kernel32',use_last_error=True)
        k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];k.OpenProcess.restype=wintypes.HANDLE
        h=k.OpenProcess(0x1000,False,pid)
        if not h:return False
        try:
            code=wintypes.DWORD();k.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
            return bool(k.GetExitCodeProcess(h,ctypes.byref(code))) and code.value==259
        finally:k.CloseHandle.argtypes=[wintypes.HANDLE];k.CloseHandle(h)
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False
    except PermissionError:return True

def read_json(path,default=None):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (ValueError,OSError):return default

def launch(out):
    out=Path(out);lock=out/'worker.lock'
    if lock.exists():
        try:pid=int(lock.read_text())
        except ValueError:raise RuntimeError('실행 잠금 파일이 손상되었습니다. 새 실험을 생성하세요.')
        if alive(pid):raise RuntimeError('이 실험은 이미 실행 중입니다.')
        lock.unlink()
    (out/'STOP').unlink(missing_ok=True)
    write_json(out/'status.json',dict(state='queued',message='계산 시작 준비',updated=time.time(),completed=0,total=0))
    try:
        with (out/'worker.log').open('a',encoding='utf-8') as log:
            p=subprocess.Popen([sys.executable,str(HERE/'worker.py'),'--config',str(out/'config.json')],cwd=HERE,stdout=log,stderr=subprocess.STDOUT,env=os.environ|{'PYTHONIOENCODING':'utf-8'})
        write_json(HERE/'active.json',dict(out=str(out),pid=p.pid))
        return p
    except Exception as e:
        write_json(out/'status.json',dict(state='error',message=str(e)));raise

def get_active():
    active=read_json(HERE/'active.json',{});out=Path(active['out']) if active.get('out') else None
    state=read_json(out/'status.json',{}) if out else {}
    if state.get('state') in ('running','queued') and not alive(active.get('pid')):
        state=dict(state,state='interrupted',message='계산 프로세스가 종료되었습니다. 완료된 배열에서 이어서 실행할 수 있습니다.')
    return out,state
