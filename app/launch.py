from pathlib import Path
import json,sys,subprocess,socket,os
HERE=Path(__file__).resolve().parent

def main():
    config=json.loads((HERE/'installation.json').read_text(encoding='utf-8'))
    port=None
    for candidate in range(8581,8606):
        with socket.socket() as sock:
            try:sock.bind(('127.0.0.1',candidate));port=candidate;break
            except OSError:pass
    if port is None:raise SystemExit('사용 가능한 로컬 포트가 없습니다. 이전 Mask Studio 창을 종료한 뒤 다시 실행하세요.')
    command=[sys.executable,'-m','streamlit','run',str(HERE/'app.py'),'--server.address','127.0.0.1','--server.port',str(port),'--server.headless','false','--browser.gatherUsageStats','false','--browser.serverAddress','127.0.0.1']
    print('Mask Studio 10 | Design Workbench',flush=True)
    print('Open: http://127.0.0.1:'+str(port),flush=True)
    print('Keep this window open while using the dashboard.',flush=True)
    return subprocess.call(command,cwd=HERE,env=os.environ|{'MASKSTUDIO_ROOT':config['root'],'PYTHONIOENCODING':'utf-8'})
if __name__=='__main__':raise SystemExit(main())
