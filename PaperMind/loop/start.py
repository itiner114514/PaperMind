"""Start only the local course services. Never print credentials. Ctrl+C stops managed children."""
import time,sys,subprocess,webbrowser,signal,os
from loop.connector import *
from loop.link import attach
children=[]
def wait_for(port,path,cmd,log):
    url=f'http://127.0.0.1:{port}'+path
    def ready():
        try:return session.get(url,timeout=1).ok
        except requests.RequestException:return False
    if ready():return
    proc=subprocess.Popen(cmd,cwd=root,stdout=(private/log).open('ab'),stderr=subprocess.STDOUT)
    children.append(proc)
    for i in range(180):
        if proc.poll() is not None:break
        if ready():return
        time.sleep(1)
    raise RuntimeError('Check '+str(private/log))
if __name__=='__main__':
    from loop.lsserver import root
    os.umask(0o077);credentials()
    try:
        wait_for(18081,'/health',[sys.executable,'-m','loop.lsserver'],'server.log')
        wait_for(18082,'/health',[sys.executable,'-m','uvicorn','loop.service:app','--host','127.0.0.1','--port','18082'],'api.log')
        wait_for(18083,'/health',[sys.executable,'-m','uvicorn','loop.timing:app','--host','127.0.0.1','--port','18083'],'timing.log')
        wait_for(18084,'/health',[sys.executable,'-m','uvicorn','loop.classroom:app','--host','127.0.0.1','--port','18084'],'classroom.log')
        pid=project('课堂复核');attach(pid)
        print(APP,'标注平台',LS,'本机私密登录信息见 .loop-private/login.json。仅使用 USERNAME 和 PASSWORD，请勿发送此文件。',flush=True)
        if '--classroom' in sys.argv:
            subprocess.run(['open','-a','Google Chrome','http://127.0.0.1:18084/demo?review=051&wide=1#p10'],check=True)
        elif '--no-browser' not in sys.argv:webbrowser.open(APP)
        while children and all(p.poll() is None for p in children):time.sleep(3)
    except KeyboardInterrupt:pass
    finally:
        for p in children[::-1]:
            if p.poll() is None:p.terminate()
