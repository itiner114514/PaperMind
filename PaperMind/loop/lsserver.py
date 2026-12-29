"""Private local Label Studio instance. Uses only the supported CLI and public API."""
from pathlib import Path
import os, secrets, json
root=Path(__file__).resolve().parents[1]
private=root/'.loop-private'
def credentials():
    private.mkdir(mode=0o700,exist_ok=True)
    p=private/'login.json'
    if not p.exists():
        with os.fdopen(os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'w') as f:
            json.dump({'USERNAME':'operator@papermind.local','PASSWORD':secrets.token_urlsafe(20),'USER_TOKEN':secrets.token_hex(20)},f)
    return json.loads(p.read_text())
if __name__=='__main__':
    os.umask(0o077)
    info=credentials()
    os.environ.update({'LABEL_STUDIO_'+k:v for k,v in info.items()})
    os.environ.update(LABEL_STUDIO_BASE_DATA_DIR=str(private/'ls'),LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK='true',
       LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED='false',LABEL_STUDIO_DISABLE_ANALYTICS='true',COLLECT_ANALYTICS='false',
       LABEL_STUDIO_ENABLE_LEGACY_API_TOKEN='true',LABEL_STUDIO_ML_TIMEOUT_PREDICT='90',LABEL_STUDIO_ML_TIMEOUT_SETUP='30',
       LABEL_STUDIO_ML_BLOCK_LOCAL_IP='false',NO_PROXY='127.0.0.1,localhost')
    cmd=str(root/'.lsenv/bin/label-studio')
    os.execv(cmd,[cmd,'start','--no-browser','--internal-host','127.0.0.1','--port','18081','--enable-legacy-api-token','--log-level','WARNING'])
