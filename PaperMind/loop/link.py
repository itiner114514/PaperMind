"""Attach the ML service. Check the public model status separately from optional webhooks."""
from loop.connector import *
def attach(pid):
    def find():
        return next((m for m in api('GET','ml/?project='+str(pid)) if m['url'].rstrip('/')==APP),None)
    obj=find()
    if not obj:
        try:api('POST','ml/',dict(project=pid,title='PaperMind',url=APP,is_interactive=False))
        except RuntimeError:
            # Some servers reject local webhook creation after registering the ML route.
            if not find():raise
        obj=find()
    if not obj or obj['state']!='CO':raise RuntimeError('ML backend is not connected')
    print('ML',obj['id'],obj.get('state'),obj.get('model_version'))
    return obj['id']
if __name__=='__main__':attach(project('课堂复核'))
