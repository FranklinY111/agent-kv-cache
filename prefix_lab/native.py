"""Single local llama.cpp process. No calls to external endpoints."""
import http.client,subprocess,time,socket,json,os,hashlib
from data import EXE,MODEL,dump
from contextlib import contextmanager

@contextmanager
def server(folder,slots=1,metrics=False):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    args=[str(EXE),'-m',str(MODEL),'-ngl','99','-np',str(slots),'-c',str(8192*slots),
          '-b','2048','-ub','512','-fa','on','--no-kv-unified','--cache-ram','0',
          '--no-cache-idle-slots','--cache-reuse','0','--no-context-shift','--no-ui',
          '--slots','--slot-save-path',str(folder),'--reasoning','off',
          '--host','127.0.0.1','--port',str(port),'-lv','2']
    if metrics:
        args.extend(['--metrics','--cont-batching'])
    with (folder/'server.log').open('w',encoding='utf8') as log:
        print(dump(args),file=log,flush=True)
        p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        try:
            api=Client(port)
            for _ in range(300):
                if p.poll() is not None: raise RuntimeError((folder/'server.log').read_text()[-1300:])
                try:
                    if api.http('/health')['status']=='ok':break
                except (OSError,RuntimeError): pass
                time.sleep(.2)
            else: raise RuntimeError('llama.cpp readiness timeout')
            yield api
        finally:
            if p.poll() is None:p.terminate()
            p.wait(timeout=15)

class Client:
    def __init__(self,port):
        self.port=port
    def metrics(self):
        """Scalar counters/gauges from llama.cpp's Prometheus endpoint."""
        c=http.client.HTTPConnection('127.0.0.1',self.port,timeout=120)
        try:
            c.request('GET','/metrics')
            res=c.getresponse()
            if res.status!=200:raise RuntimeError((res.status,res.read()[:600]))
            result={}
            for line in res.read().decode().splitlines():
                if not line or line.startswith('#'):continue
                name,value,*_=line.split()
                if '{' not in name:
                    result[name.removeprefix('llamacpp:')]=float(value)
            return result
        finally:c.close()
    def http(self,path,body=None,stream_start=None):
        c=http.client.HTTPConnection('127.0.0.1',self.port,timeout=120)
        try:
            if body is not None:c.request('POST',path,dump(body).encode(),{'Content-Type':'application/json'})
            else:c.request('GET',path)
            res=c.getresponse()
            if res.status!=200:raise RuntimeError((res.status,res.read()[:600]))
            if stream_start is None:return json.loads(res.read())
            parts=[]
            ttft=None
            tm=None
            for l in res:
                if not l.startswith(b'data: '):continue
                data=l[6:].strip()
                if data==b'[DONE]':break
                a=json.loads(data)
                if a.get('content'):
                    if ttft is None:ttft=(time.perf_counter()-stream_start)*1000
                    parts.append(a['content'])
                if a.get('timings'):tm=a['timings']
            wall=(time.perf_counter()-stream_start)*1000
            if not tm or not ttft:raise RuntimeError((parts,tm))
            return dict(text=''.join(parts),ttft_ms=ttft,wall_ms=wall,**{k:tm[k] for k in
                   ['prompt_n','cache_n','predicted_n','prompt_ms','predicted_ms']})
        finally:c.close()
    def erase(self,i=0):
        self.http(f'/slots/{i}?action=erase',{})
    def template(self,system,user):
        return self.http('/apply-template',dict(messages=[dict(role='system',content=system),
            dict(role='user',content=user)],chat_template_kwargs=dict(enable_thinking=False)))['prompt']
    def tokens(self,text):
        return self.http('/tokenize',dict(content=text,add_special=True,parse_special=True))['tokens']
    def run(self,ids,grammar,n=48,slot=0,cache=True):
        assert len(ids)+n+16<8192
        body=dict(prompt=ids,id_slot=slot,cache_prompt=cache,temperature=0,seed=42,
                  n_predict=n,stream=True,grammar=grammar,return_tokens=True)
        r=self.http('/completion',body,time.perf_counter())
        assert len(ids)==r['prompt_n']+r['cache_n'],(len(ids),r)
        r.update(input_n=len(ids),sha256=hashlib.sha256(dump(ids).encode()).hexdigest())
        return r
