"""Headless file:// smoke test, including choosing a trial and seeking seven local videos."""
from pathlib import Path
import sys
import base64
import urllib.request
import socket
import time
import subprocess
import json
import tempfile

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/"outputs/vd25_start_20261223"


def check(html,target):
    target.mkdir(parents=True,exist_ok=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(method,route,payload=None):
        raw=json.dumps(payload).encode() if payload is not None else None
        req=urllib.request.Request(f"http://127.0.0.1:{port}"+route,method=method,data=raw,
                                   headers={"Content-Type":"application/json"})
        try:
            with opener.open(req,timeout=35) as stream:
                return json.load(stream)["value"]
        except urllib.error.HTTPError as e:
            raise RuntimeError(e.read().decode()[:360]) from e

    with tempfile.TemporaryDirectory(dir=target) as prof,(target/"browser.log").open("w") as log:
        drv=subprocess.Popen(["geckodriver","--host","127.0.0.1","--port",str(port),"--profile-root",prof],
                             stdout=log,stderr=subprocess.STDOUT)
        session=None
        try:
            for _ in range(80):
                try:
                    if request("GET","/status")["ready"]:break
                except OSError:time.sleep(.12)
            key=request("POST","/session",{"capabilities":{"alwaysMatch":{
                "browserName":"firefox","moz:firefoxOptions":{"args":["-headless"],
                "prefs":{"media.autoplay.default":0,"browser.shell.checkDefaultBrowser":False}}}}})
            session="/session/"+key["sessionId"]
            def js(body):
                code="const el=id=>document.getElementById(id),v=el('film');"+body
                return request("POST",session+"/execute/sync",dict(script=code,args=[]))
            def wait(expr):
                for _ in range(70):
                    if js("return "+expr):return
                    time.sleep(.1)
                raise TimeoutError((expr,js("return [document.title,v?.error?.message,v?.readyState,el('metrics')?.innerText]")))
            def snap(name):
                (target/(name+".png")).write_bytes(base64.b64decode(request("GET",session+"/screenshot")))
            request("POST",session+"/window/rect",dict(width=1460,height=1110))
            request("POST",session+"/url",dict(url=html.resolve().as_uri()))
            wait("window.viewerReady===true && el('metrics').innerText.includes('49 / 100')")
            assert js("return el('rateN').innerText.includes('155,900') && el('rates').innerText.includes('72.1%')")
            snap("top")
            times=[]
            for kind,expected in (("long",93.72),("legacy",23),("rear",20),("optics",21),
                                  ("full",51.68),("comparison",22.0),("nozzle",18.0)):
                js(f"el('{kind}').click()")
                wait(f"v.readyState>=1 && Math.abs(v.duration-{expected})<0.02 && !v.error")
                assert js("return v.src===el('movieLink').href")
                js("el('chapters').querySelectorAll('button')[2].click()")
                wait("v.currentTime>6 && !v.paused && v.readyState>=2")
                t=js("v.pause();return [v.duration,v.currentTime,v.videoWidth,v.videoHeight]")
                assert abs(t[0]-expected)<.02 and t[2:]==[1600,900]
                times.append(t)
            print("Verified local playback",times,flush=True)
            wait("document.querySelectorAll('#recovery img').length===2 && Array.from(document.querySelectorAll('#recovery img')).every(x=>x.complete && x.naturalWidth>0)")
            assert js("const ids=Array.from(document.querySelectorAll('[id]'),e=>e.id);return new Set(ids).size===ids.length")
            for name in ("field","recovery","optical","scores"):
                if js(f"return el('{name}').hidden"):continue
                js(f"el('{name}').scrollIntoView()")
                if name!="scores":
                    snap(name)
            snap("tracking")
            info=js("""
            const select=(k,v)=>{el(k).value=v;el(k).dispatchEvent(new Event('change'))};
            let trials=0,categories=0,plots=0;
            const available=Array.from(el('suite').options,o=>o.value);
            for (let s of available){
              select('suite',s);
              trials+=el('run').length;
              if(el('metrics').innerText.includes('NaN')) throw new Error('invalid rate '+s);
              for (let group of Array.from(el('group').options,x=>x.value)){
                select('group',group);categories++;
                if(!el('run').length || !el('caseDetails').rows.length)throw new Error('empty group '+s);
                const n=el('run').length-1;
                select('run',el('run').options[n].value);
                if(!el('trace').hidden){
                  for(let name of ['lateral','speed','height']){
                    el(name).click();
                    el('scrub').value=el('scrub').max;
                    el('scrub').dispatchEvent(new Event('input'));
                    if(el('curve').innerHTML.includes('NaN') || !el('cross') || el('tick').innerText.includes('NaN')) throw new Error('bad plot');
                  }
                  plots++;
                }
              }
            }
            select('suite','primary');
            if(!el('info').innerText.includes('8210')) throw new Error('wrong example');
            el('scrub').value=el('scrub').max;
            el('scrub').dispatchEvent(new Event('input'));
            if(!el('tick').innerText.includes('已停车')) throw new Error('unexpected extrapolation');
            for (const o of el('foot').options){
                select('foot',o.value);
                if(!el('footChart').querySelector('svg') || /NaN|undefined/.test(el('footChart').innerHTML+el('footNote').innerText)) throw new Error('missing force trace');
            }
            if(!el('field').hidden){
                if(el('startOffset').length!==4) throw new Error('legacy groups');
                for(const o of el('startOffset').options){
                    select('startOffset',o.value);
                    for(const id of ['legacyCounts','legacyScores']){
                        if(el(id).rows.length!==3 || /NaN|undefined/.test(el(id).innerText))throw new Error('legacy table');
                    }
                }
                select('startOffset','all');
            }
            if(available.length===13 && (trials!==690 || el('foot').length!==5 || el('field').hidden || el('optical').hidden || el('opticalTable').rows.length!==3 || el('factorsTable').rows.length!==5))
                throw new Error('incomplete report');
            return [available.length,trials,categories,plots];
            """)
            js("el('matrix').scrollIntoView()")
            snap("height_groups")
            js("""
            const m=el('cells'), cells=m.querySelectorAll('button');
            if(cells.length!==100 || m.children.length!==110)throw new Error("matrix incomplete");
            for (let i=0;i<10;i++){
                const name=m.children[i*11].textContent;
                for(let j=0;j<10;j++)if(!cells[i*10+j].title.startsWith(name+' · ')) throw new Error('group order');
                const b=cells[i*10+(i+3)%10];
                b.click();
                if(b.dataset.trial!==el('run').value || !el('info').innerText.includes(b.title.split(' · ')[1].trim().split('　')[0]))throw new Error('link '+i);
            }
            if(!el('requestChart').querySelector('svg') || el('requestChart').innerHTML.includes("NaN"))throw new Error('command plot');
            el('group').value='all'; el('group').dispatchEvent(new Event("change"));
            """)
            js("el('trip').scrollIntoView()")
            snap("trip")
            js("el('runs').scrollIntoView()")
            snap("case")
            js("el('limits').scrollIntoView()")
            snap("latency")
            request("POST",session+"/window/rect",dict(width=410,height=965))
            js("""const src=location.href,body=document.body;body.replaceChildren();
                  body.style.margin='0';let m=document.createElement('iframe');m.id='mobile';
                  m.style='display:block;width:360px;height:875px;border:0';body.append(m);m.src=src""")
            wait("el('mobile').contentWindow?.viewerReady")
            wait("el('mobile').contentDocument.documentElement.scrollWidth<=360")
            snap("mobile")
            print("Suites, routes, filters, plots",info,"mobile width 360 passed",flush=True)
            (target/"viewer.json").write_text(json.dumps(dict(playback=times,checks=info,width=360),indent=2)+"\n")
        finally:
            try:
                if session:request("DELETE",session)
            finally:
                drv.terminate()
                drv.wait(timeout=15)


if __name__=="__main__":
    check(Path(sys.argv[1]) if len(sys.argv)>1 else OUT/"index.html",OUT/"check")
