"""Exercise the review page in a temporary local headless Firefox profile."""

import json
import base64
from pathlib import Path
import socket
import subprocess
import time
import urllib.request

import sys

base = Path(__file__).resolve().parents[3] / "outputs/vd25_height_20261222"
folder = (base / "check/viewer").resolve()
folder.mkdir(exist_ok=True, parents=True)
url = (Path(sys.argv[1]) if len(sys.argv) > 1 else base / "index.html").resolve().as_uri()


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    profiles = folder / "test-browser"
    profiles.mkdir(exist_ok=True, parents=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def req(method, url, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}" + url,
            method=method,
            headers={"Content-Type": "application/json"},
            data=data,
        )
        with opener.open(request, timeout=24) as response:
            return json.load(response)["value"]

    with (folder / "driver.log").open("w") as log:
        driver = subprocess.Popen(
            ["geckodriver", "--host", "127.0.0.1", "--port", str(port), "--profile-root", str(profiles)],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        path = None
        try:
            for _ in range(60):
                try:
                    if req("GET", "/status")["ready"]:
                        break
                except OSError:
                    time.sleep(0.1)
            session = req(
                "POST",
                "/session",
                {
                    "capabilities": {
                        "alwaysMatch": {
                            "browserName": "firefox",
                            "moz:firefoxOptions": {"args": ["-headless"]},
                        }
                    }
                },
            )
            path = "/session/" + session["sessionId"]

            def js(body):
                body = "const by=id=>document.getElementById(id), v=by('film');\n" + body
                return req("POST", path + "/execute/sync", {"script": body, "args": []})

            req("POST", path + "/url", {"url": url})

            def wait(test):
                for _ in range(50):
                    if js("return " + test):
                        return
                    time.sleep(0.12)
                print(
                    js(
                        "return [v.paused,v.currentSrc,v.duration,v.currentTime,v.muted,v.readyState,v.error?.message,document.documentElement.dataset.loaded]"
                    )
                )
                raise AssertionError(test)

            req("POST", path + "/window/rect", dict(width=1440, height=1070))
            wait("document.documentElement.dataset.loaded==='yes'")
            wait("v.duration>51")

            def snap(name):
                (folder / (name + ".png")).write_bytes(base64.b64decode(req("GET", path + "/screenshot")))

            def element_counts():
                return js(
                    "return ['#versions tbody tr','#bygroup tbody tr','#bars .bar','#trials tbody tr','#graph polyline','#films button'].map(z=>document.querySelectorAll(z).length)"
                )

            assert element_counts() == [5, 10, 8, 100, 2, 6], element_counts()
            assert js(
                "return document.body.innerText.includes('77.4%') && by('cards').innerText.includes('98/100')"
            )
            js("document.documentElement.style.scrollBehavior='auto'")
            snap("desktop")
            durations = []
            for i, duration in enumerate([51.68, 18, 18, 18, 18, 13.24]):
                js(f"by('films').querySelectorAll('button')[{i}].click()")
                wait("v.readyState>=2 && v.currentTime>0 && !v.paused")
                assert js("return v.src===by('videoLink').href && !v.error")
                actual = js("return v.duration")
                assert abs(actual - duration) < 0.02, (i, actual, duration)
                durations.append(actual)
                js("by('marks').querySelectorAll('button')[1].click()")
                wait("v.currentTime>2.2")
                js("by('slow').click()")
                assert js("return v.playbackRate===.5")
                js("by('slow').click();v.pause()")
                if i < 5:
                    js("by('marks').lastElementChild.click()")
                    assert element_counts()[3:5] == [10, 2]
            js(
                "by('failed').checked=false;by('below').checked=false;by('suite').value='primary';by('suite').onchange()"
            )
            for t in ("line1", "hold1", "depth1", "steady1", "trim2"):
                js(f"by('groupVersion').value='{t}';by('groupVersion').onchange()")
                for k in range(10):
                    js("document.querySelectorAll('.pick')[" + str(k) + "].click()")
                    assert element_counts()[3:5] == [10, 2], (t, k, element_counts())
                    assert js(
                        "return !by('bars').innerText.includes('NaN') && !by('trials').innerText.includes('undefined')"
                    )
                js("by('scene').value='all';by('scene').onchange();by('failed').click()")
                assert element_counts()[3:5] == [2, 2]
                assert js(
                    "return by('trials').innerText.includes('8210') && by('trials').innerText.includes('8211')"
                )
            js("by('chartBox').scrollIntoView({block:'center'})")
            snap("flagged")
            for y in range(3):
                js(
                    "by('feature').selectedIndex="
                    + str(y)
                    + ";by('feature').onchange(); const z=by('graph');z.dispatchEvent(new MouseEvent('click',{clientX:z.getBoundingClientRect().left+125,bubbles:true}))"
                )
                assert js(
                    "return by('plotInfo').innerText.includes('trim2') && !by('plotInfo').innerText.includes('NaN')"
                )
            js("by('failed').click();by('below').click()")
            assert 10 < element_counts()[3] < 100
            js("by('below').click(); by('feature').selectedIndex=0;by('feature').onchange()")
            count = js("return by('testSuite').options.length")
            for j in range(count):
                js("by('testSuite').selectedIndex=" + str(j) + ";by('testSuite').onchange()")
                assert js(
                    "return by('stress').querySelectorAll('.stresspick').length>0 && !by('stress').innerText.includes('NaN')"
                )
                subsets = js("return by('stress').querySelectorAll('.stresspick').length")
                for i in range(subsets):
                    js("by('stress').querySelectorAll('.stresspick')[" + str(i) + "].click()")
                    assert element_counts()[3:5] == [10, 2]
                    assert js(
                        "return !['undefined','NaN'].some(x=>by('trials').innerText.includes(x)||by('plotInfo').innerText.includes(x)||by('legend').innerText.includes(x))"
                    )
                    if js("return by('suite').value==='duration'"):
                        assert js("return by('graph').textContent.endsWith('60')")
                        js(
                            "const z=by('graph'),b=z.getBoundingClientRect(); z.dispatchEvent(new MouseEvent('click',{clientX:b.right-48,bubbles:true}))"
                        )
                        assert js(
                            "return Number.parseFloat(by('plotInfo').innerText)>50 && !by('plotInfo').innerText.includes('已停车')"
                        )
            if not url.endswith("preview.html"):
                assert js(
                    "return by('angleTable').querySelectorAll('.anglePick').length===6 && !by('angleTable').innerText.includes('undefined')"
                )
                js("by('angleTable').querySelector('.anglePick').click()")
                assert js(
                    "return by('suite').value==='view30' && by('legend').innerText.includes('原角度')"
                )
                js(
                    "by('framing').querySelector('details').open=true;by('framing').scrollIntoView({block:'start'})"
                )
                wait("by('framing').querySelector('img').naturalWidth===1440")
                snap("angles")
                assert js(
                    "return by('opticalTable').querySelectorAll('.lensPick').length===8 && !by('optical').hidden"
                )
                js("by('optical').scrollIntoView({block:'center'})")
                snap("optics")
                for i in range(8):
                    js(f"by('opticalTable').querySelectorAll('.lensPick')[{i}].click()")
                    assert element_counts()[3:5] == [10, 2]
                js(
                    "by('field').querySelector('details').open=true;by('field').scrollIntoView({block:'center'})"
                )
                wait("Array.from(by('field').querySelectorAll('img')).every(x=>x.naturalWidth>0)")
                snap("field")
                assert js(
                    "return !document.body.innerText.includes('undefined') && !document.body.innerText.includes('NaN')"
                )
            js(
                "const fn=HTMLAnchorElement.prototype.click; HTMLAnchorElement.prototype.click=function(){window._csvName=this.download;window._csvURL=this.href};by('download').click(); HTMLAnchorElement.prototype.click=fn;"
            )
            assert js("return window._csvName.endsWith('.csv') && window._csvURL.startsWith('blob:')")
            js(
                "by('scope').value='all';by('scope').onchange();by('films').firstElementChild.click();v.pause();window.scrollTo(0,0)"
            )
            req("POST", path + "/window/rect", dict(width=395, height=950))
            wait("document.documentElement.scrollWidth<=window.innerWidth")
            snap("narrow")
            js(
                "const f=document.createElement('iframe'); f.id='mobile';f.style='display:block;position:fixed;top:0;left:0;border:none;width:360px;height:830px;z-index:80;background:#111';document.body.appendChild(f);f.src=location.href"
            )
            wait("by('mobile').contentDocument?.documentElement?.dataset.loaded==='yes'")
            wait("by('mobile').contentDocument.documentElement.scrollWidth<=360")
            snap("phone")
            print(
                "Local file verified, playback",
                durations,
                "paired charts and 360 px mobile view, extra suites",
                count,
            )
        finally:
            try:
                if path:
                    req("DELETE", path)
            finally:
                driver.terminate()
                driver.wait(timeout=10)


if __name__ == "__main__":
    main()
