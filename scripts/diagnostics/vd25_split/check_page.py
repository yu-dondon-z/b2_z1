"""Exercise the review page in a temporary local headless Firefox profile."""

import json
import base64
from pathlib import Path
import socket
import subprocess
import time
import urllib.request

import sys

base = Path(__file__).resolve().parents[3] / "outputs/vd25_split_20261222"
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
                    time.sleep(0.07)
                print(
                    js(
                        "return [v.paused,v.currentSrc,v.duration,v.currentTime,v.muted,v.readyState,v.error?.message,by('fallback').hidden]"
                    )
                )
                raise AssertionError(test)

            req("POST", path + "/window/rect", dict(width=1440, height=1070))
            wait("v.duration>17")
            assert js("return v.videoWidth===1280 && v.videoHeight===780 && Math.abs(v.duration-18)<.02")
            assert js("return document.querySelectorAll('#kpis article').length===4")
            assert js("return document.documentElement.scrollWidth<=window.innerWidth")
            assert js("return document.querySelectorAll('#bygroup tbody tr').length===10")
            assert js("return document.querySelectorAll('#timings tbody tr').length===8")
            assert js("return document.querySelectorAll('#bars .bar').length===12")
            (folder / "desktop.png").write_bytes(base64.b64decode(req("GET", path + "/screenshot")))
            js("by('window').value='space'; by('window').onchange()")
            assert js(
                "return by('compareTable').innerText.includes('25.3') && by('compareTable').innerText.includes('45.6')"
            )
            for i in range(4):
                js("by('films').querySelectorAll('button')[" + str(i) + "].click()")
                wait("v.readyState>=2 && v.currentTime>0 && !v.paused")
                assert abs(js("return v.duration") - 18.0) < 0.02
                js("v.pause()")
                assert js("return v.src===by('videoLink').href && !v.error")
            assert js("return by('metric').value==='z'")
            js(
                "by('curve').dispatchEvent(new MouseEvent('click',{clientX:by('curve').getBoundingClientRect().x+140,bubbles:true}))"
            )
            wait("v.currentTime>1")
            js("by('speed').click()")
            assert js("return v.playbackRate===0.5")
            for variant in ("line1", "depth1", "r5s"):
                js(f"by('candidate').value='{variant}';by('candidate').onchange()")
                for i in range(10):
                    js("document.querySelectorAll('.pick')[" + str(i) + "].click()")
                    assert js("return document.querySelectorAll('#runs tbody tr').length===10")
                    assert js("return Number(by('scenario').value)") == i
                    js("by('scope').value='" + str(i) + "';by('scope').onchange()")
                    assert js("return !by('bars').innerText.includes('NaN')")
                js("by('failed').click()")
                assert js("return !by('runs').innerHTML.includes('undefined')")
                if variant == "line1":
                    assert js(
                        "return document.querySelectorAll('#runs tbody tr').length===2&&by('runs').innerText.includes('8210')"
                    )
                if variant == "r5s":
                    assert js("return document.querySelectorAll('#runs tbody tr').length===3")
                js("by('failed').click()")
            js(
                "by('candidate').value='line1';by('candidate').onchange();by('failed').click();document.documentElement.style.scrollBehavior='auto';by('runs').scrollIntoView({block:'center'})"
            )
            (folder / "flagged.png").write_bytes(base64.b64decode(req("GET", path + "/screenshot")))
            js("window.scrollTo(0,0);by('films').querySelectorAll('button')[0].click();v.pause()")
            req("POST", path + "/window/rect", dict(width=395, height=940))
            assert js("return document.documentElement.scrollWidth<=window.innerWidth")
            (folder / "narrow.png").write_bytes(base64.b64decode(req("GET", path + "/screenshot")))
            js(
                "const f=document.createElement('iframe');f.id='mobile';f.width=360;f.height=795;f.style='position:fixed;inset:0;border:0;z-index:999;background:#111';document.body.appendChild(f);const d=f.contentDocument;d.open();d.write('<!doctype html><html><head>'+document.querySelector('style').outerHTML+'</head><body>'+document.querySelector('main').outerHTML+'</body></html>');d.close()"
            )
            wait(
                "by('mobile').contentDocument && by('mobile').contentDocument.querySelectorAll('#bygroup tbody tr').length===10"
            )
            assert js("return by('mobile').contentDocument.documentElement.scrollWidth<=360")
            print(
                "Verified 4 MP4 files, chart seeking, slow playback, metrics, 300 trial rows, failure filter and 360 px layout"
            )
        finally:
            if path:
                req("DELETE", path)
            driver.terminate()
            driver.wait(timeout=10)


if __name__ == "__main__":
    main()
