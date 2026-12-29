"""Browser based local dashboard for real time driver fatigue detection."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import webbrowser

import cv2
import mediapipe as mp
import numpy as np

from realtime_fatigue_inference import (
    MODEL_PATH,
    SCALER_PATH,
    extract_frame_features,
    load_model_and_scaler,
    predict_fatigue,
    scale_features,
    update_temporal_status,
)

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8765"))
MODEL, SCALER = load_model_and_scaler(MODEL_PATH, SCALER_PATH)
FACE_MESH = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
LOCK = threading.Lock()
DROWSY_COUNTER = 0

PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#07111c"><title>DriveSense · Fatigue Monitor</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root{color-scheme:dark;--bg:#07111c;--panel:#0d1a28;--line:#1b2d3e;--muted:#8093a8;--text:#edf4f8;--mint:#68e0bd;--amber:#f3bc68;--red:#ff7180}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 48% -20%,#17334a 0,transparent 52%),var(--bg);color:var(--text);font:14px 'DM Sans',sans-serif;min-height:100vh}
.shell{max-width:1190px;margin:auto;padding:30px 28px 26px}.top{display:flex;align-items:center;justify-content:space-between;margin-bottom:30px}.brand{display:flex;gap:12px;align-items:center}.logo{height:42px;width:42px;border-radius:13px;background:linear-gradient(140deg,#86f0cf,#40b49f);display:grid;place-items:center;color:#07151c;font-size:22px;font-weight:700}.brand h1{font:600 18px 'Space Grotesk';letter-spacing:-.3px;margin:0}.brand small{display:block;color:var(--muted);margin-top:3px;font-size:11px;letter-spacing:.2px}.local{display:flex;align-items:center;gap:8px;color:#adc0cf;font-size:12px}.dot{width:7px;height:7px;background:var(--mint);border-radius:50%;box-shadow:0 0 11px #68e0bd88}
.intro{display:flex;justify-content:space-between;align-items:end;margin-bottom:18px}.eyebrow{font-size:10px;text-transform:uppercase;letter-spacing:1.8px;color:var(--mint);font-weight:700}.intro h2{font:600 28px 'Space Grotesk';letter-spacing:-.9px;margin:8px 0 4px}.intro p{margin:0;color:var(--muted);font-size:13px}.clock{color:#91a4b5;font-size:12px}
.grid{display:grid;grid-template-columns:minmax(0,1.68fr) minmax(270px,.82fr);gap:17px}.card{background:linear-gradient(145deg,#101f2e,#0b1723);border:1px solid var(--line);border-radius:17px;overflow:hidden}.camera-card{padding:12px}.video-wrap{position:relative;background:#050c12;border-radius:11px;overflow:hidden;aspect-ratio:16/10}.video-wrap video{display:block;width:100%;height:100%;object-fit:cover;transform:scaleX(-1)}canvas{display:none}.camera-placeholder{position:absolute;inset:0;display:grid;place-items:center;text-align:center;color:var(--muted);padding:25px}.camera-placeholder .icon{font-size:34px;margin-bottom:10px}.camera-placeholder b{display:block;color:#dce7ee;font-size:14px;margin-bottom:5px}.live-tag{position:absolute;left:13px;top:13px;padding:6px 9px;border-radius:6px;background:#07111ccc;color:#b8c8d4;font-size:10px;letter-spacing:1px}.live-tag:before{content:'';display:inline-block;width:6px;height:6px;background:#728394;border-radius:50%;margin-right:6px}.live-tag.on:before{background:var(--red);box-shadow:0 0 8px var(--red)}.face-hint{position:absolute;bottom:13px;left:50%;transform:translateX(-50%);white-space:nowrap;background:#07111ca8;border:1px solid #ffffff18;border-radius:7px;padding:7px 11px;color:#d2dee8;font-size:11px}.camera-footer{display:flex;justify-content:space-between;align-items:center;padding:13px 3px 1px;color:var(--muted);font-size:11px}.camera-footer span:first-child{display:flex;align-items:center;gap:7px}.actions{display:flex;gap:9px}.btn{border:0;border-radius:8px;padding:10px 15px;font:600 12px 'DM Sans';cursor:pointer;transition:.2s}.btn.primary{background:var(--mint);color:#071914}.btn.primary:hover{background:#8aefd2;transform:translateY(-1px)}.btn.stop{background:#283542;color:#e3ebef}.btn:disabled{opacity:.45;cursor:not-allowed}
.side{display:flex;flex-direction:column;gap:14px}.status{padding:19px}.status-top{display:flex;justify-content:space-between;align-items:center;color:var(--muted);font-size:11px}.pill{font-size:9px;letter-spacing:1px;text-transform:uppercase;color:var(--amber);background:#f3bc6814;border:1px solid #f3bc682a;border-radius:20px;padding:5px 8px}.state{display:flex;align-items:center;gap:12px;margin:19px 0 6px}.state-icon{width:42px;height:42px;border-radius:12px;background:#68e0bd12;display:grid;place-items:center;color:var(--mint);font-size:19px}.state h3{font:600 23px 'Space Grotesk';margin:0;letter-spacing:-.5px}.status p{color:var(--muted);font-size:11px;margin:0 0 17px}.meter-head{display:flex;justify-content:space-between;color:#9badbb;font-size:10px;margin-bottom:8px}.meter{height:5px;border-radius:8px;background:#1c2b38;overflow:hidden}.meter span{height:100%;width:0%;display:block;background:linear-gradient(90deg,var(--mint),var(--amber));transition:width .4s;border-radius:8px}
.metrics{padding:16px 18px}.section-title{font-size:10px;text-transform:uppercase;letter-spacing:1.4px;color:#94a7b6;font-weight:700;margin-bottom:13px}.metric{display:flex;justify-content:space-between;align-items:center;padding:11px 0;border-top:1px solid #1a2936}.metric-label{color:#a8bac7;font-size:12px}.metric-note{display:block;color:#667c8d;font-size:10px;margin-top:3px}.metric-value{font:600 15px 'Space Grotesk';color:#e6f0f4}.metric-value em{font-style:normal;font-size:10px;color:#8396a5;font-family:'DM Sans';font-weight:400}.session{padding:15px 18px;display:flex;justify-content:space-between;align-items:center}.session strong{font:600 13px 'Space Grotesk'}.session small{display:block;color:var(--muted);font-size:10px;margin-top:4px}.session .value{font:600 13px 'Space Grotesk';color:var(--mint)}.footer{color:#5e7384;text-align:center;font-size:10px;margin-top:21px}.footer span{color:#8ca0ae}
@media(max-width:780px){.shell{padding:20px 14px}.top{margin-bottom:23px}.intro h2{font-size:23px}.grid{grid-template-columns:1fr}.side{display:grid;grid-template-columns:1fr 1fr}.status{grid-column:1/-1}.clock{display:none}}@media(max-width:470px){.side{display:flex}.local{font-size:0}.local .dot{margin-right:2px}.camera-footer{align-items:flex-start;gap:12px;flex-direction:column}.actions{width:100%}.actions .btn{flex:1}}
</style></head><body><main class="shell">
<header class="top"><div class="brand"><div class="logo">◉</div><div><h1>DriveSense</h1><small>DRIVER WELLNESS SYSTEM</small></div></div><div class="local"><i class="dot"></i> Frames processed by the app server</div></header>
<section class="intro"><div><div class="eyebrow">Real time monitoring</div><h2>Stay sharp on the road.</h2><p>Keep your face visible and centered for the most reliable reading.</p></div><div class="clock" id="clock"></div></section>
<div class="grid"><section class="card camera-card"><div class="video-wrap"><video id="video" autoplay muted playsinline></video><canvas id="canvas" width="480" height="300"></canvas><div class="camera-placeholder" id="placeholder"><div><div class="icon">◉</div><b>Your camera preview will appear here</b><span>Start monitoring to begin your session</span></div></div><div class="live-tag" id="liveTag">STANDBY</div><div class="face-hint" id="faceHint">Camera is off</div></div><div class="camera-footer"><span><i class="dot" id="cameraDot" style="background:#687b8a;box-shadow:none"></i><span id="cameraText">Camera not connected</span></span><div class="actions"><button class="btn stop" id="stopBtn" disabled>End session</button><button class="btn primary" id="startBtn">Start monitoring</button></div></div></section>
<aside class="side"><section class="card status"><div class="status-top"><span>FATIGUE STATUS</span><span class="pill" id="pill">AWAITING CAMERA</span></div><div class="state"><div class="state-icon" id="stateIcon">✦</div><h3 id="status">Ready to start</h3></div><p id="statusNote">Your session begins when you enable the camera.</p><div class="meter-head"><span>Drowsiness signal</span><span id="probability">—</span></div><div class="meter"><span id="meter"></span></div></section>
<section class="card metrics"><div class="section-title">Live indicators</div><div class="metric"><div><span class="metric-label">Eye aspect ratio</span><span class="metric-note">Eye openness</span></div><div class="metric-value" id="ear">—</div></div><div class="metric"><div><span class="metric-label">Mouth aspect ratio</span><span class="metric-note">Yawning indicator</span></div><div class="metric-value" id="mar">—</div></div><div class="metric"><div><span class="metric-label">Head pitch</span><span class="metric-note">Vertical head angle</span></div><div class="metric-value" id="pitch">—</div></div></section>
<section class="card session"><div><strong>Session overview</strong><small>Continuous face tracking</small></div><div style="text-align:right"><span class="value" id="duration">00:00</span><small id="frames">0 readings</small></div></section></aside></div>
<div class="footer">DriveSense sends camera frames to its server for analysis. <span>For awareness only; always stop if you feel tired.</span></div></main>
<script>
const video=document.querySelector('#video'),canvas=document.querySelector('#canvas'),ctx=canvas.getContext('2d');let stream=null,running=false,busy=false,startAt=0,count=0;
function tick(){document.querySelector('#clock').textContent=new Date().toLocaleDateString(undefined,{weekday:'short',month:'short',day:'numeric'})+' · '+new Date().toLocaleTimeString(undefined,{hour:'numeric',minute:'2-digit'});if(running){let s=Math.floor((Date.now()-startAt)/1000);document.querySelector('#duration').textContent=String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0')}setTimeout(tick,1000)}tick();
function showStatus(data){const d=data.status==='DROWSY ALERT',face=data.status!=='NO FACE DETECTED'&&data.status!=='INVALID FEATURES';document.querySelector('#status').textContent=d?'Take a break':face?'Looking good':data.status==='NO FACE DETECTED'?'Face not detected':'Adjust your position';document.querySelector('#statusNote').textContent=d?'Signs of fatigue detected. Please pull over somewhere safe and rest.':face?'No sustained signs of drowsiness detected. Keep your eyes on the road.':'Move into the camera view and keep your face well lit.';document.querySelector('#pill').textContent=d?'ACTION NEEDED':face?'MONITORING':'CHECK POSITION';document.querySelector('#pill').style.color=d?'var(--red)':face?'var(--mint)':'var(--amber)';document.querySelector('#pill').style.borderColor=d?'#ff718044':face?'#68e0bd44':'#f3bc6844';document.querySelector('#stateIcon').textContent=d?'!':face?'✓':'◉';document.querySelector('#stateIcon').style.color=d?'var(--red)':face?'var(--mint)':'var(--amber)';document.querySelector('#stateIcon').style.background=d?'#ff718018':'#68e0bd12';if(data.probability!=null){let p=Math.round(data.probability*100);document.querySelector('#probability').textContent=p+'%';document.querySelector('#meter').style.width=p+'%';document.querySelector('#meter').style.background=p>65?'var(--red)':'linear-gradient(90deg,var(--mint),var(--amber))'}if(data.features){document.querySelector('#ear').textContent=data.features.EAR.toFixed(3);document.querySelector('#mar').textContent=data.features.MAR.toFixed(3);document.querySelector('#pitch').innerHTML=data.features.head_pitch.toFixed(1)+'<em> °</em>'}document.querySelector('#faceHint').textContent=face?'Face detected · tracking active':'Center your face in the frame';count++;document.querySelector('#frames').textContent=count+' readings'}
async function loop(){if(!running)return;if(!busy&&video.readyState>=2){busy=true;ctx.drawImage(video,0,0,canvas.width,canvas.height);try{const blob=await new Promise(r=>canvas.toBlob(r,'image/jpeg',.72));const res=await fetch('/predict',{method:'POST',headers:{'Content-Type':'image/jpeg'},body:blob});if(res.ok)showStatus(await res.json())}catch(e){document.querySelector('#faceHint').textContent='Connection to detector interrupted'}finally{busy=false}}setTimeout(loop,250)}
document.querySelector('#startBtn').onclick=async()=>{try{stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user',width:{ideal:640},height:{ideal:400}},audio:false});video.srcObject=stream;running=true;startAt=Date.now();count=0;document.querySelector('#placeholder').style.display='none';document.querySelector('#startBtn').disabled=true;document.querySelector('#stopBtn').disabled=false;document.querySelector('#cameraText').textContent='Camera active';document.querySelector('#cameraDot').style.background='var(--mint)';document.querySelector('#cameraDot').style.boxShadow='0 0 10px #68e0bd88';document.querySelector('#liveTag').textContent='LIVE';document.querySelector('#liveTag').classList.add('on');document.querySelector('#pill').textContent='CONNECTING';loop()}catch(e){document.querySelector('#status').textContent='Camera unavailable';document.querySelector('#statusNote').textContent=e.name==='NotAllowedError'?'Allow camera access in your browser, then try again.':'Connect a camera and reopen this page on localhost.';document.querySelector('#pill').textContent='PERMISSION NEEDED'}};
document.querySelector('#stopBtn').onclick=()=>{running=false;if(stream)stream.getTracks().forEach(t=>t.stop());video.srcObject=null;document.querySelector('#placeholder').style.display='grid';document.querySelector('#startBtn').disabled=false;document.querySelector('#stopBtn').disabled=true;document.querySelector('#cameraText').textContent='Camera not connected';document.querySelector('#cameraDot').style.background='#687b8a';document.querySelector('#cameraDot').style.boxShadow='none';document.querySelector('#liveTag').textContent='STANDBY';document.querySelector('#liveTag').classList.remove('on');document.querySelector('#faceHint').textContent='Camera is off';document.querySelector('#status').textContent='Session ended';document.querySelector('#statusNote').textContent='Start monitoring whenever you are ready.';document.querySelector('#pill').textContent='AWAITING CAMERA'};
</script></body></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return
        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        global DROWSY_COUNTER
        if self.path != "/predict":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        if not length or length > 2_000_000:
            self.send_error(413)
            return
        encoded = np.frombuffer(self.rfile.read(length), dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            self.send_error(400, "Invalid image")
            return
        result = {"status": "NO FACE DETECTED", "features": None, "probability": None}
        with LOCK:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = FACE_MESH.process(rgb).multi_face_landmarks or []
            if len(faces) == 1:
                features = extract_frame_features(faces[0], frame.shape)
                if features:
                    prediction, probability = predict_fatigue(MODEL, scale_features(features, SCALER))
                    status, DROWSY_COUNTER = update_temporal_status(prediction, DROWSY_COUNTER)
                    result = {"status": status, "features": features, "probability": probability}
                else:
                    DROWSY_COUNTER = 0
                    result["status"] = "INVALID FEATURES"
            else:
                DROWSY_COUNTER = 0
        body = json.dumps(result).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        print(f"[{self.log_date_time_string()}] {fmt % args}")


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}"
    print(f"DriveSense is ready at {url}")
    print("Allow camera access in your browser when prompted. Press Ctrl+C to stop.")
    if HOST == "127.0.0.1":
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping DriveSense...")
    finally:
        server.server_close()
        FACE_MESH.close()


if __name__ == "__main__":
    main()
