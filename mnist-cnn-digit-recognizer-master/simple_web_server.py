from __future__ import annotations

import base64
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from typing import Any, Dict

import numpy as np
from PIL import Image

from mnist_system.inference import DigitRecognizer


recognizer = DigitRecognizer()


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>手写数字识别系统</title>
  <style>
    body { margin:0; font-family:"Segoe UI","Microsoft YaHei",sans-serif; background:linear-gradient(120deg,#f4f1de,#f2cc8f,#e07a5f,#3d405b); color:#1b1f24; }
    .wrap { max-width:1180px; margin:0 auto; padding:24px; }
    .hero { color:white; padding:28px; border-radius:24px; background:rgba(20,24,38,.22); margin-bottom:18px; }
    .grid { display:grid; grid-template-columns:1.6fr 1fr; gap:18px; }
    .card { background:rgba(255,255,255,.94); border-radius:20px; padding:18px; box-shadow:0 18px 48px rgba(20,24,38,.12); }
    .tabs { display:flex; gap:8px; margin-bottom:12px; }
    .tab { border:0; padding:10px 14px; border-radius:999px; background:#ececec; cursor:pointer; font-weight:600; }
    .tab.active { background:#3d405b; color:#fff; }
    .panel { display:none; }
    .panel.active { display:block; }
    .actions { display:flex; gap:10px; margin-top:12px; flex-wrap:wrap; }
    button.primary,button.secondary { border:0; padding:10px 14px; border-radius:12px; cursor:pointer; font-weight:600; }
    button.primary { background:#e76f51; color:#fff; }
    button.secondary { background:#457b9d; color:#fff; }
    #canvas { width:280px; height:280px; background:#fff; border-radius:16px; border:2px solid #d8d8d8; touch-action:none; display:block; }
    #preview { display:none; width:220px; height:220px; object-fit:contain; margin-top:12px; border-radius:16px; border:1px solid #d8d8d8; background:#fff; }
    .metric { font-size:2rem; font-weight:800; margin:8px 0 4px 0; }
    .muted { color:#5f6b7a; }
    .bars { display:grid; gap:8px; margin-top:14px; }
    .bar-row { display:grid; grid-template-columns:32px 1fr 64px; gap:10px; align-items:center; }
    .bar-track { width:100%; height:12px; background:#edf1f5; border-radius:999px; overflow:hidden; }
    .bar-fill { height:100%; background:linear-gradient(90deg,#457b9d,#e76f51); }
    table { width:100%; border-collapse:collapse; margin-top:12px; font-size:.95rem; }
    th,td { padding:10px 8px; border-bottom:1px solid #e6e6e6; text-align:left; }
    @media (max-width:900px) { .grid { grid-template-columns:1fr; } #canvas { width:100%; max-width:280px; } }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <h1>手写数字识别系统</h1>
      <p>基于 CNN 的在线识别页面，支持上传图片、网页手写板、Top-3 预测、概率分布和连续识别历史。</p>
    </div>
    <div class="grid">
      <div class="card">
        <div class="tabs">
          <button class="tab active" data-target="upload-panel">上传图片识别</button>
          <button class="tab" data-target="draw-panel">在线手写板识别</button>
        </div>
        <div id="upload-panel" class="panel active">
          <input type="file" id="fileInput" accept="image/*" />
          <img id="preview" alt="预览图片" />
          <div class="actions"><button class="primary" id="predictUploadBtn">识别上传图片</button></div>
        </div>
        <div id="draw-panel" class="panel">
          <p class="muted">请在白底画板上用黑色笔迹手写数字 0-9。</p>
          <canvas id="canvas" width="280" height="280"></canvas>
          <div class="actions">
            <button class="primary" id="predictCanvasBtn">识别当前手写内容</button>
            <button class="secondary" id="clearCanvasBtn">清空画板</button>
          </div>
        </div>
      </div>
      <div class="card">
        <div class="metric" id="predictionValue">-</div>
        <div id="confidenceValue" class="muted">置信度: -</div>
        <table id="top3Table"><thead><tr><th>Rank</th><th>Digit</th><th>Probability</th></tr></thead><tbody></tbody></table>
        <div class="bars" id="probabilityBars"></div>
        <h3 style="margin-top:20px;">连续识别历史</h3>
        <table id="historyTable"><thead><tr><th>Mode</th><th>Prediction</th><th>Confidence</th><th>Top-3</th></tr></thead><tbody></tbody></table>
      </div>
    </div>
  </div>
  <script>
    const tabs=document.querySelectorAll('.tab'); const panels=document.querySelectorAll('.panel'); const history=[];
    const canvas=document.getElementById('canvas'); const ctx=canvas.getContext('2d');
    ctx.fillStyle='#ffffff'; ctx.fillRect(0,0,canvas.width,canvas.height); ctx.lineWidth=16; ctx.lineCap='round'; ctx.strokeStyle='#000000';
    let drawing=false;
    function pointFromEvent(event){ const rect=canvas.getBoundingClientRect(); const touch=event.touches?event.touches[0]:event; return {x:touch.clientX-rect.left,y:touch.clientY-rect.top}; }
    function startDraw(event){ drawing=true; const p=pointFromEvent(event); ctx.beginPath(); ctx.moveTo(p.x,p.y); event.preventDefault(); }
    function draw(event){ if(!drawing)return; const p=pointFromEvent(event); ctx.lineTo(p.x,p.y); ctx.stroke(); event.preventDefault(); }
    function endDraw(){ drawing=false; }
    canvas.addEventListener('mousedown',startDraw); canvas.addEventListener('mousemove',draw); window.addEventListener('mouseup',endDraw);
    canvas.addEventListener('touchstart',startDraw,{passive:false}); canvas.addEventListener('touchmove',draw,{passive:false}); window.addEventListener('touchend',endDraw);
    tabs.forEach(tab=>tab.addEventListener('click',()=>{ tabs.forEach(x=>x.classList.remove('active')); panels.forEach(x=>x.classList.remove('active')); tab.classList.add('active'); document.getElementById(tab.dataset.target).classList.add('active'); }));
    const preview=document.getElementById('preview'); const fileInput=document.getElementById('fileInput');
    fileInput.addEventListener('change',()=>{ const file=fileInput.files[0]; if(!file){ preview.style.display='none'; return; } preview.src=URL.createObjectURL(file); preview.style.display='block'; });
    function renderHistory(){ const body=document.querySelector('#historyTable tbody'); body.innerHTML=''; history.forEach(item=>{ const row=document.createElement('tr'); row.innerHTML=`<td>${item.mode}</td><td>${item.prediction}</td><td>${item.confidence}</td><td>${item.top3}</td>`; body.appendChild(row); }); }
    function renderResult(data,mode){
      document.getElementById('predictionValue').textContent=data.prediction;
      document.getElementById('confidenceValue').textContent=`置信度: ${(data.confidence*100).toFixed(2)}%`;
      const top3Body=document.querySelector('#top3Table tbody'); top3Body.innerHTML='';
      data.top3.forEach((item,index)=>{ const row=document.createElement('tr'); row.innerHTML=`<td>Top ${index+1}</td><td>${item.digit}</td><td>${(item.probability*100).toFixed(2)}%</td>`; top3Body.appendChild(row); });
      const bars=document.getElementById('probabilityBars'); bars.innerHTML='';
      data.probabilities.forEach(item=>{ const row=document.createElement('div'); row.className='bar-row'; row.innerHTML=`<div>${item.digit}</div><div class="bar-track"><div class="bar-fill" style="width:${(item.probability*100).toFixed(2)}%"></div></div><div>${(item.probability*100).toFixed(2)}%</div>`; bars.appendChild(row); });
      history.unshift({mode, prediction:data.prediction, confidence:`${(data.confidence*100).toFixed(2)}%`, top3:data.top3.map(x=>`${x.digit}:${(x.probability*100).toFixed(1)}%`).join(', ')});
      if(history.length>10) history.pop(); renderHistory();
    }
    async function predictUpload(){ const file=fileInput.files[0]; if(!file){ alert('请先上传图片。'); return; } const formData=new FormData(); formData.append('file',file); const response=await fetch('/api/predict-upload',{method:'POST',body:formData}); const data=await response.json(); renderResult(data,'Upload'); }
    async function predictCanvas(){ const dataUrl=canvas.toDataURL('image/png'); const response=await fetch('/api/predict-canvas',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({data_url:dataUrl})}); const data=await response.json(); renderResult(data,'Canvas'); }
    document.getElementById('predictUploadBtn').addEventListener('click',predictUpload);
    document.getElementById('predictCanvasBtn').addEventListener('click',predictCanvas);
    document.getElementById('clearCanvasBtn').addEventListener('click',()=>{ ctx.fillStyle='#ffffff'; ctx.fillRect(0,0,canvas.width,canvas.height); });
  </script>
</body>
</html>"""


class DigitHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            self._send_html(HTML_PAGE)
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_POST(self) -> None:
        if self.path == "/api/predict-upload":
            self._handle_upload()
            return
        if self.path == "/api/predict-canvas":
            self._handle_canvas()
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def _handle_upload(self) -> None:
        content_type = self.headers.get("Content-Type", "")
        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length)

        boundary = None
        for part in content_type.split(";"):
            part = part.strip()
            if part.startswith("boundary="):
                boundary = part[9:].strip().encode()
                break

        if boundary is None:
            self._send_json({"error": "missing boundary"}, status=400)
            return

        file_data = None
        for chunk in body.split(b"--" + boundary):
            if b'name="file"' in chunk:
                sep = chunk.find(b"\r\n\r\n")
                if sep != -1:
                    file_data = chunk[sep + 4:]
                    if file_data.endswith(b"\r\n"):
                        file_data = file_data[:-2]
                    break

        if not file_data:
            self._send_json({"error": "missing file"}, status=400)
            return

        image = Image.open(BytesIO(file_data)).convert("L")
        result = recognizer.predict_uploaded_image(image)
        self._send_json(result)

    def _handle_canvas(self) -> None:
        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length)
        payload = json.loads(raw_body.decode("utf-8"))
        _, encoded = payload["data_url"].split(",", 1)
        image = Image.open(BytesIO(base64.b64decode(encoded))).convert("RGBA")
        result = recognizer.predict_canvas({"composite": np.array(image)})
        self._send_json(result)

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    port = int(os.getenv("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), DigitHandler)
    print(f"Server running at http://0.0.0.0:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
