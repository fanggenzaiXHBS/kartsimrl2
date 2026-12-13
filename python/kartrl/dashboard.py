"""Read-only phone dashboard: stdlib http.server, dark, auto refresh 30 s."""
from __future__ import annotations

import argparse
import html
import json
import os
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

RL_ROOT = Path(__file__).resolve().parents[2]


def lan_ip() -> str:
    """Prefer the real Wi-Fi/Ethernet address (en0) over VPN utun routes."""
    import subprocess
    for interface in ("en0", "en1"):
        try:
            address = subprocess.run(["ipconfig", "getifaddr", interface],
                                     capture_output=True, text=True, timeout=3).stdout.strip()
            if address:
                return address
        except Exception:
            pass
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        address = sock.getsockname()[0]
        sock.close()
        return address
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "127.0.0.1"


def fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    seconds = int(max(0, seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:d}h{minutes:02d}m" if hours else f"{minutes:d}m{secs:02d}s"


def fmt_ms(ms: float | None) -> str:
    if not ms:
        return "—"
    value = ms / 1000.0
    minutes, rest = divmod(value, 60)
    if minutes >= 1:
        return f"{int(minutes)}:{rest:05.2f}"
    return f"{value:.2f}s"


class DashboardHandler(BaseHTTPRequestHandler):
    run_dir: Path | None = None
    exports_dir: Path = RL_ROOT / "exports"

    def current_run_dir(self) -> Path:
        if self.run_dir is not None:
            return self.run_dir
        try:
            pointer = json.loads((RL_ROOT / "runs" / "latest.json").read_text())
            return Path(pointer["runDir"])
        except Exception:
            return RL_ROOT / "runs" / "current"

    def log_message(self, fmt, *args):
        pass

    def _send(self, status: int, body: bytes, content_type: str, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra:
            for key, value in extra.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path == "/status.json":
            status_file = self.current_run_dir() / "status.json"
            body = status_file.read_bytes() if status_file.exists() else b"{}"
            self._send(200, body, "application/json")
            return
        if path.startswith("/exports/"):
            name = path[len("/exports/"):]
            target = (self.exports_dir / name).resolve()
            if not str(target).startswith(str(self.exports_dir.resolve())) or not target.is_file():
                self._send(404, b"not found", "text/plain")
                return
            self._send(200, target.read_bytes(), "application/octet-stream",
                       {"Content-Disposition": f'attachment; filename="{target.name}"'})
            return
        if path in ("/", "/index.html"):
            self._send(200, self.render().encode("utf-8"), "text/html; charset=utf-8")
            return
        self._send(404, b"not found", "text/plain")

    def render(self) -> str:
        status = {}
        try:
            status = json.loads((self.current_run_dir() / "status.json").read_text())
        except Exception:
            pass
        exports = sorted(self.exports_dir.glob("*.ksv"), key=lambda p: p.stat().st_mtime,
                         reverse=True)[:10]
        rows = "".join(
            f'<li><a href="/exports/{html.escape(p.name)}">{html.escape(p.name)}</a>'
            f'<span>{p.stat().st_size // 1024} KB</span></li>'
            for p in exports) or '<li class="empty">暂无 .ksv 录像</li>'
        last = status.get("lastEval") or {}
        best = status.get("bestFinishMs")
        sim_x = status.get("simX") or 0
        stage_label = status.get("stageLabel") or (f"阶段 {status.get('stage', '—')}" if status else "等待训练启动")
        metrics = status.get("metrics") or {}
        best_export = status.get("bestExport")
        best_line = fmt_ms(best)
        eval_line = "—"
        if last:
            eval_line = fmt_ms(last.get("finishMs")) if last.get("finished") else "未完赛"
            eval_line += f" · 碰撞 {last.get('wallTicks', 0)} 拍"
        body = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="30">
<title>KartSim PPO 训练看板</title>
<style>
:root {{ color-scheme: dark; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; padding:18px 16px 36px; background:#0b0d10; color:#e8eef7;
  font-family: -apple-system, "PingFang SC", "Helvetica Neue", sans-serif; }}
h1 {{ font-size:19px; font-weight:600; margin:0 0 4px; color:#f2f6ff; }}
.sub {{ color:#7d8899; font-size:13px; margin-bottom:18px; }}
.card {{ background:#12161c; border:1px solid #1e242d; border-radius:14px;
  padding:16px; margin-bottom:12px; }}
.label {{ font-size:13px; color:#7d8899; letter-spacing:.04em; }}
.big {{ font-size:44px; font-weight:700; line-height:1.15; margin-top:6px;
  font-variant-numeric: tabular-nums; color:#6ee7a8; }}
.big.warn {{ color:#f5c46b; }}
.row {{ display:flex; gap:12px; }}
.row .card {{ flex:1; margin-bottom:12px; }}
.mid {{ font-size:24px; font-weight:650; margin-top:6px; font-variant-numeric: tabular-nums; }}
.small {{ font-size:12px; color:#62708a; margin-top:8px; }}
ul {{ list-style:none; margin:0; padding:0; }}
li {{ display:flex; justify-content:space-between; align-items:center; gap:10px;
  padding:11px 0; border-bottom:1px solid #1a2029; font-size:14px; }}
li:last-child {{ border-bottom:none; }}
li a {{ color:#a9c7ff; text-decoration:none; word-break:break-all; }}
li span {{ color:#5d6a80; font-size:12px; white-space:nowrap; }}
.empty {{ color:#5d6a80; }}
.dot {{ display:inline-block; width:8px; height:8px; border-radius:50%;
  background:#6ee7a8; margin-right:7px; vertical-align:1px; }}
</style></head><body>
<h1>KartSim · PPO 训练看板</h1>
<div class="sub"><span class="dot"></span>{html.escape(str(stage_label))} · 设备 {html.escape(str(status.get('device','—')))} · {html.escape(str(status.get('workers','—')))}进程 × {html.escape(str(status.get('envsPerWorker','—')))}环境</div>

<div class="card">
  <div class="label">历史最快完整圈速（双圈 · 确定策略）</div>
  <div class="big">{best_line}</div>
  <div class="small">{html.escape(str(best_export or '暂无完赛纪录'))}</div>
</div>

<div class="row">
  <div class="card"><div class="label">已运行</div><div class="mid">{fmt_duration(status.get('elapsedSec'))}</div>
    <div class="small">/ {fmt_duration((status.get('stageHours') or 0)*3600) if status else '—'}</div></div>
  <div class="card"><div class="label">实时模拟倍速</div><div class="mid">{sim_x:.1f}×</div>
    <div class="small">{status.get('fps', 0):.0f} 步/秒</div></div>
</div>

<div class="card">
  <div class="label">最近一次评估</div>
  <div class="mid">{html.escape(eval_line)}</div>
  <div class="small">近 10 场中位数 {fmt_ms(status.get('medianEvalMs'))} · 第 {status.get('update','—')} 次更新</div>
</div>

<div class="card">
  <div class="label">训练指标</div>
  <div class="small" style="margin-top:10px;color:#8ea0bb">
    entropy {metrics.get('entropy','—')} · kl {metrics.get('approx_kl','—')} ·
    value_loss {metrics.get('value_loss','—')} · lr {metrics.get('lr','—')}
  </div>
</div>

<div class="card">
  <div class="label">最新 .ksv 录像（点击下载）</div>
  <ul>{rows}</ul>
</div>
<div class="small" style="text-align:center">每 30 秒自动刷新 · {html.escape(str(status.get('updatedAt','')))}</div>
</body></html>"""
        return body


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--exports-dir", default=str(RL_ROOT / "exports"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8790)
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir) if args.run_dir else None
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
    exports_dir = Path(args.exports_dir)
    exports_dir.mkdir(parents=True, exist_ok=True)
    DashboardHandler.run_dir = run_dir
    DashboardHandler.exports_dir = exports_dir
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"[dashboard] http://{lan_ip()}:{args.port} "
          f"(run dir {run_dir or 'runs/latest.json'})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
