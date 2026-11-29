import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from ursina import Entity, color
from hw_bridge import fault_state

twin_telemetry = {
    "speed_kmh": 0.0,
    "motor_temp_c": 34.0,
    "battery_soc": 98.5,
    "battery_volt": 72.4,
    "phase_current_a": 0.0,
    "stopping_dist_m": 0.0,
    "thermal_derating": False,
    "nav_status": "HAZIR",
    "remote_estop_req": False,
    "remote_auto_toggle": False
}

class ThermalEnergyTwin:
    def __init__(self):
        self.temp_c = 34.0
        self.ambient_c = 25.0
        self.soc = 98.5
        self.derating = False

    def update(self, dt, speed_kmh, dac_val, brake_cur):
        speed_ms = abs(speed_kmh) / 3.6
        throttle_ratio = max(0.0, (dac_val - 22500) / 30000.0) if dac_val > 22500 else 0.0

        current_a = throttle_ratio * 65.0 + (speed_ms * 1.4) + (brake_cur / 800.0) * 4.0
        if fault_state['brake_fade'] and throttle_ratio > 0.2:
            current_a *= 1.15

        heat_gain = (current_a ** 2) * 0.00045 * dt
        cooling = (0.04 + speed_ms * 0.015) * (self.temp_c - self.ambient_c) * dt
        self.temp_c = max(self.ambient_c, min(115.0, self.temp_c + heat_gain - cooling))

        if self.temp_c > 82.0:
            self.derating = True
        elif self.temp_c < 74.0:
            self.derating = False

        self.soc = max(5.0, self.soc - (current_a * 0.00018 * dt))
        nominal_v = 64.0 + (self.soc / 100.0) * 9.6
        sag_v = current_a * 0.032
        pack_v = max(58.0, nominal_v - sag_v)

        brake_eff = 0.40 if fault_state['brake_fade'] else 1.0
        max_decel = 6.8 * brake_eff
        stop_dist = (speed_ms ** 2) / (2.0 * max_decel) + (speed_ms * 0.15)

        twin_telemetry["speed_kmh"] = round(abs(speed_kmh), 1)
        twin_telemetry["motor_temp_c"] = round(self.temp_c, 1)
        twin_telemetry["battery_soc"] = round(self.soc, 1)
        twin_telemetry["battery_volt"] = round(pack_v, 1)
        twin_telemetry["phase_current_a"] = round(current_a, 1)
        twin_telemetry["stopping_dist_m"] = round(stop_dist, 1)
        twin_telemetry["thermal_derating"] = self.derating
        return stop_dist, self.derating

class DynamicBrakeCarpet:
    def __init__(self, car_root):
        self.carpet = Entity(
            parent=car_root,
            model='cube',
            position=(0, 0.06, 3.0),
            scale=(1.9, 0.02, 2.0),
            color=color.rgba32(0, 235, 130, 75)
        )

    def update(self, stop_dist_m, front_obstacle_m):
        length = max(1.5, min(28.0, stop_dist_m))
        self.carpet.z = 2.2 + length * 0.5
        self.carpet.scale_z = length

        if front_obstacle_m <= stop_dist_m + 1.5:
            self.carpet.color = color.rgba32(255, 30, 30, 135)
            return True
        elif front_obstacle_m <= stop_dist_m + 5.0:
            self.carpet.color = color.rgba32(255, 200, 20, 105)
            return False
        else:
            self.carpet.color = color.rgba32(0, 235, 130, 70)
            return False

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>STM32F407 VCU Canli Kokpit</title>
<style>
  body{background:#0b0f19;color:#e2e8f0;font-family:system-ui,sans-serif;margin:0;padding:16px}
  .hdr{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:10px}
  .badge{background:#ec4899;color:#fff;padding:4px 10px;border-radius:12px;font-weight:700;font-size:12px}
  .grid{display:grid;grid-template-columns:repeat(2,1fr);gap:12px;margin-top:14px}
  .card{background:#131b2e;border:1px solid #1e293b;border-radius:12px;padding:14px}
  .lbl{font-size:12px;color:#94a3b8;text-transform:uppercase}
  .val{font-size:26px;font-weight:800;margin-top:4px;color:#38bdf8}
  .btn{width:100%;padding:14px;margin-top:12px;border:none;border-radius:10px;font-size:16px;font-weight:700;cursor:pointer}
  .btn-stop{background:#ef4444;color:#fff}
  .btn-auto{background:#10b981;color:#052e16}
</style>
</head>
<body>
  <div class="hdr"><b>STM32F407 ROBOTAKSI VCU</b><span class="badge">LIVE HIL</span></div>
  <div class="grid">
    <div class="card"><div class="lbl">Hiz</div><div class="val" id="spd">0 km/s</div></div>
    <div class="card"><div class="lbl">Durma Mesafesi</div><div class="val" id="dst" style="color:#fbbf24">0.0 m</div></div>
    <div class="card"><div class="lbl">Motor Sicakligi</div><div class="val" id="tmp" style="color:#f472b6">34.0 C</div></div>
    <div class="card"><div class="lbl">Batarya / Akim</div><div class="val" id="bat" style="color:#34d399">72.4V / 0A</div></div>
  </div>
  <div class="card" style="margin-top:12px"><div class="lbl">Otonom Durum</div><div id="nav" style="font-weight:700;margin-top:4px">-</div></div>
  <button class="btn btn-auto" onclick="cmd('auto')">OTONOM SURUS AC / KAPAT</button>
  <button class="btn btn-stop" onclick="cmd('estop')">UZAKTAN ACIL DURDUR (E-STOP)</button>
<script>
  function cmd(c){ fetch('/cmd?c='+c); }
  setInterval(async()=>{
    try{
      let r = await fetch('/api'); let d = await r.json();
      document.getElementById('spd').innerText = d.speed_kmh + ' km/s';
      document.getElementById('dst').innerText = d.stopping_dist_m + ' m';
      document.getElementById('tmp').innerText = d.motor_temp_c + ' °C' + (d.thermal_derating?' [DERATING]':'');
      document.getElementById('bat').innerText = d.battery_volt + 'V / ' + d.phase_current_a + 'A';
      document.getElementById('nav').innerText = d.nav_status;
    }catch(e){}
  }, 250);
</script>
</body></html>"""

class _TelemetryHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path == '/api':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(twin_telemetry).encode('utf-8'))
        elif self.path.startswith('/cmd'):
            if 'estop' in self.path:
                fault_state['hw_estop'] = not fault_state['hw_estop']
            elif 'auto' in self.path:
                twin_telemetry['remote_auto_toggle'] = True
            self.send_response(200)
            self.end_headers()
        else:
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(DASHBOARD_HTML.encode('utf-8'))

def start_web_cockpit(port=8080):
    def _serve():
        try:
            srv = HTTPServer(('0.0.0.0', port), _TelemetryHandler)
            print(f"[OK] Canli Web & Mobil Kokpit Yayinda: http://localhost:{port}")
            srv.serve_forever()
        except Exception as e:
            print(f"[BILGI] Web kokpit baslatilamadi: {e}")

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    return t
