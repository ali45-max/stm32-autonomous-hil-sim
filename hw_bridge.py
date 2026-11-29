import socket
import struct
import threading
import time
import ctypes
import csv
from datetime import datetime

OPENOCD_HOST      = '127.0.0.1'
OPENOCD_PORT      = 6666
MAX_DAC_SCALE     = 56000
DAC_DEADBAND      = 23200
STEER_LIMIT_STEPS = 6400
BRAKE_MAX_STEPS   = 4800

hw_state = {
    'connected': False,
    'cmd': 'N',
    'gear': 28,
    'signals': 0,
    'steer_target': 0,
    'stm32_dac': 0,
    'estop_active': 0,
    'steer_cur': 0,
    'brake_cur': 0,
    'enc_count': 0,
    'running': True
}

fault_state = {
    'lidar_noise': False,
    'brake_fade': False,
    'hw_estop': False
}

class XINPUT_GAMEPAD(ctypes.Structure):
    _fields_ = [
        ("wButtons", ctypes.c_ushort),
        ("bLeftTrigger", ctypes.c_ubyte),
        ("bRightTrigger", ctypes.c_ubyte),
        ("sThumbLX", ctypes.c_short),
        ("sThumbLY", ctypes.c_short),
        ("sThumbRX", ctypes.c_short),
        ("sThumbRY", ctypes.c_short),
    ]

class XINPUT_STATE(ctypes.Structure):
    _fields_ = [
        ("dwPacketNumber", ctypes.c_ulong),
        ("Gamepad", XINPUT_GAMEPAD),
    ]

class F710Controller:
    def __init__(self):
        self.dll = None
        self.connected = False
        self.prev_btns = set()
        for dll_name in ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"):
            try:
                self.dll = ctypes.windll.LoadLibrary(dll_name)
                break
            except Exception:
                pass
        if self.dll is not None:
            st = XINPUT_STATE()
            if self.dll.XInputGetState(0, ctypes.byref(st)) == 0:
                self.connected = True
                print("[OK] Logitech F710 Native XInput Baglandi!")

    def poll(self):
        if self.dll is None:
            return False, 0.0, 0.0, 0.0, False, set()

        st = XINPUT_STATE()
        if self.dll.XInputGetState(0, ctypes.byref(st)) != 0:
            self.connected = False
            return False, 0.0, 0.0, 0.0, False, set()

        self.connected = True
        gp = st.Gamepad

        raw_lx = gp.sThumbLX / 32767.0
        if abs(raw_lx) < 0.12:
            steer_axis = 0.0
        else:
            sign = 1.0 if raw_lx > 0 else -1.0
            steer_axis = sign * min(1.0, (abs(raw_lx) - 0.12) / 0.88)

        rt = (gp.bRightTrigger / 255.0) if gp.bRightTrigger > 20 else 0.0
        lt = (gp.bLeftTrigger / 255.0) if gp.bLeftTrigger > 20 else 0.0

        btns = gp.wButtons
        all_bits = (0x0001, 0x0002, 0x0010, 0x0020, 0x0040, 0x0080, 0x0100, 0x0200, 0x1000, 0x2000, 0x4000, 0x8000)
        cur_btns = {b for b in all_bits if (btns & b)}
        just_pressed = cur_btns - self.prev_btns
        self.prev_btns = cur_btns

        brake_held = bool(btns & (0x1000 | 0x2000))
        active = (abs(steer_axis) > 0.0) or (rt > 0.0) or (lt > 0.0) or brake_held
        return active, steer_axis, rt, lt, brake_held, just_pressed

def _send_openocd_cmd(sock, cmd_str):
    sock.sendall((cmd_str + '\x1a').encode('ascii'))
    data = b''
    while not data.endswith(b'\x1a'):
        chunk = sock.recv(1024)
        if not chunk:
            break
        data += chunk
    return data[:-1].decode('ascii', errors='ignore').strip()

def _openocd_loop():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        sock.connect((OPENOCD_HOST, OPENOCD_PORT))
        hw_state['connected'] = True
        print("[OK] STM32F407 OpenOCD Hizli 3D HIL Thread Baglandi!")
    except Exception:
        print("[UYARI] OpenOCD bulunamadi! Offline HIL fizik modunda aciliyor...")
        hw_state['connected'] = False
        return

    heartbeat = 0
    while hw_state['running']:
        try:
            heartbeat = (heartbeat + 1) & 0xFFFFFFFF
            cmd_byte = ord('B') if fault_state['hw_estop'] else ord(hw_state['cmd'])
            gear_val = max(1, min(50, int(hw_state['gear'])))
            sig_val  = 3 if fault_state['hw_estop'] else hw_state['signals']
            st_clamped = max(-STEER_LIMIT_STEPS, min(STEER_LIMIT_STEPS, int(hw_state['steer_target'])))
            st_u16   = st_clamped & 0xFFFF

            word0_half = (gear_val << 8) | cmd_byte
            word3_val  = (st_u16 << 16) | sig_val

            tcl_cmd = (
                f"mwh 0x20010000 0x{word0_half:04x}; "
                f"mww 0x20010004 0x{heartbeat:08x}; "
                f"mww 0x2001000C 0x{word3_val:08x}; "
                f"read_memory 0x20010000 32 7"
            )
            resp = _send_openocd_cmd(sock, tcl_cmd)
            words = [int(x, 0) for x in resp.replace('{', '').replace('}', '').split() if x.startswith('0x')]
            if len(words) >= 7:
                hw_state['stm32_dac']    = (words[0] >> 16) & 0xFFFF
                hw_state['estop_active'] = 1 if fault_state['hw_estop'] else ((words[3] >> 8) & 0xFF)
                hw_state['steer_cur']    = struct.unpack('<i', struct.pack('<I', words[4]))[0]
                hw_state['brake_cur']    = struct.unpack('<i', struct.pack('<I', words[5]))[0]
                hw_state['enc_count']    = struct.unpack('<i', struct.pack('<I', words[6]))[0]
        except Exception:
            hw_state['connected'] = False
            break
        time.sleep(0.008)

    try:
        _send_openocd_cmd(sock, f"mwb 0x20010000 {ord('B')}; mwb 0x2001000C 0")
        sock.close()
    except Exception:
        pass

def start_hil_bridge():
    t = threading.Thread(target=_openocd_loop, daemon=True)
    t.start()
    return t

class BlackBoxRecorder:
    def __init__(self):
        fname = f"hil_blackbox_{datetime.now().strftime('%H%M%S')}.csv"
        self.file = open(fname, 'w', newline='', encoding='utf-8')
        self.writer = csv.writer(self.file)
        self.writer.writerow([
            "time_s", "x_m", "z_m", "yaw_deg", "speed_kmh",
            "cmd", "dac_raw", "steer_step", "brake_step", "nav_state", "faults"
        ])
        self.acc = 0.0
        self.filename = fname

    def log(self, dt, x, z, yaw, spd, dac, steer, brake, nav_state):
        self.acc += dt
        if self.acc < 0.10:
            return
        self.acc = 0.0
        active_f = "+".join([k for k, v in fault_state.items() if v]) or "NONE"
        self.writer.writerow([
            round(time.perf_counter(), 2), round(x, 2), round(z, 2), round(yaw, 1),
            round(spd, 2), hw_state['cmd'], dac, steer, brake, nav_state, active_f
        ])

    def close(self):
        try:
            self.file.close()
        except Exception:
            pass