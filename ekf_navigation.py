import math
import random
import numpy as np
from ursina import Entity, color

class ExtendedKalmanFilter:
    """
    Durum Vektoru X = [x, z, yaw_rad, v_ms, yaw_rate_rads]^T
    Girdiler: STM32 Tekerlek Enkoderi (enc_count) + 6-Eksen IMU Jiroskop + GPS (G tusu ile kesilebilir)
    """
    def __init__(self, init_x, init_z, init_yaw_deg):
        self.X = np.array([init_x, init_z, math.radians(init_yaw_deg), 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.2, 0.2, 0.05, 0.5, 0.05])
        self.Q = np.diag([0.04, 0.04, 0.008, 0.15, 0.01])

        self.gps_available = True
        self.last_enc = None
        self.meters_per_tick = 0.0185
        self.pos_error_m = 0.0

    def reset(self, x, z, yaw_deg):
        self.X = np.array([x, z, math.radians(yaw_deg), 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.2, 0.2, 0.05, 0.5, 0.05])
        self.last_enc = None

    def predict(self, dt):
        if dt <= 0.0:
            return
        x, z, th, v, w = self.X

        nx  = x + v * math.sin(th) * dt
        nz  = z + v * math.cos(th) * dt
        nth = (th + w * dt + math.pi) % (2.0 * math.pi) - math.pi

        self.X[0], self.X[1], self.X[2] = nx, nz, nth

        F = np.eye(5)
        F[0, 2] =  v * math.cos(th) * dt
        F[0, 3] =  math.sin(th) * dt
        F[1, 2] = -v * math.sin(th) * dt
        F[1, 3] =  math.cos(th) * dt
        F[2, 4] =  dt

        self.P = F @ self.P @ F.T + self.Q * dt

    def update_imu_and_encoder(self, dt, true_speed_ms, true_yaw_rate_rads, enc_count, hw_connected):
        if dt <= 0.0:
            return

        if hw_connected and self.last_enc is not None:
            d_ticks = enc_count - self.last_enc
            if abs(d_ticks) < 5000:
                meas_v = (d_ticks * self.meters_per_tick) / dt
            else:
                meas_v = true_speed_ms + random.gauss(0.0, 0.08)
        else:
            meas_v = true_speed_ms + random.gauss(0.0, 0.08)
        self.last_enc = enc_count

        meas_w = true_yaw_rate_rads + random.gauss(0.0, 0.015)

        H = np.zeros((2, 5))
        H[0, 3] = 1.0
        H[1, 4] = 1.0
        R = np.diag([0.05, 0.01])

        z_meas = np.array([meas_v, meas_w])
        y = z_meas - (H @ self.X)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.X = self.X + K @ y
        self.P = (np.eye(5) - K @ H) @ self.P

    def update_gps(self, true_x, true_z, true_yaw_deg):
        if not self.gps_available:
            self.pos_error_m = math.hypot(self.X[0] - true_x, self.X[1] - true_z)
            return

        gps_x = true_x + random.gauss(0.0, 0.35)
        gps_z = true_z + random.gauss(0.0, 0.35)
        gps_th = math.radians(true_yaw_deg) + random.gauss(0.0, 0.02)

        H = np.zeros((3, 5))
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        H[2, 2] = 1.0
        R = np.diag([0.35, 0.35, 0.03])

        y = np.array([gps_x - self.X[0], gps_z - self.X[1], 0.0])
        y[2] = (gps_th - self.X[2] + math.pi) % (2.0 * math.pi) - math.pi

        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.X = self.X + K @ y
        self.X[2] = (self.X[2] + math.pi) % (2.0 * math.pi) - math.pi
        self.P = (np.eye(5) - K @ H) @ self.P
        self.pos_error_m = math.hypot(self.X[0] - true_x, self.X[1] - true_z)

    def get_estimated_pose(self):
        return float(self.X[0]), float(self.X[1]), float(math.degrees(self.X[2]) % 360.0)

    def get_uncertainty_radius(self):
        return float(min(8.0, max(2.2, math.sqrt(self.P[0, 0] + self.P[1, 1]) * 3.5)))


class EkfVisualizer3D:
    def __init__(self, init_x, init_z):
        self.ghost_box = Entity(
            model='cube',
            position=(init_x, 0.09, init_z),
            scale=(2.3, 0.03, 4.6),
            color=color.rgba32(0, 240, 255, 85)
        )
        self.cov_ring = Entity(
            model='cube',
            position=(init_x, 0.07, init_z),
            scale=(3.0, 0.02, 3.0),
            color=color.rgba32(255, 210, 40, 45)
        )

    def update(self, est_x, est_z, est_yaw, unc_radius, gps_ok):
        self.ghost_box.position = (est_x, 0.09, est_z)
        self.ghost_box.rotation_y = est_yaw
        self.cov_ring.position = (est_x, 0.07, est_z)
        self.cov_ring.scale = (unc_radius * 2.0, 0.02, unc_radius * 2.0)

        if gps_ok:
            self.ghost_box.color = color.rgba32(0, 240, 255, 75)
            self.cov_ring.color  = color.rgba32(0, 240, 255, 30)
        else:
            self.ghost_box.color = color.rgba32(255, 165, 0, 120)
            self.cov_ring.color  = color.rgba32(255, 120, 0, 55)