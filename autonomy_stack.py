import heapq
import math
import numpy as np
from panda3d.core import PNMImage
from hw_bridge import fault_state, STEER_LIMIT_STEPS

# --- 1. A* (A-STAR) 3D UYUMLU OTONOM ROTA PLANLAYICI ---
class AStarPlanner:
    def __init__(self, map_graph):
        self.graph = map_graph
        self.blocked_edges = set()

    def block_near(self, x, z):
        best_e = None
        best_d = 1e9
        for edge in self.graph.edges:
            u, v = edge[0], edge[1]
            x1, _, z1 = self.graph.nodes[u]
            x2, _, z2 = self.graph.nodes[v]
            mx, mz = (x1 + x2) * 0.5, (z1 + z2) * 0.5
            d = math.hypot(mx - x, mz - z)
            if d < best_d:
                best_d = d
                best_e = (u, v)
        if best_e is not None:
            self.blocked_edges.add((best_e[0], best_e[1]))
            self.blocked_edges.add((best_e[1], best_e[0]))

    def plan(self, start_x, start_z, goal_x, goal_z, step_m=3.5):
        start_id = self.graph.nearest_node(start_x, start_z)
        goal_id  = self.graph.nearest_node(goal_x, goal_z)
        if start_id is None or goal_id is None:
            return []

        gx, _, gz = self.graph.nodes[goal_id]
        open_heap = [(0.0, start_id)]
        came_from = {}
        g_score = {start_id: 0.0}

        while open_heap:
            _, cur = heapq.heappop(open_heap)
            if cur == goal_id:
                node_path = []
                while cur in came_from:
                    node_path.append(cur)
                    cur = came_from[cur]
                node_path.append(start_id)
                node_path.reverse()
                wps = self._densify_waypoints(node_path, step_m)
                if wps:
                    lx, lz = wps[-1]
                    rem = math.hypot(goal_x - lx, goal_z - lz)
                    if rem > 1.0:
                        extra_steps = max(1, int(rem / step_m))
                        for s in range(1, extra_steps + 1):
                            t = s / float(extra_steps)
                            wps.append((lx + (goal_x - lx) * t, lz + (goal_z - lz) * t))
                return wps

            for nxt, base_cost in self.graph.adj.get(cur, []):
                penalty = 5000.0 if (cur, nxt) in self.blocked_edges else 0.0
                tentative_g = g_score[cur] + base_cost + penalty
                if tentative_g < g_score.get(nxt, 1e18):
                    came_from[nxt] = cur
                    g_score[nxt] = tentative_g
                    nx, _, nz = self.graph.nodes[nxt]
                    h = math.hypot(gx - nx, gz - nz)
                    heapq.heappush(open_heap, (tentative_g + h, nxt))

        return []

    def _densify_waypoints(self, node_ids, step_m):
        if not node_ids:
            return []
        waypoints = []
        for i in range(len(node_ids) - 1):
            x1, _, z1 = self.graph.nodes[node_ids[i]]
            x2, _, z2 = self.graph.nodes[node_ids[i + 1]]
            seg_len = math.hypot(x2 - x1, z2 - z1)
            steps = max(1, int(seg_len / step_m))
            for s in range(steps):
                t = s / float(steps)
                waypoints.append((x1 + (x2 - x1) * t, z1 + (z2 - z1) * t))
        last_pt = self.graph.nodes[node_ids[-1]]
        waypoints.append((last_pt[0], last_pt[2]))
        return waypoints

# --- 2. VEKTORIZE 360 DERECE 3D LIDAR MOTORU ---
class Lidar3DEngine:
    def __init__(self, num_rays=72, max_range=42.0, height=1.96):
        self.num_rays = num_rays
        self.max_range = max_range
        self.height = height
        self.angles_rad = np.linspace(0, 2 * np.pi, num_rays, endpoint=False)
        self.channels = [-0.08, -0.02, 0.04, 0.10]
        self.static_aabb = np.zeros((0, 6), dtype=np.float32)
        self.latest_pointcloud = np.zeros((0, 4), dtype=np.float32)

    def set_static_boxes(self, boxes_list):
        if boxes_list:
            self.static_aabb = np.array(boxes_list, dtype=np.float32)

    def scan(self, ox, oz, yaw_deg, dyn_boxes):
        if dyn_boxes and len(self.static_aabb) > 0:
            aabb = np.vstack((self.static_aabb, np.array(dyn_boxes, dtype=np.float32)))
        elif len(self.static_aabb) > 0:
            aabb = self.static_aabb
        else:
            return np.full(self.num_rays, self.max_range, dtype=np.float32)

        yaw_rad = math.radians(yaw_deg)
        world_angles = yaw_rad + self.angles_rad
        dx = np.sin(world_angles).astype(np.float32)
        dz = np.cos(world_angles).astype(np.float32)

        safe_dx = np.where(np.abs(dx) > 1e-6, dx, 1e-6)
        safe_dz = np.where(np.abs(dz) > 1e-6, dz, 1e-6)
        inv_dx = 1.0 / safe_dx
        inv_dz = 1.0 / safe_dz

        t1 = (aabb[None, :, 0] - ox) * inv_dx[:, None]
        t2 = (aabb[None, :, 1] - ox) * inv_dx[:, None]
        tx_min = np.minimum(t1, t2)
        tx_max = np.maximum(t1, t2)

        t3 = (aabb[None, :, 4] - oz) * inv_dz[:, None]
        t4 = (aabb[None, :, 5] - oz) * inv_dz[:, None]
        tz_min = np.minimum(t3, t4)
        tz_max = np.maximum(t3, t4)

        t_enter = np.maximum(tx_min, tz_min)
        t_exit  = np.minimum(tx_max, tz_max)

        hit_mask = (t_exit >= np.maximum(0.0, t_enter)) & (t_enter > 0.4) & (t_enter < self.max_range)
        t_valid  = np.where(hit_mask, t_enter, self.max_range)
        ranges   = np.min(t_valid, axis=1)

        if fault_state['lidar_noise']:
            noise = np.random.normal(0.0, 1.8, size=self.num_rays).astype(np.float32)
            ranges = np.clip(ranges + noise, 1.2, self.max_range)
            ranges[::6] = self.max_range

        pc_list = []
        for ch_pitch in self.channels:
            cos_p, sin_p = math.cos(ch_pitch), math.sin(ch_pitch)
            x_ros = ranges * cos_p * np.cos(-self.angles_rad)
            y_ros = ranges * cos_p * np.sin(-self.angles_rad)
            z_ros = ranges * sin_p
            valid = (z_ros > -self.height) & (ranges < self.max_range - 0.1)
            if np.any(valid):
                intens = np.clip(255.0 * (1.0 - ranges[valid] / self.max_range), 20.0, 255.0)
                pc_list.append(np.column_stack((x_ros[valid], y_ros[valid], z_ros[valid], intens)))

        self.latest_pointcloud = np.vstack(pc_list).astype(np.float32) if pc_list else np.zeros((0, 4), dtype=np.float32)
        return ranges

# --- 3. GPU FRAMEBUFFER AI VISION DETECTOR ---
class GpuPixelVision:
    def __init__(self):
        self.pnm = PNMImage()
        self.skip = 0
        self.red_px = 0
        self.blue_px = 0

    def process(self, win, car_x, car_z, car_yaw, signs):
        self.skip = (self.skip + 1) % 3
        if self.skip != 0:
            return None, 0, self.red_px, self.blue_px

        if win.getScreenshot(self.pnm):
            w, h = self.pnm.getXSize(), self.pnm.getYSize()
            sx, sy = max(1, w // 160), max(1, h // 90)
            r_cnt, b_cnt = 0, 0
            for py in range(int(h * 0.18), int(h * 0.62), sy):
                for px in range(int(w * 0.22), int(w * 0.72), sx):
                    r = self.pnm.getRedVal(px, py)
                    g = self.pnm.getGreenVal(px, py)
                    b = self.pnm.getBlueVal(px, py)
                    if r > 185 and g < 65 and b < 65:
                        r_cnt += 1
                    elif b > 195 and r < 60 and 75 < g < 155:
                        b_cnt += 1
            self.red_px, self.blue_px = r_cnt, b_cnt

        rad_y = math.radians(car_yaw)
        fwd_x, fwd_z = math.sin(rad_y), math.cos(rad_y)
        best_sign, best_dist = None, 13.0

        for s in signs:
            vx, vz = s.x - car_x, s.z - car_z
            dist = math.hypot(vx, vz)
            if 1.8 < dist < best_dist:
                dot_fwd = (vx * fwd_x + vz * fwd_z) / dist
                facing_err = abs(((car_yaw + 180.0 - s.face_yaw + 180.0) % 360.0) - 180.0)
                if dot_fwd > 0.68 and facing_err < 45.0:
                    best_dist = dist
                    best_sign = s

        if best_sign is not None and (self.red_px >= 2 or self.blue_px >= 2 or best_dist < 11.0):
            conf = min(99, 82 + int((13.0 - best_dist) * 1.4) + min(8, self.red_px + self.blue_px))
            return best_sign, conf, self.red_px, self.blue_px

        return None, 0, self.red_px, self.blue_px

# --- 4. ANTI-ORBIT PURE PURSUIT (ACKERMANN SAF TAKIP) KONTROLCUSU ---
def compute_pure_pursuit_steer(car_x, car_z, car_yaw, waypoints, wheelbase_m=2.7, lookahead_m=10.5):
    if not waypoints:
        return 0, True, 1.0

    rad_y = math.radians(car_yaw)
    fwd_x, fwd_z = math.sin(rad_y), math.cos(rad_y)

    while len(waypoints) > 1:
        wx, wz = waypoints[0]
        dx, dz = wx - car_x, wz - car_z
        dist = math.hypot(dx, dz)
        dot_fwd = (dx * fwd_x + dz * fwd_z) / max(0.1, dist)
        if dist < 5.0 or (dot_fwd < -0.10 and dist < 12.0):
            waypoints.pop(0)
        else:
            break

    if len(waypoints) == 1 and math.hypot(waypoints[0][0] - car_x, waypoints[0][1] - car_z) < 2.6:
        waypoints.clear()
        return 0, True, 1.0

    target_pt = waypoints[-1]
    for wx, wz in waypoints:
        if math.hypot(wx - car_x, wz - car_z) >= lookahead_m:
            target_pt = (wx, wz)
            break

    dx = target_pt[0] - car_x
    dz = target_pt[1] - car_z
    ld = max(2.0, math.hypot(dx, dz))

    target_angle_deg = math.degrees(math.atan2(dx, dz))
    alpha_deg = (target_angle_deg - car_yaw + 180.0) % 360.0 - 180.0
    alpha_rad = math.radians(alpha_deg)

    steer_rad = math.atan2(2.0 * wheelbase_m * math.sin(alpha_rad), ld)
    steer_deg = max(-32.0, min(32.0, math.degrees(steer_rad)))
    steer_steps = int((steer_deg / 32.0) * STEER_LIMIT_STEPS)

    abs_err = abs(alpha_deg)
    speed_scale = 0.45 if abs_err > 35.0 else (0.70 if abs_err > 18.0 else 1.0)
    return steer_steps, False, speed_scale