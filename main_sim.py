import math
import random
import time
import numpy as np
from PIL import Image, ImageDraw
from panda3d.core import Texture as P3DTexture
from ursina import *

from hw_bridge import (
    hw_state, fault_state, F710Controller, start_hil_bridge, BlackBoxRecorder,
    MAX_DAC_SCALE, DAC_DEADBAND, STEER_LIMIT_STEPS, BRAKE_MAX_STEPS
)
from gps_map_engine import MapGraph
from autonomy_stack import AStarPlanner, Lidar3DEngine, GpuPixelVision, compute_pure_pursuit_steer
from digital_twin_analytics import ThermalEnergyTwin, DynamicBrakeCarpet, start_web_cockpit, twin_telemetry
from ekf_navigation import ExtendedKalmanFilter, EkfVisualizer3D

start_hil_bridge()
start_web_cockpit(8080)
f710 = F710Controller()
blackbox = BlackBoxRecorder()

city_map = MapGraph()
city_map.build_from_osm()

app = Ursina(
    title='STM32F407 VCU - Yuksek Hassasiyetli 3D Yol + HD Mini-Nav + EKF + AI Vision HIL',
    borderless=False,
    development_mode=False
)
window.size = window.fullscreen_size
window.position = (0, 0)
window.color = color.rgb32(18, 24, 36)

sky_ent = Sky(color=color.rgb32(34, 52, 78))
sun = DirectionalLight()
sun.look_at(Vec3(1, -1, 1))
amb_light = AmbientLight(color=color.rgba32(155, 165, 185, 255))

map_w = max(1200, (city_map.bounds[1] - city_map.bounds[0]) + 300)
map_h = max(1200, (city_map.bounds[3] - city_map.bounds[2]) + 300)
ground = Entity(model='plane', position=(0, -0.2, 0), scale=(map_w, 1, map_h), color=color.rgb32(34, 62, 44))

static_boxes = []
barriers = []
road_post_entities = []

for u, v, r_width, rtype, street_name, oneway, struct_type in city_map.edges:
    x1, _, z1 = city_map.nodes[u]
    x2, _, z2 = city_map.nodes[v]
    cx, cz = (x1 + x2) * 0.5, (z1 + z2) * 0.5
    horiz_len = math.hypot(x2 - x1, z2 - z1)
    if horiz_len < 0.05:
        continue
    yaw_deg = math.degrees(math.atan2(x2 - x1, z2 - z1))

    road_col = color.rgb32(34, 38, 46) if rtype in ("motorway", "trunk", "primary", "secondary") else color.rgb32(48, 52, 60)

    Entity(model='cube', position=(cx, 0.02, cz), rotation=(0, yaw_deg, 0),
           scale=(r_width, 0.08, horiz_len + r_width * 0.75), color=road_col)

    num_dashes = max(1, int(horiz_len / 9.0))
    for i in range(num_dashes):
        t = (i + 0.5) / float(num_dashes)
        dx_p = x1 + (x2 - x1) * t
        dz_p = z1 + (z2 - z1) * t
        Entity(model='cube', position=(dx_p, 0.07, dz_p), rotation=(0, yaw_deg, 0),
               scale=(0.35, 0.02, 3.6), color=color.rgb32(235, 190, 45))

    if horiz_len > 26.0:
        perp_x = math.cos(math.radians(yaw_deg)) * (r_width * 0.5 + 0.5)
        perp_z = -math.sin(math.radians(yaw_deg)) * (r_width * 0.5 + 0.5)
        trim = 12.0 / horiz_len
        n_posts = max(2, int((horiz_len - 24.0) / 6.5))
        for p in range(n_posts):
            t = trim + (1.0 - 2.0 * trim) * (p / float(max(1, n_posts - 1)))
            bx = x1 + (x2 - x1) * t
            bz = z1 + (z2 - z1) * t
            col = color.rgb32(225, 45, 45) if (p % 2 == 0) else color.rgb32(235, 238, 242)
            for sgn in (-1, 1):
                px, pz = bx + sgn * perp_x, bz + sgn * perp_z
                if any(math.hypot(px - nx, pz - nz) < 9.5 for nx, _, nz in city_map.nodes.values()):
                    continue
                ent_p = Entity(model='cube', position=(px, 0.38, pz), rotation_y=yaw_deg, scale=(0.55, 0.76, 1.4), color=col)
                b_box = (px - 0.5, px + 0.5, pz - 0.5, pz + 0.5, 0.0)
                s_box = (px - 0.5, px + 0.5, 0.0, 0.76, pz - 0.5, pz + 0.5)
                barriers.append(b_box)
                static_boxes.append(s_box)
                road_post_entities.append((px, pz, ent_p, b_box, s_box))


class ParkingLotSystem:
    def __init__(self, graph):
        self.graph = graph
        self.slots = []
        self.selected_idx = 0
        self.pad_markers = []
        self.corridor_width = 18.0
        self.slot_width = 3.8
        self.slot_length = 6.2
        self.lot_center = (0.0, 0.0)
        self.lot_yaw = 0.0
        self.lot_corners = []
        self.gate_pos = (0.0, 0.0)
        self.gate_inner = (0.0, 0.0)
        self.gate_node_id = None
        self.center_node_id = None
        self._build_parking_lot()

    def _clear_road_barriers_near_gate(self, gx, gz, radius=22.0):
        for px, pz, ent_p, b_box, s_box in list(road_post_entities):
            if math.hypot(px - gx, pz - gz) < radius:
                destroy(ent_p)
                if b_box in barriers:
                    barriers.remove(b_box)
                if s_box in static_boxes:
                    static_boxes.remove(s_box)

    def _connect_graph_nodes(self, id_a, id_b):
        xa, _, za = self.graph.nodes[id_a]
        xb, _, zb = self.graph.nodes[id_b]
        dist = max(0.5, math.hypot(xb - xa, zb - za))
        self.graph.adj.setdefault(id_a, []).append((id_b, dist))
        self.graph.adj.setdefault(id_b, []).append((id_a, dist))

    def _build_parking_lot(self):
        best_edge = None
        best_len = 0.0
        for u, v, r_width, rtype, _, _, _ in self.graph.edges:
            x1, _, z1 = self.graph.nodes[u]
            x2, _, z2 = self.graph.nodes[v]
            seg_l = math.hypot(x2 - x1, z2 - z1)
            mx, mz = (x1 + x2) * 0.5, (z1 + z2) * 0.5
            if seg_l > 40.0 and 15.0 < math.hypot(mx, mz) < 120.0 and seg_l > best_len:
                best_len = seg_l
                best_edge = (u, v, x1, z1, x2, z2, r_width)

        if best_edge is not None:
            u_e, v_e, x1, z1, x2, z2, r_width = best_edge
            gx, gz = (x1 + x2) * 0.5, (z1 + z2) * 0.5
            road_yaw = math.degrees(math.atan2(x2 - x1, z2 - z1)) % 360.0
        else:
            nid = list(self.graph.nodes.keys())[0]
            u_e = v_e = nid
            gx, _, gz = self.graph.nodes[nid]
            r_width = 7.5
            road_yaw = 0.0

        rad_r = math.radians(road_yaw)
        rfx, rfz = math.sin(rad_r), math.cos(rad_r)
        rrx, rrz = math.cos(rad_r), -math.sin(rad_r)

        lot_yaw = (road_yaw + 90.0) % 360.0
        fx, fz = rrx, rrz
        rx, rz = -rfx, -rfz

        lot_w = 44.0
        lot_l = 48.0
        offset_from_road = (r_width * 0.5) + (lot_l * 0.5) + 4.0
        lot_cx = gx + fx * offset_from_road
        lot_cz = gz + fz * offset_from_road

        self.lot_center = (lot_cx, lot_cz)
        self.lot_yaw = lot_yaw
        self.gate_pos = (gx, gz)
        self.gate_inner = (gx + fx * ((r_width * 0.5) + 7.5), gz + fz * ((r_width * 0.5) + 7.5))

        self.gate_node_id = "PARK_GATE"
        self.center_node_id = "PARK_CENTER"
        self.graph.nodes[self.gate_node_id] = (gx, 0.0, gz)
        self.graph.nodes[self.center_node_id] = (lot_cx, 0.0, lot_cz)
        if u_e in self.graph.nodes:
            self._connect_graph_nodes(u_e, self.gate_node_id)
        if v_e in self.graph.nodes and v_e != u_e:
            self._connect_graph_nodes(v_e, self.gate_node_id)
        self._connect_graph_nodes(self.gate_node_id, self.center_node_id)

        self._clear_road_barriers_near_gate(gx, gz, radius=22.0)

        hw, hl = lot_w * 0.5, lot_l * 0.5
        self.lot_corners = [
            (lot_cx - rx * hw - fx * hl, lot_cz - rz * hw - fz * hl),
            (lot_cx + rx * hw - fx * hl, lot_cz + rz * hw - fz * hl),
            (lot_cx + rx * hw + fx * hl, lot_cz + rz * hw + fz * hl),
            (lot_cx - rx * hw + fx * hl, lot_cz - rz * hw + fz * hl),
        ]

        Entity(model='cube', position=(lot_cx, 0.03, lot_cz), rotation_y=lot_yaw,
               scale=(lot_w, 0.06, lot_l), color=color.rgb32(36, 44, 56))
        Entity(model='cube', position=(lot_cx, 0.045, lot_cz), rotation_y=lot_yaw,
               scale=(lot_w + 0.8, 0.03, lot_l + 0.8), color=color.rgb32(0, 195, 255))

        apron_x = gx + fx * ((r_width * 0.5) + 2.5)
        apron_z = gz + fz * ((r_width * 0.5) + 2.5)
        Entity(model='cube', position=(apron_x, 0.04, apron_z), rotation_y=lot_yaw,
               scale=(14.0, 0.05, 8.0), color=color.rgb32(46, 54, 66))

        for d_idx in range(-2, 3):
            dx_c = lot_cx + fx * (d_idx * 7.5)
            dz_c = lot_cz + fz * (d_idx * 7.5)
            Entity(model='cube', position=(dx_c, 0.065, dz_c), rotation_y=lot_yaw,
                   scale=(0.35, 0.02, 3.8), color=color.rgb32(180, 200, 225))

        for side_idx, side_sgn in enumerate((1, -1)):
            for i in range(4):
                slot_num = side_idx * 4 + i + 1
                row_offset = -10.5 + i * 7.0
                slot_x = lot_cx + rx * (side_sgn * 13.5) + fx * row_offset
                slot_z = lot_cz + rz * (side_sgn * 13.5) + fz * row_offset
                entry_x = lot_cx + rx * (side_sgn * 3.8) + fx * row_offset
                entry_z = lot_cz + rz * (side_sgn * 3.8) + fz * row_offset
                park_yaw = math.degrees(math.atan2(entry_x - slot_x, entry_z - slot_z)) % 360.0

                ent_nid = f"PARK_ENT_{slot_num}"
                self.graph.nodes[ent_nid] = (entry_x, 0.0, entry_z)
                self._connect_graph_nodes(self.center_node_id, ent_nid)

                Entity(model='cube', position=(slot_x, 0.06, slot_z), rotation_y=lot_yaw,
                       scale=(self.slot_length, 0.04, self.slot_width), color=color.rgb32(52, 64, 82))
                Entity(model='cube', position=(slot_x + fx * 1.95, 0.075, slot_z + fz * 1.95), rotation_y=lot_yaw,
                       scale=(self.slot_length, 0.03, 0.16), color=color.rgb32(250, 215, 55))
                Entity(model='cube', position=(slot_x - fx * 1.95, 0.075, slot_z - fz * 1.95), rotation_y=lot_yaw,
                       scale=(self.slot_length, 0.03, 0.16), color=color.rgb32(250, 215, 55))

                ring = Entity(model='cube', position=(slot_x, 0.10, slot_z), rotation_y=lot_yaw,
                              scale=(1.8, 0.06, 1.8), color=color.rgb32(0, 225, 255))
                Text(text=f"P{slot_num}", position=(slot_x - 0.65, 1.75, slot_z), billboard=True, scale=6.2, color=color.cyan)
                self.pad_markers.append(ring)

                self.slots.append({
                    "name": f"P{slot_num}",
                    "slot_pos": (slot_x, slot_z),
                    "entry_pos": (entry_x, entry_z),
                    "exit_pos": (gx, gz),
                    "lane_yaw": lot_yaw,
                    "park_yaw": park_yaw,
                    "fwd_vec": (fx, fz),
                    "right_vec": (rx * side_sgn, rz * side_sgn),
                    "side_sgn": side_sgn,
                })

        for side_sgn in (1, -1):
            wall_x = lot_cx + rx * (side_sgn * 21.5)
            wall_z = lot_cz + rz * (side_sgn * 21.5)
            Entity(model='cube', position=(wall_x, 0.45, wall_z), rotation_y=lot_yaw,
                   scale=(0.55, 0.90, lot_l), color=color.rgb32(215, 65, 55))

        back_wall_x = lot_cx + fx * (lot_l * 0.5)
        back_wall_z = lot_cz + fz * (lot_l * 0.5)
        Entity(model='cube', position=(back_wall_x, 0.45, back_wall_z), rotation_y=lot_yaw,
               scale=(lot_w, 0.90, 0.55), color=color.rgb32(215, 65, 55))

    def highlight_slot(self, idx):
        self.selected_idx = idx % len(self.slots)
        for i, m in enumerate(self.pad_markers):
            m.color = color.rgb32(255, 70, 170) if i == self.selected_idx else color.rgb32(0, 225, 255)
        return self.slots[self.selected_idx]


parking_lot = ParkingLotSystem(city_map)
planner = AStarPlanner(city_map)


class TrafficSign3D:
    def __init__(self, x, y, z, face_yaw, sign_type, label_text):
        self.x, self.y, self.z, self.face_yaw = x, 0.0, z, face_yaw
        self.sign_type, self.label_text = sign_type, label_text
        self.cooldown = 0.0

        self.root = Entity(position=(x, 0.0, z), rotation_y=face_yaw)
        Entity(parent=self.root, model='cube', position=(0, 1.5, 0), scale=(0.14, 3.0, 0.14), color=color.rgb32(150, 160, 175))
        if sign_type == "STOP":
            Entity(parent=self.root, model='cube', position=(0, 2.75, 0.08), scale=(1.15, 1.15, 0.08), color=color.white)
            Entity(parent=self.root, model='cube', position=(0, 2.75, 0.10), scale=(1.02, 1.02, 0.08), color=color.rgb32(235, 20, 20))
            Text(parent=self.root, text="DUR", position=(-0.38, 2.86, 0.16), scale=11, color=color.white)
        elif sign_type in ("SPEED_15", "SPEED_35", "SPEED_50"):
            Entity(parent=self.root, model='cube', position=(0, 2.75, 0.08), scale=(1.12, 1.12, 0.08), color=color.rgb32(235, 20, 20))
            Entity(parent=self.root, model='cube', position=(0, 2.75, 0.10), scale=(0.86, 0.86, 0.08), color=color.white)
            spd_str = sign_type.split("_")[1]
            Text(parent=self.root, text=spd_str, position=(-0.24, 2.88, 0.16), scale=13, color=color.black)
        elif sign_type in ("TURN_RIGHT", "TURN_LEFT"):
            Entity(parent=self.root, model='cube', position=(0, 2.75, 0.08), scale=(1.12, 1.12, 0.08), color=color.white)
            Entity(parent=self.root, model='cube', position=(0, 2.75, 0.10), scale=(0.98, 0.98, 0.08), color=color.rgb32(15, 110, 245))
            arrow = "->" if sign_type == "TURN_RIGHT" else "<-"
            Text(parent=self.root, text=arrow, position=(-0.26, 2.88, 0.16), scale=13, color=color.white)


traffic_signs = []
placed_sign_coords = []
sign_templates = [
    ("STOP", "DUR LEVHASI"),
    ("SPEED_35", "HIZ SINIRI: 35"),
    ("TURN_LEFT", "SOLA MECBURI YON"),
    ("SPEED_15", "HIZ SINIRI: 15"),
    ("TURN_RIGHT", "SAGA MECBURI YON"),
    ("SPEED_50", "HIZ SINIRI: 50"),
]

for idx, (u, v, r_width, rtype, _, _, _) in enumerate(city_map.edges):
    if len(traffic_signs) >= 42:
        break
    x1, _, z1 = city_map.nodes[u]
    x2, _, z2 = city_map.nodes[v]
    seg_len = math.hypot(x2 - x1, z2 - z1)
    if seg_len < 16.0:
        continue
    yaw_road = math.degrees(math.atan2(x2 - x1, z2 - z1)) % 360.0
    rad_r = math.radians(yaw_road)
    fx, fz = math.sin(rad_r), math.cos(rad_r)
    rx, rz = math.cos(rad_r), -math.sin(rad_r)

    sx = x2 - fx * 6.5 + rx * (r_width * 0.5 + 0.9)
    sz = z2 - fz * 6.5 + rz * (r_width * 0.5 + 0.9)

    if math.hypot(sx, sz) < 12.0 or math.hypot(sx - parking_lot.gate_pos[0], sz - parking_lot.gate_pos[1]) < 24.0:
        continue
    if any(math.hypot(sx - px, sz - pz) < 28.0 for px, pz in placed_sign_coords):
        continue

    if rtype in ("motorway", "trunk", "primary"):
        stype, slabel = ("SPEED_50", "HIZ SINIRI: 50") if (idx % 2 == 0) else ("SPEED_35", "HIZ SINIRI: 35")
    else:
        stype, slabel = sign_templates[idx % len(sign_templates)]

    face_yaw = (yaw_road + 180.0) % 360.0
    s_obj = TrafficSign3D(sx, 0.0, sz, face_yaw, stype, slabel)
    traffic_signs.append(s_obj)
    placed_sign_coords.append((sx, sz))
    static_boxes.append((s_obj.x - 0.25, s_obj.x + 0.25, 0.0, 3.0, s_obj.z - 0.25, s_obj.z + 0.25))


class IntersectionTrafficLight:
    def __init__(self, node_id, x, z, phase_offset=0.0):
        self.node_id = node_id
        self.x = x
        self.z = z
        self.timer = phase_offset % 16.0
        self.cycle_len = 16.0
        self.ns_state = "GREEN"
        self.ew_state = "RED"

        self.root = Entity(position=(x + 5.2, 0.0, z + 5.2))
        Entity(parent=self.root, model='cube', position=(0, 2.1, 0), scale=(0.18, 4.2, 0.18), color=color.rgb32(70, 78, 90))
        Entity(parent=self.root, model='cube', position=(0, 3.6, 0), scale=(0.48, 1.35, 0.48), color=color.rgb32(22, 26, 32))

        self.lamp_ns_r = Entity(parent=self.root, model='cube', position=(0, 4.02, 0), scale=(0.30, 0.28, 0.54), color=color.rgb32(90, 20, 20))
        self.lamp_ns_y = Entity(parent=self.root, model='cube', position=(0, 3.60, 0), scale=(0.30, 0.28, 0.54), color=color.rgb32(90, 75, 15))
        self.lamp_ns_g = Entity(parent=self.root, model='cube', position=(0, 3.18, 0), scale=(0.30, 0.28, 0.54), color=color.rgb32(15, 90, 35))

        self.lamp_ew_r = Entity(parent=self.root, model='cube', position=(0, 4.02, 0), scale=(0.54, 0.28, 0.30), color=color.rgb32(90, 20, 20))
        self.lamp_ew_y = Entity(parent=self.root, model='cube', position=(0, 3.60, 0), scale=(0.54, 0.28, 0.30), color=color.rgb32(90, 75, 15))
        self.lamp_ew_g = Entity(parent=self.root, model='cube', position=(0, 3.18, 0), scale=(0.54, 0.28, 0.30), color=color.rgb32(15, 90, 35))

        self.stop_ring = Entity(model='cube', position=(x, 0.06, z), scale=(8.5, 0.02, 8.5), color=color.rgba32(255, 45, 45, 45))
        self._apply_colors()

    def _apply_colors(self):
        self.lamp_ns_r.color = color.rgb32(255, 35, 35) if self.ns_state == "RED" else color.rgb32(70, 15, 15)
        self.lamp_ns_y.color = color.rgb32(255, 210, 25) if self.ns_state == "YELLOW" else color.rgb32(70, 58, 12)
        self.lamp_ns_g.color = color.rgb32(25, 245, 95) if self.ns_state == "GREEN" else color.rgb32(12, 65, 25)

        self.lamp_ew_r.color = color.rgb32(255, 35, 35) if self.ew_state == "RED" else color.rgb32(70, 15, 15)
        self.lamp_ew_y.color = color.rgb32(255, 210, 25) if self.ew_state == "YELLOW" else color.rgb32(70, 58, 12)
        self.lamp_ew_g.color = color.rgb32(25, 245, 95) if self.ew_state == "GREEN" else color.rgb32(12, 65, 25)

        if self.ns_state == "GREEN":
            self.stop_ring.color = color.rgba32(30, 235, 110, 45)
        elif self.ew_state == "GREEN":
            self.stop_ring.color = color.rgba32(255, 185, 30, 45)
        else:
            self.stop_ring.color = color.rgba32(255, 40, 40, 55)

    def update(self, dt):
        self.timer = (self.timer + dt) % self.cycle_len
        t = self.timer
        if t < 6.5:
            self.ns_state, self.ew_state = "GREEN", "RED"
        elif t < 8.0:
            self.ns_state, self.ew_state = "YELLOW", "RED"
        elif t < 14.5:
            self.ns_state, self.ew_state = "RED", "GREEN"
        else:
            self.ns_state, self.ew_state = "RED", "YELLOW"
        self._apply_colors()

    def state_for_heading(self, yaw_deg):
        rad = math.radians(yaw_deg)
        if abs(math.cos(rad)) >= abs(math.sin(rad)):
            return self.ns_state
        return self.ew_state


traffic_lights = []
placed_tl_coords = []
for idx, (nid, neighbors) in enumerate(city_map.adj.items()):
    if len(neighbors) >= 3 and nid in city_map.nodes:
        nx, _, nz = city_map.nodes[nid]
        if math.hypot(nx, nz) < 18.0:
            continue
        if any(math.hypot(nx - px, nz - pz) < 60.0 for px, pz in placed_tl_coords):
            continue
        tl = IntersectionTrafficLight(nid, nx, nz, phase_offset=idx * 4.0)
        traffic_lights.append(tl)
        placed_tl_coords.append((nx, nz))
        static_boxes.append((nx + 4.9, nx + 5.5, 0.0, 4.2, nz + 4.9, nz + 5.5))
        if len(traffic_lights) >= 12:
            break


start_node_id = city_map.nearest_node(0.0, 0.0) or list(city_map.nodes.keys())[0]
sx0, _, sz0 = city_map.nodes[start_node_id]

init_yaw = 0.0
if city_map.adj.get(start_node_id):
    nb_id = city_map.adj[start_node_id][0][0]
    nx_nb, _, nz_nb = city_map.nodes[nb_id]
    init_yaw = math.degrees(math.atan2(nx_nb - sx0, nz_nb - sz0)) % 360.0

car_root = Entity(position=(sx0, 0.0, sz0), rotation_y=init_yaw)

thermal_twin = ThermalEnergyTwin()
brake_carpet = DynamicBrakeCarpet(car_root)
ekf_filter   = ExtendedKalmanFilter(sx0, sz0, init_yaw)
ekf_vis      = EkfVisualizer3D(sx0, sz0)

pink_main  = color.rgb32(238, 92, 170)
pink_dark  = color.rgb32(205, 68, 142)
pink_light = color.rgb32(252, 132, 196)
glass_tint = color.rgb32(28, 36, 48)
stripe_blk = color.rgb32(20, 22, 26)

Entity(parent=car_root, model='cube', position=(0, 0.36, 0.0), scale=(2.05, 0.34, 4.35), color=pink_main)
Entity(parent=car_root, model='cube', position=(0, 0.22, 0.1), scale=(2.12, 0.16, 4.10), color=pink_dark)
Entity(parent=car_root, model='cube', position=(0, 0.42, 2.15), rotation_x=14, scale=(1.88, 0.34, 0.65), color=pink_main)
Entity(parent=car_root, model='cube', position=(0, 0.30, 2.38), rotation_x=28, scale=(1.62, 0.24, 0.35), color=pink_dark)
Entity(parent=car_root, model='cube', position=(0, 0.56, 1.55), rotation_x=9, scale=(1.92, 0.30, 1.35), color=pink_main)
Entity(parent=car_root, model='cube', position=(0, 0.69, 1.48), rotation_x=9, scale=(0.76, 0.04, 1.25), color=stripe_blk)
for sx in (-0.20, 0.0, 0.20):
    Entity(parent=car_root, model='cube', position=(sx, 0.715, 1.48), rotation_x=9, scale=(0.07, 0.02, 1.22), color=pink_light)
for fx in (-0.86, 0.86):
    Entity(parent=car_root, model='cube', position=(fx, 0.64, 1.35), scale=(0.46, 0.34, 1.25), color=pink_light)
    Entity(parent=car_root, model='cube', position=(fx, 0.52, 1.35), scale=(0.50, 0.22, 1.35), color=pink_main)
    Entity(parent=car_root, model='cube', position=(fx, 0.62, -1.30), scale=(0.48, 0.62, 1.45), color=pink_main)

Entity(parent=car_root, model='cube', position=(0, 1.05, -0.35), scale=(1.46, 0.62, 1.65), color=pink_main)
Entity(parent=car_root, model='cube', position=(0, 1.36, -0.35), scale=(1.28, 0.14, 1.45), color=pink_light)
Entity(parent=car_root, model='cube', position=(0, 1.02, 0.68), rotation_x=-42, scale=(1.32, 0.78, 0.10), color=glass_tint)
Entity(parent=car_root, model='cube', position=(0, 0.96, -1.48), rotation_x=28, scale=(1.40, 0.52, 1.25), color=pink_main)

for side in (-1, 1):
    Entity(parent=car_root, model='cube', position=(side * 1.04, 0.56, -0.25), scale=(0.04, 0.34, 0.95), color=color.white)
    Entity(parent=car_root, model='cube', position=(side * 1.05, 0.62, -0.10), scale=(0.03, 0.08, 0.35), color=color.rgb32(220, 40, 40))

Entity(parent=car_root, model='cube', position=(0, 1.62, -0.15), scale=(0.34, 0.42, 0.34), color=color.rgb32(215, 28, 32))
Entity(parent=car_root, model='cube', position=(0, 1.86, -0.15), scale=(0.38, 0.08, 0.38), color=color.rgb32(30, 34, 40))
Entity(parent=car_root, model='cube', position=(0, 1.96, -0.15), scale=(0.32, 0.14, 0.32), color=color.rgb32(0, 235, 130))

Entity(parent=car_root, model='cube', position=(-0.68, 0.52, 2.28), rotation_y=-18, scale=(0.36, 0.12, 0.08), color=color.white)
Entity(parent=car_root, model='cube', position=( 0.68, 0.52, 2.28), rotation_y= 18, scale=(0.36, 0.12, 0.08), color=color.white)
headlight_beam_l = Entity(parent=car_root, model='cube', position=(-0.65, 0.08, 9.5), scale=(1.8, 0.02, 14.0), color=color.rgba32(255, 250, 210, 55), enabled=False)
headlight_beam_r = Entity(parent=car_root, model='cube', position=( 0.65, 0.08, 9.5), scale=(1.8, 0.02, 14.0), color=color.rgba32(255, 250, 210, 55), enabled=False)

brake_light_l = Entity(parent=car_root, model='cube', position=(-0.65, 0.62, -2.18), scale=(0.42, 0.18, 0.08), color=color.rgb32(110, 15, 15))
brake_light_r = Entity(parent=car_root, model='cube', position=( 0.65, 0.62, -2.18), scale=(0.42, 0.18, 0.08), color=color.rgb32(110, 15, 15))
rev_light     = Entity(parent=car_root, model='cube', position=( 0.0,  0.55, -2.18), scale=(0.45, 0.14, 0.08), color=color.rgb32(40, 40, 45))

sig_fl = Entity(parent=car_root, model='cube', position=(-0.98, 0.48,  2.05), scale=(0.12, 0.16, 0.20), color=color.rgb32(90, 60, 10))
sig_rl = Entity(parent=car_root, model='cube', position=(-0.98, 0.55, -2.05), scale=(0.12, 0.16, 0.20), color=color.rgb32(90, 60, 10))
sig_fr = Entity(parent=car_root, model='cube', position=( 0.98, 0.48,  2.05), scale=(0.12, 0.16, 0.20), color=color.rgb32(90, 60, 10))
sig_rr = Entity(parent=car_root, model='cube', position=( 0.98, 0.55, -2.05), scale=(0.12, 0.16, 0.20), color=color.rgb32(90, 60, 10))

fl_pivot = Entity(parent=car_root, position=(-1.02, 0.38,  1.35))
fr_pivot = Entity(parent=car_root, position=( 1.02, 0.38,  1.35))
Entity(parent=fl_pivot, model='cube', scale=(0.28, 0.76, 0.76), color=color.rgb32(22, 24, 28))
Entity(parent=fr_pivot, model='cube', scale=(0.28, 0.76, 0.76), color=color.rgb32(22, 24, 28))
Entity(parent=car_root, model='cube', position=(-0.98, 0.38, -1.30), scale=(0.28, 0.76, 0.76), color=color.rgb32(22, 24, 28))
Entity(parent=car_root, model='cube', position=( 0.98, 0.38, -1.30), scale=(0.28, 0.76, 0.76), color=color.rgb32(22, 24, 28))

lidar_engine = Lidar3DEngine(num_rays=72, max_range=42.0, height=1.96)
lidar_engine.set_static_boxes(static_boxes)
vision_engine = GpuPixelVision()

lidar_visible = True
lidar_beams, lidar_dots = [], []
for i in range(lidar_engine.num_rays):
    b = Entity(parent=car_root, model='cube', position=(0, 1.96, -0.15), origin=(0, 0, -0.5),
               scale=(0.03, 0.03, 42.0), color=color.rgba32(0, 255, 120, 85))
    b.rotation_y = math.degrees(lidar_engine.angles_rad[i])
    d = Entity(model='cube', scale=0.22, color=color.rgb32(0, 255, 130))
    lidar_beams.append(b)
    lidar_dots.append(d)

active_waypoints = []
park_curve_waypoints = []
neon_markers = []
map_route_dots = []
mpc_visual_dots = [Entity(model='cube', position=(0, 0.14, 0), scale=(0.24, 0.08, 0.42), color=color.rgb32(0, 255, 140), enabled=False) for _ in range(7)]

map_overlay_open = False
view_cx = 0.5
view_cy = 0.5
view_span = 1.0
pan_dragging = False
pan_last_mouse = (0.0, 0.0)

min_x, max_x, min_z, max_z = city_map.bounds
span_x = max(1.0, max_x - min_x)
span_z = max(1.0, max_z - min_z)

BASE_MAP_RES = 4096


def build_hd_vector_nav_image():
    img = Image.new("RGBA", (BASE_MAP_RES, BASE_MAP_RES), (18, 22, 30, 255))
    draw = ImageDraw.Draw(img)

    grid_step = BASE_MAP_RES // 16
    for g in range(0, BASE_MAP_RES + 1, grid_step):
        draw.line([(g, 0), (g, BASE_MAP_RES)], fill=(25, 31, 42, 255), width=2)
        draw.line([(0, g), (BASE_MAP_RES, g)], fill=(25, 31, 42, 255), width=2)

    def w2px_f(wx, wz):
        px = ((wx - min_x) / span_x) * (BASE_MAP_RES - 1)
        py = (BASE_MAP_RES - 1) - (((wz - min_z) / span_z) * (BASE_MAP_RES - 1))
        return px, py

    px_per_m = BASE_MAP_RES / max(span_x, span_z)

    for u, v, r_width, rtype, _, _, _ in city_map.edges:
        x1, _, z1 = city_map.nodes[u]
        x2, _, z2 = city_map.nodes[v]
        p1, p2 = w2px_f(x1, z1), w2px_f(x2, z2)
        is_major = rtype in ("motorway", "trunk", "primary", "secondary")
        w_out = max(10.0, r_width * px_per_m * (1.24 if is_major else 1.12))
        b_col = (10, 13, 19, 255)
        draw.line([p1, p2], fill=b_col, width=int(round(w_out)))
        ro = w_out * 0.5
        draw.ellipse([p1[0]-ro, p1[1]-ro, p1[0]+ro, p1[1]+ro], fill=b_col)
        draw.ellipse([p2[0]-ro, p2[1]-ro, p2[0]+ro, p2[1]+ro], fill=b_col)

    for u, v, r_width, rtype, _, _, _ in city_map.edges:
        x1, _, z1 = city_map.nodes[u]
        x2, _, z2 = city_map.nodes[v]
        p1, p2 = w2px_f(x1, z1), w2px_f(x2, z2)
        is_major = rtype in ("motorway", "trunk", "primary", "secondary")
        w_in = max(6.0, r_width * px_per_m * (0.92 if is_major else 0.78))
        f_col = (192, 204, 224, 255) if is_major else (96, 108, 128, 255)

        draw.line([p1, p2], fill=f_col, width=int(round(w_in)))
        ri = w_in * 0.5
        draw.ellipse([p1[0]-ri, p1[1]-ri, p1[0]+ri, p1[1]+ri], fill=f_col)
        draw.ellipse([p2[0]-ri, p2[1]-ri, p2[0]+ri, p2[1]+ri], fill=f_col)

    lot_poly = [w2px_f(wx, wz) for wx, wz in parking_lot.lot_corners]
    draw.polygon(lot_poly, fill=(32, 54, 82, 255), outline=(0, 225, 255, 255))

    gate_px = w2px_f(*parking_lot.gate_pos)
    lot_c_px = w2px_f(*parking_lot.lot_center)
    draw.line([gate_px, lot_c_px], fill=(0, 215, 255, 255), width=max(10, int(px_per_m * 7.0)))

    for s in parking_lot.slots:
        sx, sz = s["slot_pos"]
        ex, ez = s["entry_pos"]
        p_slot = w2px_f(sx, sz)
        p_ent = w2px_f(ex, ez)
        draw.line([p_ent, p_slot], fill=(250, 215, 55, 255), width=max(6, int(px_per_m * 2.8)))
        r_s = max(6.0, px_per_m * 1.4)
        draw.ellipse([p_slot[0] - r_s, p_slot[1] - r_s, p_slot[0] + r_s, p_slot[1] + r_s],
                     fill=(0, 235, 255, 255), outline=(255, 255, 255, 255), width=2)

    return img


def pil_to_ursina_texture(pil_img, name="nav_tex"):
    p3d_tex = P3DTexture(name)
    w, h = pil_img.size
    p3d_tex.setup2dTexture(w, h, P3DTexture.TUnsignedByte, P3DTexture.FRgba8)
    p3d_tex.setRamImageAs(pil_img.transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes(), "RGBA")
    p3d_tex.setMagfilter(P3DTexture.FTLinear)
    p3d_tex.setMinfilter(P3DTexture.FTLinearMipmapLinear)
    p3d_tex.setWrapU(P3DTexture.WMClamp)
    p3d_tex.setWrapV(P3DTexture.WMClamp)
    return Texture(p3d_tex)


def make_red_nav_arrow_texture():
    sz = 128
    im = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    dr.polygon([(64, 14), (108, 108), (64, 86), (20, 108)], fill=(238, 46, 56, 255), outline=(255, 255, 255, 255))
    tex = P3DTexture("red_nav_arrow")
    tex.setup2dTexture(sz, sz, P3DTexture.TUnsignedByte, P3DTexture.FRgba8)
    tex.setRamImageAs(im.transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes(), "RGBA")
    return Texture(tex)


def make_goal_pin_texture():
    sz = 128
    im = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    dr.ellipse([16, 16, 112, 112], fill=(0, 215, 255, 95))
    dr.ellipse([36, 36, 92, 92], fill=(0, 215, 255, 255), outline=(255, 255, 255, 255), width=6)
    tex = P3DTexture("goal_pin_cyan")
    tex.setup2dTexture(sz, sz, P3DTexture.TUnsignedByte, P3DTexture.FRgba8)
    tex.setRamImageAs(im.transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes(), "RGBA")
    return Texture(tex)


hdmap_base_img = build_hd_vector_nav_image()
hdmap_texture  = pil_to_ursina_texture(hdmap_base_img, "hd_vec_nav_tex")
car_arrow_tex  = make_red_nav_arrow_texture()
goal_pin_tex   = make_goal_pin_texture()

MAP_CENTER_X, MAP_CENTER_Y = -0.02, 0.0
MAP_QUAD_SIZE = 0.72

map_panel = Entity(parent=camera.ui, position=(MAP_CENTER_X, MAP_CENTER_Y, 0), enabled=False)
Entity(parent=map_panel, model='quad', position=(0, 0.015, 0.02), scale=(MAP_QUAD_SIZE + 0.04, MAP_QUAD_SIZE + 0.09), color=color.rgba32(12, 16, 23, 254))
map_quad = Entity(parent=map_panel, model='quad', position=(0, -0.015, -0.01), scale=(MAP_QUAD_SIZE, MAP_QUAD_SIZE), texture=hdmap_texture, color=color.white)

Text(parent=map_panel, text="NAVIGASYON & GENIS OTOPARK HARITASI (P1..P8)", position=(-0.355, 0.395, -0.02), scale=0.82, color=color.white)
Text(parent=map_panel, text="Sol Tik: Yol/Cep Sec | [O]: Otoparka Odakla | Tekerlek: Zoom | [M]: Kapat", position=(-0.355, 0.365, -0.02), scale=0.62, color=color.rgb32(155, 180, 210))

map_car_dot  = Entity(parent=map_panel, model='quad', position=(0, -0.015, -0.02), texture=car_arrow_tex, scale=(0.025, 0.025), color=color.white)
map_goal_dot = Entity(parent=map_panel, model='quad', position=(0, -0.015, -0.02), texture=goal_pin_tex, scale=(0.022, 0.022), color=color.white, enabled=False)
map_lot_badge = Text(parent=map_panel, text="ACIK OTOPARK [P1-P8]", position=(0, 0, -0.025), scale=0.66, color=color.yellow)
map_slot_labels = [Text(parent=map_panel, text=s["name"], position=(0, 0, -0.025), scale=0.60, color=color.cyan) for s in parking_lot.slots]


def world_to_uv(wx, wz):
    u = (wx - min_x) / span_x
    v = (wz - min_z) / span_z
    return u, v


def uv_to_fullmap_local(u, v):
    u0 = view_cx - view_span * 0.5
    v0 = view_cy - view_span * 0.5
    nu = (u - u0) / view_span
    nv = (v - v0) / view_span
    lx = (nu - 0.5) * MAP_QUAD_SIZE
    ly = (nv - 0.5) * MAP_QUAD_SIZE - 0.015
    inside = (0.01 <= nu <= 0.99) and (0.01 <= nv <= 0.99)
    return lx, ly, inside


def fullmap_mouse_to_world(mx, my):
    nu = ((mx - MAP_CENTER_X) / MAP_QUAD_SIZE) + 0.5
    nv = (((my - MAP_CENTER_Y) + 0.015) / MAP_QUAD_SIZE) + 0.5
    u = (view_cx - view_span * 0.5) + nu * view_span
    v = (view_cy - view_span * 0.5) + nv * view_span
    wx = min_x + max(0.0, min(1.0, u)) * span_x
    wz = min_z + max(0.0, min(1.0, v)) * span_z
    return wx, wz


def focus_map_on_parking_lot():
    global view_cx, view_cy, view_span
    lu, lv = world_to_uv(*parking_lot.lot_center)
    view_cx = lu
    view_cy = lv
    view_span = 0.28
    sync_fullmap_view()


def sync_fullmap_view():
    global view_cx, view_cy
    half = view_span * 0.5
    view_cx = max(half, min(1.0 - half, view_cx))
    view_cy = max(half, min(1.0 - half, view_cy))
    map_quad.texture_scale = (view_span, view_span)
    map_quad.texture_offset = (view_cx - half, view_cy - half)

    lu, lv = world_to_uv(*parking_lot.lot_center)
    llx, lly, lok = uv_to_fullmap_local(lu, lv)
    map_lot_badge.position = (llx - 0.065, lly + 0.065, -0.025)
    map_lot_badge.enabled = lok

    for idx, s in enumerate(parking_lot.slots):
        su, sv = world_to_uv(*s["slot_pos"])
        slx, sly, sok = uv_to_fullmap_local(su, sv)
        lbl = map_slot_labels[idx]
        lbl.position = (slx - 0.014, sly + 0.010, -0.025)
        lbl.enabled = sok and (view_span <= 0.55)

    n_act = len(active_waypoints)
    for idx, md in enumerate(map_route_dots):
        if idx < n_act:
            wu, wv = world_to_uv(*active_waypoints[idx])
            lx, ly, ok = uv_to_fullmap_local(wu, wv)
            md.position = (lx, ly, -0.015)
            md.enabled = ok
        else:
            md.enabled = False

    if last_goal_world is not None and n_act > 0:
        gu, gv = world_to_uv(*last_goal_world)
        gx, gy, g_ok = uv_to_fullmap_local(gu, gv)
        map_goal_dot.position = (gx, gy, -0.02)
        map_goal_dot.enabled = g_ok
    else:
        map_goal_dot.enabled = False


MINI_POS = (-0.65, 0.065)
MINI_SIZE = 0.20
MINI_UV_SPAN = 0.22
MINI_TEX_PX = 512
mini_refresh_acc = 0.0

Entity(parent=camera.ui, model='quad', position=(MINI_POS[0], MINI_POS[1], 0.03),
       scale=(MINI_SIZE + 0.012, MINI_SIZE + 0.012), color=color.rgb32(12, 16, 23))

mini_p3d_tex = P3DTexture("live_mini_nav_tex")
mini_p3d_tex.setup2dTexture(MINI_TEX_PX, MINI_TEX_PX, P3DTexture.TUnsignedByte, P3DTexture.FRgba8)
mini_p3d_tex.setMagfilter(P3DTexture.FTLinear)
mini_p3d_tex.setMinfilter(P3DTexture.FTLinear)
mini_p3d_tex.setWrapU(P3DTexture.WMClamp)
mini_p3d_tex.setWrapV(P3DTexture.WMClamp)
mini_live_tex = Texture(mini_p3d_tex)

mini_quad = Entity(parent=camera.ui, model='quad', position=(MINI_POS[0], MINI_POS[1], 0.01),
                   scale=(MINI_SIZE, MINI_SIZE), texture=mini_live_tex, color=color.white)

mini_car_icon = Entity(parent=camera.ui, model='quad', position=(MINI_POS[0], MINI_POS[1], -0.012),
                       texture=car_arrow_tex, scale=(0.019, 0.019), color=color.white)
Text(text="NAV HD", position=(MINI_POS[0] - 0.095, MINI_POS[1] + 0.120), scale=0.58, color=color.rgb32(0, 215, 255))


def render_mini_nav_frame(car_wx, car_wz):
    cu, cv = world_to_uv(car_wx, car_wz)
    half_m = MINI_UV_SPAN * 0.5
    mu0 = max(0.0, min(1.0 - MINI_UV_SPAN, cu - half_m))
    mv0 = max(0.0, min(1.0 - MINI_UV_SPAN, cv - half_m))
    mu1 = mu0 + MINI_UV_SPAN
    mv1 = mv0 + MINI_UV_SPAN

    px0 = int(round(mu0 * (BASE_MAP_RES - 1)))
    px1 = max(px0 + 8, int(round(mu1 * (BASE_MAP_RES - 1))))
    py0 = int(round((1.0 - mv1) * (BASE_MAP_RES - 1)))
    py1 = max(py0 + 8, int(round((1.0 - mv0) * (BASE_MAP_RES - 1))))

    cropped = hdmap_base_img.crop((px0, py0, px1, py1)).resize((MINI_TEX_PX, MINI_TEX_PX), resample=Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(cropped)

    def world_to_mini_px_f(wx, wz):
        u, v = world_to_uv(wx, wz)
        nx = (u - mu0) / MINI_UV_SPAN
        ny = 1.0 - ((v - mv0) / MINI_UV_SPAN)
        return nx * (MINI_TEX_PX - 1), ny * (MINI_TEX_PX - 1)

    if len(active_waypoints) >= 2:
        pts_f = [world_to_mini_px_f(wx, wz) for wx, wz in active_waypoints]
        line_w = max(7, int(round(MINI_TEX_PX * 0.018)))
        draw.line(pts_f, fill=(0, 155, 220, 255), width=line_w + 2, joint="curve")
        draw.line(pts_f, fill=(0, 225, 255, 255), width=max(4, line_w - 1), joint="curve")
        r_c = line_w * 0.5
        for x_p, y_p in pts_f:
            draw.ellipse([x_p - r_c, y_p - r_c, x_p + r_c, y_p + r_c], fill=(0, 225, 255, 255))

    if last_goal_world is not None and len(active_waypoints) > 0:
        gx_p, gy_p = world_to_mini_px_f(*last_goal_world)
        r_g = max(8.0, MINI_TEX_PX * 0.022)
        draw.ellipse([gx_p - r_g, gy_p - r_g, gx_p + r_g, gy_p + r_g],
                     fill=(0, 225, 255, 255), outline=(255, 255, 255, 255), width=2)

    mini_p3d_tex.setRamImageAs(cropped.transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes(), "RGBA")

    c_nx = (cu - mu0) / MINI_UV_SPAN
    c_ny = (cv - mv0) / MINI_UV_SPAN
    mini_car_icon.x = MINI_POS[0] + (max(0.05, min(0.95, c_nx)) - 0.5) * MINI_SIZE
    mini_car_icon.y = MINI_POS[1] + (max(0.05, min(0.95, c_ny)) - 0.5) * MINI_SIZE


def hide_mpc_visuals():
    for d in mpc_visual_dots:
        d.enabled = False


def update_mpc_visuals(traj, gear_sign):
    col = color.rgb32(45, 245, 130) if gear_sign > 0 else color.rgb32(255, 110, 45)
    for idx, d in enumerate(mpc_visual_dots):
        if idx < len(traj):
            px, pz, pyaw = traj[idx]
            d.position = (px, 0.14, pz)
            d.rotation_y = pyaw
            d.color = col
            d.enabled = True
        else:
            d.enabled = False


def clear_active_route():
    global active_waypoints, park_curve_waypoints, last_goal_world
    active_waypoints.clear()
    park_curve_waypoints.clear()
    hide_mpc_visuals()
    last_goal_world = None
    for m in neon_markers:
        destroy(m)
    neon_markers.clear()
    for md in map_route_dots:
        destroy(md)
    map_route_dots.clear()
    map_goal_dot.enabled = False


def prune_passed_waypoints(cx, cz, cyaw, pop_dist=4.5, behind_dist=14.0):
    global active_waypoints
    if len(active_waypoints) <= 1:
        return
    rad = math.radians(cyaw)
    fx, fz = math.sin(rad), math.cos(rad)
    while len(active_waypoints) > 1:
        wx, wz = active_waypoints[0]
        dx, dz = wx - cx, wz - cz
        dist = math.hypot(dx, dz)
        dot_fwd = dx * fx + dz * fz
        if dist < pop_dist or (dist < behind_dist and dot_fwd < 0.0):
            active_waypoints.pop(0)
        else:
            break


def densify_path(pts, step_m=2.0):
    if len(pts) < 2:
        return list(pts)
    dense = [pts[0]]
    for i in range(len(pts) - 1):
        x0, z0 = pts[i]
        x1, z1 = pts[i + 1]
        seg_l = math.hypot(x1 - x0, z1 - z0)
        n_sub = max(1, int(math.ceil(seg_l / step_m)))
        for k in range(1, n_sub + 1):
            t = k / float(n_sub)
            dense.append((x0 + (x1 - x0) * t, z0 + (z1 - z0) * t))
    return dense


def rebuild_neon_waypoints():
    for m in neon_markers:
        destroy(m)
    neon_markers.clear()
    for md in map_route_dots:
        destroy(md)
    map_route_dots.clear()

    for idx, (wx, wz) in enumerate(active_waypoints):
        is_final = (idx == len(active_waypoints) - 1)
        col = color.rgb32(255, 65, 165) if is_final else color.rgb32(0, 220, 255)
        sc  = (0.32, 1.35, 0.32) if is_final else (0.24, 0.04, 0.24)
        pos_y = 0.68 if is_final else 0.08
        m = Entity(model='cube', position=(wx, pos_y, wz), scale=sc, color=col)
        neon_markers.append(m)

        md = Entity(parent=map_panel, model='quad', scale=(0.0055, 0.0055), color=color.rgb32(0, 230, 255))
        map_route_dots.append(md)

    sync_fullmap_view()
    render_mini_nav_frame(car_root.x, car_root.z)


cv_panel = Entity(parent=camera.ui, model='quad', position=(-0.64, 0.34), scale=(0.38, 0.26), color=color.rgba32(10, 14, 22, 225))
Text(text="AI VISION - GPU PIXEL CV", position=(-0.81, 0.455), scale=0.78, color=color.rgb32(0, 255, 150))
cv_info_txt = Text(text="Piksel Kume: R=0 | B=0\nDurum: TARANIYOR...", position=(-0.81, 0.415), scale=0.66, color=color.white, line_height=1.2)
ai_bbox_frame = Entity(model='cube', scale=(1.35, 1.35, 0.22), color=color.rgba32(0, 255, 120, 110), enabled=False)
ai_bbox_label = Text(text="", position=(-0.81, 0.26), scale=0.70, color=color.rgb32(0, 255, 150))

radar_bg = Entity(parent=camera.ui, model='quad', position=(-0.65, -0.27), scale=(0.34, 0.34), color=color.rgba32(8, 16, 20, 230))
Text(text="360 LiDAR RADAR & SLAM", position=(-0.80, -0.075), scale=0.74, color=color.cyan)
Entity(parent=camera.ui, model='quad', position=(-0.65, -0.27), scale=(0.012, 0.022), color=color.rgb32(252, 100, 185))
radar_blips = [Entity(parent=camera.ui, model='quad', position=(-0.65, -0.27), scale=(0.006, 0.006), color=color.rgb32(0, 255, 130)) for _ in range(lidar_engine.num_rays)]

hud_bg = Entity(parent=camera.ui, model='quad', position=(0.64, 0.01), scale=(0.46, 0.92), color=color.rgba32(12, 16, 24, 228))
Text(text="STM32F407 3D HD-MAP HIL", position=(0.43, 0.44), scale=0.98, color=color.rgb32(252, 120, 190))
hud_body = Text(text="Baslatiliyor...", position=(0.43, 0.39), scale=0.71, color=color.white, line_height=1.12)
banner_txt = Text(text="", position=(-0.38, 0.43), scale=1.15, color=color.orange)

Text(text="PA4 GAZ DAC:", position=(0.43, -0.10), scale=0.68, color=color.yellow)
Entity(parent=camera.ui, model='quad', position=(0.64, -0.125), scale=(0.40, 0.020), color=color.dark_gray)
bar_dac_fill = Entity(parent=camera.ui, model='quad', position=(0.44, -0.125), origin=(-0.5, 0), scale=(0.01, 0.020), color=color.yellow)

Text(text="M1 FREN STEP (0..4800):", position=(0.43, -0.16), scale=0.68, color=color.orange)
Entity(parent=camera.ui, model='quad', position=(0.64, -0.185), scale=(0.40, 0.020), color=color.dark_gray)
bar_brk_fill = Entity(parent=camera.ui, model='quad', position=(0.44, -0.185), origin=(-0.5, 0), scale=(0.01, 0.020), color=color.orange)

Text(text="M2 DIREKSIYON (-6400..+6400):", position=(0.43, -0.22), scale=0.68, color=color.cyan)
Entity(parent=camera.ui, model='quad', position=(0.64, -0.245), scale=(0.40, 0.020), color=color.dark_gray)
bar_str_mark = Entity(parent=camera.ui, model='quad', position=(0.64, -0.245), scale=(0.014, 0.028), color=color.cyan)

Text(text="CANLI OSILOSKOP (PA4 DAC & M2 STEP):", position=(0.43, -0.28), scale=0.66, color=color.rgb32(160, 210, 255))
Entity(parent=camera.ui, model='quad', position=(0.64, -0.37), scale=(0.40, 0.13), color=color.rgb32(6, 10, 16))
SCOPE_PTS = 48
scope_dac_dots = [Entity(parent=camera.ui, model='quad', position=(0.445 + (i/47.0)*0.39, -0.37), scale=(0.008, 0.008), color=color.yellow) for i in range(SCOPE_PTS)]
scope_str_dots = [Entity(parent=camera.ui, model='quad', position=(0.445 + (i/47.0)*0.39, -0.37), scale=(0.008, 0.008), color=color.cyan) for i in range(SCOPE_PTS)]
dac_hist, str_hist = [0.0]*SCOPE_PTS, [0.0]*SCOPE_PTS

car_speed_kmh      = 0.0
wheelbase_m        = 2.7
veh_width_m        = 2.12
front_overhang_m   = 0.90
rear_overhang_m    = 0.75
left_sig = right_sig = False
cam_mode = 0
night_mode = False
autopilot_active = False
manual_gps_cut = False
current_pitch_deg = 0.0
blink_acc = banner_timer = horn_timer = 0.0

auto_state         = "LANE_FOLLOW"
target_yaw         = init_yaw
turn_dir_sign      = 0
turn_cooldown_t    = 0.0
recover_timer      = 0.0
stop_sign_timer    = 0.0
stuck_timer        = 0.0
consecutive_stucks = 0
last_stuck_time    = 0.0
cruise_speed_limit = 28.0
active_sign_label  = "YOK (28 km/s)"
forced_turn_dir    = 0
nav_status         = "MANUEL KONTROL"
last_goal_world    = None
active_light_info  = "YESIL"
mpc_prev_gear      = 1
mpc_gear_hold_t    = 0.0
mpc_stall_t        = 0.0
locked_uturn_yaw   = init_yaw
locked_uturn_pt    = (sx0, sz0)

target_park_slot         = None
parked_slot              = None
pending_next_slot        = None
pending_free_route       = None
pending_park_after_uturn = False
park_exit_timer          = 0.0
park_ldd_target          = (sx0, sz0)
park_metrics_str         = "P1..P8 HAZIR"


def angle_diff_deg(t, c):
    return (t - c + 180.0) % 360.0 - 180.0


def get_rear_axle_pos(cx, cz, cyaw):
    rad = math.radians(cyaw)
    half_wb = wheelbase_m * 0.5
    return cx - math.sin(rad) * half_wb, cz - math.cos(rad) * half_wb


def compute_perpendicular_park_geometry(slot):
    r_turn = wheelbase_m / math.tan(math.radians(34.0))
    ldd = r_turn
    left_swing = math.sqrt((r_turn + veh_width_m * 0.5) ** 2 + (wheelbase_m + front_overhang_m) ** 2) - r_turn
    left_clearance = max(0.50, (parking_lot.corridor_width * 0.5) - left_swing)

    fx, fz = slot["fwd_vec"]
    sx, sz = slot["slot_pos"]
    px_rad = math.radians(slot["park_yaw"])
    out_x, out_z = math.sin(px_rad), math.cos(px_rad)

    arc_tangent_x = sx + out_x * (r_turn + 3.2)
    arc_tangent_z = sz + out_z * (r_turn + 3.2)
    ldd_pt = (arc_tangent_x + fx * ldd, arc_tangent_z + fz * ldd)
    return ldd, left_clearance, ldd_pt


def build_precision_reverse_park_path(slot):
    r_turn = wheelbase_m / math.tan(math.radians(34.0))
    sx, sz = slot["slot_pos"]
    px_rad = math.radians(slot["park_yaw"])
    out_x, out_z = math.sin(px_rad), math.cos(px_rad)
    in_x, in_z = -out_x, -out_z
    fx, fz = slot["fwd_vec"]

    arc_end_x = sx + out_x * 3.2
    arc_end_z = sz + out_z * 3.2
    arc_center_x = arc_end_x + fx * r_turn
    arc_center_z = arc_end_z + fz * r_turn

    pts = []
    n_arc = 10
    for i in range(n_arc + 1):
        theta = (math.pi * 0.5) * (i / float(n_arc))
        px = arc_center_x + out_x * (r_turn * math.sin(theta)) - fx * (r_turn * math.cos(theta))
        pz = arc_center_z + out_z * (r_turn * math.sin(theta)) - fz * (r_turn * math.cos(theta))
        pts.append((px, pz))

    n_line = 6
    for j in range(1, n_line + 1):
        d = (3.45 * j) / float(n_line)
        pts.append((arc_end_x + in_x * d, arc_end_z + in_z * d))

    return pts


def precision_track_trajectory(cx, cz, cyaw, traj_pts, reverse=False):
    if not traj_pts:
        return 0, True, 0.0

    ref_x, ref_z = get_rear_axle_pos(cx, cz, cyaw) if reverse else (cx, cz)
    fx, fz = math.sin(math.radians(cyaw)), math.cos(math.radians(cyaw))
    move_fx, move_fz = (-fx, -fz) if reverse else (fx, fz)

    while len(traj_pts) > 1:
        tx, tz = traj_pts[0]
        dx, dz = tx - ref_x, tz - ref_z
        dist = math.hypot(dx, dz)
        dot_m = dx * move_fx + dz * move_fz
        if dist < 1.1 or (dist < 2.8 and dot_m < 0.0):
            traj_pts.pop(0)
        else:
            break

    goal_x, goal_z = traj_pts[-1]
    dist_goal = math.hypot(goal_x - ref_x, goal_z - ref_z)
    if dist_goal < 0.45:
        return 0, True, dist_goal

    look_idx = min(len(traj_pts) - 1, 1 if reverse else 2)
    lx, lz = traj_pts[look_idx]
    ldx, ldz = lx - ref_x, lz - ref_z
    ld = max(0.45, math.hypot(ldx, ldz))

    if reverse:
        desired_body_yaw = math.degrees(math.atan2(-ldx, -ldz)) % 360.0
        yaw_err = angle_diff_deg(desired_body_yaw, cyaw)
        alpha = math.radians(yaw_err)
        delta_rad = math.atan2(-2.0 * wheelbase_m * math.sin(alpha), ld)
    else:
        desired_body_yaw = math.degrees(math.atan2(ldx, ldz)) % 360.0
        yaw_err = angle_diff_deg(desired_body_yaw, cyaw)
        alpha = math.radians(yaw_err)
        delta_rad = math.atan2(2.0 * wheelbase_m * math.sin(alpha), ld)

    steer_deg = max(-34.0, min(34.0, math.degrees(delta_rad)))
    steer_steps = int((steer_deg / 34.0) * STEER_LIMIT_STEPS)
    return steer_steps, False, dist_goal


def compute_initial_uturn_target(cx, cz, wps):
    if not wps:
        return None, None
    far_i = min(len(wps) - 1, 3)
    p_base = wps[0]
    p_far = wps[far_i]
    dx = p_far[0] - p_base[0]
    dz = p_far[1] - p_base[1]
    if math.hypot(dx, dz) < 1.0:
        dx = wps[-1][0] - cx
        dz = wps[-1][1] - cz
    yaw = math.degrees(math.atan2(dx, dz)) % 360.0
    return yaw, p_far


def is_pose_collision_free(px, pz, margin_m=0.25):
    for mx0, mx1, mz0, mz1, _ in barriers:
        if (mx0 - 1.65) < px < (mx1 + 1.65) and (mz0 - 1.65) < pz < (mz1 + 1.65):
            return False, 99.0
    sx, sz, r_inf = city_map.snap_to_road(px, pz)
    road_half = ((r_inf if isinstance(r_inf, (int, float)) and r_inf > 1.0 else 7.5) * 0.5)
    lat_err = math.hypot(px - sx, pz - sz)
    if lat_err > (road_half + 0.65 - margin_m):
        return False, lat_err
    return True, lat_err


def mpc_rollout_uturn(cx, cz, cyaw, goal_yaw, ref_pt, prev_gear, gear_hold_t, stall_t, f_cone, r_dist):
    steer_candidates = [-34.0, -25.0, -15.0, 0.0, 15.0, 25.0, 34.0]
    gear_candidates = [1, -1]
    horizon_steps = 6
    dt_step = 0.22
    sim_speed_fwd = 4.6
    sim_speed_rev = 4.2

    curr_err = abs(angle_diff_deg(goal_yaw, cyaw))
    err_signed = angle_diff_deg(goal_yaw, cyaw)
    best_score = -1e12
    best_action = None
    best_traj = []

    for gear in gear_candidates:
        if gear > 0 and f_cone < 2.2:
            continue
        if gear < 0 and r_dist < 2.2:
            continue

        v_sim = (sim_speed_fwd if gear > 0 else -sim_speed_rev)
        for steer_deg in steer_candidates:
            if abs(steer_deg) < 5.0 and curr_err > 40.0:
                continue

            x, z, yaw = cx, cz, cyaw
            tan_d = math.tan(math.radians(steer_deg))
            traj = []
            valid_steps = 0
            max_lat_ratio = 0.0

            for _ in range(horizon_steps):
                yaw_rate = (v_sim / wheelbase_m) * tan_d
                yaw = (yaw + math.degrees(yaw_rate) * dt_step) % 360.0
                ry = math.radians(yaw)
                x += math.sin(ry) * v_sim * dt_step
                z += math.cos(ry) * v_sim * dt_step

                ok, lat_err = is_pose_collision_free(x, z, margin_m=0.20)
                if not ok:
                    break
                valid_steps += 1
                _, _, r_inf = city_map.snap_to_road(x, z)
                r_half = ((r_inf if isinstance(r_inf, (int, float)) and r_inf > 1.0 else 7.5) * 0.5)
                max_lat_ratio = max(max_lat_ratio, lat_err / max(1.5, r_half))
                traj.append((x, z, yaw))

            if valid_steps < 2:
                continue

            end_err = abs(angle_diff_deg(goal_yaw, yaw))
            yaw_improvement = curr_err - end_err
            dist_to_ref = math.hypot(x - ref_pt[0], z - ref_pt[1]) if ref_pt is not None else 0.0
            steer_mag = abs(steer_deg) / 34.0

            score = (yaw_improvement * 15.0) + (valid_steps * 5.5) - (end_err * 1.2) - (max_lat_ratio * 16.0) - (dist_to_ref * 0.25) + (steer_mag * 10.0)

            if gear == prev_gear and stall_t < 0.45:
                score += 16.0
            elif gear != prev_gear and stall_t >= 0.45:
                score += 35.0
            elif gear_hold_t < 0.55 and stall_t < 0.45:
                score -= 22.0

            if score > best_score:
                best_score = score
                best_action = (steer_deg, gear, end_err)
                best_traj = traj

    if best_action is None:
        forced_gear = -prev_gear if stall_t >= 0.35 else (-1 if f_cone < r_dist else 1)
        fb_steer = (34.0 if err_signed >= 0 else -34.0) if forced_gear > 0 else (-34.0 if err_signed >= 0 else 34.0)
        fb_traj = []
        fx, fz, fy = cx, cz, cyaw
        v_fb = 4.2 if forced_gear > 0 else -3.8
        for _ in range(5):
            fy = (fy + math.degrees((v_fb / wheelbase_m) * math.tan(math.radians(fb_steer))) * 0.2) % 360.0
            fx += math.sin(math.radians(fy)) * v_fb * 0.2
            fz += math.cos(math.radians(fy)) * v_fb * 0.2
            fb_traj.append((fx, fz, fy))
        return fb_steer, forced_gear, fb_traj, curr_err

    return best_action[0], best_action[1], best_traj, best_action[2]


def plan_to_parking_slot(slot):
    global active_waypoints, park_curve_waypoints, target_park_slot, last_goal_world, auto_state, autopilot_active
    global park_ldd_target, park_metrics_str, locked_uturn_yaw, locked_uturn_pt
    global mpc_prev_gear, mpc_gear_hold_t, mpc_stall_t, pending_park_after_uturn

    ldd_m, left_clr, ldd_pt = compute_perpendicular_park_geometry(slot)
    park_ldd_target = ldd_pt
    park_metrics_str = f"{slot['name']} | LDD:{ldd_m:.2f}m | Pay:{left_clr:.2f}m"

    gx, gz = parking_lot.gate_pos
    clear_active_route()
    target_park_slot = slot
    pending_park_after_uturn = False

    dist_to_gate = math.hypot(gx - car_root.x, gz - car_root.z)
    if dist_to_gate > 8.0:
        wps = planner.plan(car_root.x, car_root.z, gx, gz)
        road_pts = list(wps) if wps else [(gx, gz)]
    else:
        road_pts = [(gx, gz)]

    lot_spine = densify_path([
        road_pts[-1],
        parking_lot.gate_inner,
        ldd_pt
    ], step_m=2.0)

    active_waypoints = road_pts[:-1] + lot_spine
    park_curve_waypoints = build_precision_reverse_park_path(slot)
    last_goal_world = slot["slot_pos"]

    u_yaw, u_pt = compute_initial_uturn_target(car_root.x, car_root.z, active_waypoints)
    if dist_to_gate > 12.0 and u_yaw is not None and abs(angle_diff_deg(u_yaw, car_root.rotation_y)) > 95.0:
        auto_state = "MPC_UTURN"
        pending_park_after_uturn = True
        locked_uturn_yaw = u_yaw
        locked_uturn_pt = u_pt
        mpc_prev_gear = 1
        mpc_gear_hold_t = 0.0
        mpc_stall_t = 0.0
    else:
        auto_state = "PARK_APPROACH"
        hide_mpc_visuals()

    autopilot_active = True
    rebuild_neon_waypoints()


def issue_parking_command(slot_idx=None, free_route=None):
    global pending_next_slot, pending_free_route, auto_state, park_exit_timer, autopilot_active
    global banner_txt, banner_timer, target_park_slot, active_waypoints, last_goal_world, pending_park_after_uturn

    chosen_slot = parking_lot.highlight_slot(slot_idx if slot_idx is not None else parking_lot.selected_idx)

    if auto_state == "PARKED" and parked_slot is not None:
        if free_route is not None:
            pending_free_route = free_route
            pending_next_slot = None
        else:
            pending_next_slot = chosen_slot
            pending_free_route = None
        auto_state = "PARK_EXIT"
        park_exit_timer = 3.8
        autopilot_active = True
        banner_txt.text = f"{parked_slot['name']} CIKIS -> {chosen_slot['name'] if free_route is None else 'YENI ROTA'}"
        banner_txt.color = color.cyan
        banner_timer = 2.2
        return

    if auto_state in ("PARK_APPROACH", "PARK_ALIGN_LDD", "PARK_REVERSE_PRECISION", "PARK_EXIT") and parked_slot is None:
        if free_route is not None:
            target_park_slot = None
            pending_park_after_uturn = False
            clear_active_route()
            active_waypoints = list(free_route)
            last_goal_world = free_route[-1] if free_route else None
            auto_state = "LANE_FOLLOW"
            rebuild_neon_waypoints()
            return

    plan_to_parking_slot(chosen_slot)
    banner_txt.text = f"HASSAS DIK PARK: {chosen_slot['name']}"
    banner_txt.color = color.cyan
    banner_timer = 2.0


def evaluate_traffic_light_stop(cx, cz, cyaw):
    rad = math.radians(cyaw)
    fx, fz = math.sin(rad), math.cos(rad)
    best_dist = None
    best_state = "GREEN"
    for tl in traffic_lights:
        dx = tl.x - cx
        dz = tl.z - cz
        dist = math.hypot(dx, dz)
        if 3.2 < dist < 26.0:
            align = (dx * fx + dz * fz) / dist
            if align > 0.72:
                st = tl.state_for_heading(cyaw)
                if st in ("RED", "YELLOW"):
                    stop_gap = max(0.0, dist - 5.2)
                    if best_dist is None or stop_gap < best_dist:
                        best_dist = stop_gap
                        best_state = st
    return best_dist, best_state


def toggle_map_overlay():
    global map_overlay_open
    map_overlay_open = not map_overlay_open
    map_panel.enabled = map_overlay_open
    if map_overlay_open:
        sync_fullmap_view()


def toggle_night():
    global night_mode
    night_mode = not night_mode
    headlight_beam_l.enabled = night_mode
    headlight_beam_r.enabled = night_mode
    sky_ent.color = color.rgb32(6, 10, 18) if night_mode else color.rgb32(34, 52, 78)
    amb_light.color = color.rgba32(45, 55, 78, 255) if night_mode else color.rgba32(155, 165, 185, 255)


def toggle_autopilot():
    global autopilot_active, auto_state, consecutive_stucks, banner_timer, pending_park_after_uturn
    autopilot_active = not autopilot_active
    auto_state = "LANE_FOLLOW"
    pending_park_after_uturn = False
    hide_mpc_visuals()
    consecutive_stucks = 0
    banner_txt.text = "OTONOM STABIL HIL: AKTIF" if autopilot_active else "MANUEL SURUS"
    banner_txt.color = color.rgb32(0, 235, 120) if autopilot_active else color.white
    banner_timer = 1.8


def reset_car():
    global car_speed_kmh, auto_state, consecutive_stucks, target_park_slot, parked_slot
    global pending_next_slot, pending_free_route, park_metrics_str, pending_park_after_uturn
    car_root.position = (sx0, 0.0, sz0)
    car_root.rotation = (0, init_yaw, 0)
    car_speed_kmh = 0.0
    auto_state = "LANE_FOLLOW"
    target_park_slot = None
    parked_slot = None
    pending_next_slot = None
    pending_free_route = None
    pending_park_after_uturn = False
    park_metrics_str = "P1..P8 HAZIR"
    consecutive_stucks = 0
    clear_active_route()
    if hasattr(planner, "blocked_nodes"):
        planner.blocked_nodes.clear()
    if hasattr(planner, "blocked_edges"):
        planner.blocked_edges.clear()
    rebuild_neon_waypoints()
    ekf_filter.reset(sx0, sz0, init_yaw)


def input(key):
    global left_sig, right_sig, cam_mode, horn_timer, lidar_visible, active_waypoints, autopilot_active
    global last_goal_world, banner_timer, manual_gps_cut, view_span, view_cx, view_cy, pan_dragging, pan_last_mouse
    global auto_state, consecutive_stucks, stuck_timer, mpc_prev_gear, mpc_gear_hold_t, mpc_stall_t
    global locked_uturn_yaw, locked_uturn_pt, target_park_slot, parked_slot, pending_next_slot, pending_free_route, park_exit_timer, pending_park_after_uturn

    if map_overlay_open:
        if key == 'o':
            focus_map_on_parking_lot()
            return
        elif key == 'scroll up':
            view_span = max(0.12, view_span * 0.80)
            sync_fullmap_view()
            return
        elif key == 'scroll down':
            view_span = min(1.0, view_span / 0.80)
            sync_fullmap_view()
            return
        elif key == 'right mouse down':
            pan_dragging = True
            pan_last_mouse = (mouse.x, mouse.y)
            return
        elif key == 'right mouse up':
            pan_dragging = False
            return
        elif key == 'left mouse down':
            if abs(mouse.x - MAP_CENTER_X) <= (MAP_QUAD_SIZE * 0.5) and abs((mouse.y - MAP_CENTER_Y) + 0.015) <= (MAP_QUAD_SIZE * 0.5):
                if hasattr(planner, "blocked_nodes"):
                    planner.blocked_nodes.clear()
                if hasattr(planner, "blocked_edges"):
                    planner.blocked_edges.clear()
                consecutive_stucks = 0
                stuck_timer = 0.0
                raw_wx, raw_wz = fullmap_mouse_to_world(mouse.x, mouse.y)

                clicked_slot = None
                best_s_dist = 999.0
                for s in parking_lot.slots:
                    d_s = math.hypot(raw_wx - s["slot_pos"][0], raw_wz - s["slot_pos"][1])
                    if d_s < 8.5 and d_s < best_s_dist:
                        best_s_dist = d_s
                        clicked_slot = s

                if clicked_slot is None and math.hypot(raw_wx - parking_lot.lot_center[0], raw_wz - parking_lot.lot_center[1]) < 24.0:
                    clicked_slot = parking_lot.slots[parking_lot.selected_idx]

                toggle_map_overlay()

                if clicked_slot is not None:
                    issue_parking_command(slot_idx=parking_lot.slots.index(clicked_slot))
                    return

                wx, wz, _ = city_map.snap_to_road(raw_wx, raw_wz)
                new_wps = planner.plan(car_root.x, car_root.z, wx, wz)
                wps_list = list(new_wps) if new_wps else []

                if auto_state == "PARKED" and parked_slot is not None:
                    issue_parking_command(free_route=wps_list)
                    banner_txt.text = f"{parked_slot['name']} CIKIS -> YENI ROTA"
                    banner_txt.color = color.cyan
                    banner_timer = 2.0
                    return

                target_park_slot = None
                pending_park_after_uturn = False
                clear_active_route()
                last_goal_world = (wx, wz)
                active_waypoints = wps_list

                u_yaw, u_pt = compute_initial_uturn_target(car_root.x, car_root.z, active_waypoints)
                if u_yaw is not None and abs(angle_diff_deg(u_yaw, car_root.rotation_y)) > 95.0:
                    auto_state = "MPC_UTURN"
                    locked_uturn_yaw = u_yaw
                    locked_uturn_pt = u_pt
                    mpc_prev_gear = 1
                    mpc_gear_hold_t = 0.0
                    mpc_stall_t = 0.0
                    mode_msg = "MPC KINEMATIK U-DONUS"
                else:
                    auto_state = "LANE_FOLLOW"
                    hide_mpc_visuals()
                    mode_msg = "DIREKT A* TAKIP"

                rebuild_neon_waypoints()
                autopilot_active = True
                banner_txt.text = f"ROTA ({mode_msg})"
                banner_txt.color = color.cyan
                banner_timer = 2.0
                return

    if key == 'm':
        toggle_map_overlay()
    elif key == 'o':
        if not map_overlay_open:
            toggle_map_overlay()
        focus_map_on_parking_lot()
    elif key == 'p':
        next_i = (parking_lot.selected_idx + 1) % len(parking_lot.slots)
        issue_parking_command(slot_idx=next_i)
    elif key == 'u':
        if auto_state == "PARKED" and parked_slot is not None:
            pending_next_slot = None
            pending_free_route = []
            auto_state = "PARK_EXIT"
            park_exit_timer = 3.8
            autopilot_active = True
            banner_txt.text = f"{parked_slot['name']} PARKTAN CIKILIYOR"
            banner_txt.color = color.yellow
            banner_timer = 2.0
    elif key in ('1','2','3','4','5','6','7','8'):
        slot_num = int(key) - 1
        if 0 <= slot_num < len(parking_lot.slots):
            issue_parking_command(slot_idx=slot_num)
    elif key == 'g':
        manual_gps_cut = not manual_gps_cut
        banner_txt.text = "MANUEL GPS KESINTISI (EKF MODU)" if manual_gps_cut else "GPS OTOMATIK MODU"
        banner_txt.color = color.orange if manual_gps_cut else color.cyan
        banner_timer = 2.2
    elif key == 'f1':
        fault_state['lidar_noise'] = not fault_state['lidar_noise']
    elif key == 'f2':
        fault_state['brake_fade'] = not fault_state['brake_fade']
    elif key == 'f3':
        fault_state['hw_estop'] = not fault_state['hw_estop']
    elif key == '9':
        hw_state['gear'] = 35
    elif key == '0':
        hw_state['gear'] = 45
    elif key == 'q':
        left_sig = not left_sig
        if left_sig: right_sig = False
    elif key == 'e':
        right_sig = not right_sig
        if right_sig: left_sig = False
    elif key == 'c':
        hw_state['steer_target'] = 0
    elif key == 'v':
        cam_mode = (cam_mode + 1) % 3
    elif key == 'l':
        lidar_visible = not lidar_visible
    elif key == 't':
        toggle_autopilot()
    elif key == 'n':
        toggle_night()
    elif key == 'h':
        horn_timer = 0.8
    elif key == 'r':
        reset_car()


def update():
    global car_speed_kmh, blink_acc, banner_timer, horn_timer, current_pitch_deg
    global auto_state, target_yaw, turn_dir_sign, turn_cooldown_t, recover_timer, stop_sign_timer, stuck_timer
    global consecutive_stucks, last_stuck_time, nav_status, left_sig, right_sig, forced_turn_dir, autopilot_active
    global active_sign_label, cruise_speed_limit, active_waypoints, park_curve_waypoints, pan_last_mouse, last_goal_world, view_cx, view_cy
    global mini_refresh_acc, active_light_info, mpc_prev_gear, mpc_gear_hold_t, mpc_stall_t
    global target_park_slot, parked_slot, pending_next_slot, pending_free_route, park_exit_timer, pending_park_after_uturn

    dt = min(time.dt, 0.05)
    blink_acc += dt
    mini_refresh_acc += dt
    if banner_timer > 0:
        banner_timer -= dt
        if banner_timer <= 0: banner_txt.text = ""
    if horn_timer > 0: horn_timer -= dt
    if turn_cooldown_t > 0: turn_cooldown_t -= dt

    if map_overlay_open and pan_dragging:
        du = -(mouse.x - pan_last_mouse[0]) * (view_span / MAP_QUAD_SIZE)
        dv = -(mouse.y - pan_last_mouse[1]) * (view_span / MAP_QUAD_SIZE)
        view_cx += du
        view_cy += dv
        pan_last_mouse = (mouse.x, mouse.y)
        sync_fullmap_view()

    for tl in traffic_lights:
        tl.update(dt)

    for s in traffic_signs:
        if s.cooldown > 0: s.cooldown -= dt

    if twin_telemetry["remote_auto_toggle"]:
        twin_telemetry["remote_auto_toggle"] = False
        toggle_autopilot()

    pad_act, pad_str, pad_rt, pad_lt, pad_brk, pad_jp = f710.poll()
    if 0x4000 in pad_jp: globals()['lidar_visible'] = not lidar_visible
    if 0x8000 in pad_jp: toggle_autopilot()
    if 0x0100 in pad_jp: left_sig = not left_sig; right_sig = False
    if 0x0200 in pad_jp: right_sig = not right_sig; left_sig = False
    if 0x0020 in pad_jp: reset_car()
    if 0x0010 in pad_jp: globals()['cam_mode'] = (cam_mode + 1) % 3
    if 0x0040 in pad_jp: horn_timer = 0.8
    if 0x0080 in pad_jp: toggle_night()

    if autopilot_active and (abs(pad_str) > 0.35 or pad_brk):
        autopilot_active = False
        banner_txt.text = "F710 MUDAHALESI -> MANUEL"
        banner_txt.color = color.yellow
        banner_timer = 1.6

    ranges = lidar_engine.scan(car_root.x, car_root.z, car_root.rotation_y, [])

    for i in range(lidar_engine.num_rays):
        r = float(ranges[i])
        b_beam, b_dot, blip = lidar_beams[i], lidar_dots[i], radar_blips[i]
        b_beam.enabled = lidar_visible
        b_dot.enabled = lidar_visible and (r < lidar_engine.max_range - 0.2)
        if lidar_visible:
            b_beam.scale_z = r
            col = color.rgba32(255, 40, 40, 170) if r < 6.0 else (color.rgba32(255, 200, 30, 130) if r < 13.0 else color.rgba32(0, 255, 120, 75))
            b_beam.color = col
            if b_dot.enabled:
                ang_w = math.radians(car_root.rotation_y) + lidar_engine.angles_rad[i]
                b_dot.position = Vec3(car_root.x + math.sin(ang_w) * r, 0.75, car_root.z + math.cos(ang_w) * r)
                b_dot.color = col

        if r < lidar_engine.max_range - 0.2:
            blip.enabled = True
            ang_l = lidar_engine.angles_rad[i]
            nr = (r / lidar_engine.max_range) * 0.155
            blip.x = -0.65 + math.sin(ang_l) * nr
            blip.y = -0.27 + math.cos(ang_l) * nr
            blip.color = color.red if r < 6.0 else (color.yellow if r < 14.0 else color.rgb32(0, 255, 130))
        else:
            blip.enabled = False

    mini_car_icon.rotation_z = car_root.rotation_y
    if mini_refresh_acc >= 0.06:
        mini_refresh_acc = 0.0
        render_mini_nav_frame(car_root.x, car_root.z)

    n_active = len(active_waypoints)
    if map_overlay_open:
        cu, cv = world_to_uv(car_root.x, car_root.z)
        lx, ly, c_ok = uv_to_fullmap_local(cu, cv)
        map_car_dot.position = (lx, ly, -0.02)
        map_car_dot.rotation_z = car_root.rotation_y
        map_car_dot.enabled = c_ok

        for idx, md in enumerate(map_route_dots):
            if idx < n_active:
                wu, wv = world_to_uv(*active_waypoints[idx])
                rlx, rly, rok = uv_to_fullmap_local(wu, wv)
                md.position = (rlx, rly, -0.015)
                md.enabled = rok
            else:
                md.enabled = False

    det_sign, conf, r_px, b_px = vision_engine.process(base.win, car_root.x, car_root.z, car_root.rotation_y, traffic_signs)
    if det_sign is not None:
        ai_bbox_frame.enabled = True
        ai_bbox_frame.position = Vec3(det_sign.x, 2.75, det_sign.z)
        ai_bbox_frame.rotation_y = det_sign.face_yaw
        cv_info_txt.text = f"Piksel: R={r_px}px | B={b_px}px\nSinif: {det_sign.sign_type} (%{conf})"
        ai_bbox_label.text = f"[KILITLI: {det_sign.label_text}]"
        if det_sign.cooldown <= 0.0:
            det_sign.cooldown = 8.5
            active_sign_label = f"{det_sign.label_text} (%{conf})"
            banner_txt.text = f"AI VISION: {det_sign.label_text} (%{conf})"
            banner_txt.color = color.rgb32(0, 255, 150)
            banner_timer = 2.0
            if det_sign.sign_type == "STOP":
                auto_state = "SIGN_STOP"; stop_sign_timer = 2.2
            elif det_sign.sign_type == "SPEED_15":
                cruise_speed_limit = 16.0
            elif det_sign.sign_type == "SPEED_35":
                cruise_speed_limit = 34.0
            elif det_sign.sign_type == "TURN_RIGHT":
                forced_turn_dir = 1
            elif det_sign.sign_type == "TURN_LEFT":
                forced_turn_dir = -1
    else:
        ai_bbox_frame.enabled = False
        cv_info_txt.text = f"Piksel: R={r_px}px | B={b_px}px\nDurum: SERIT TARANIYOR..."
        ai_bbox_label.text = ""

    est_x, est_z, est_yaw = ekf_filter.get_estimated_pose()

    front_cone       = float(np.min(ranges[[70, 71, 0, 1, 2]]))
    front_right_diag = float(np.min(ranges[3:9]))
    front_left_diag  = float(np.min(ranges[63:69]))
    side_right_dist  = float(np.mean(ranges[16:21]))
    side_left_dist   = float(np.mean(ranges[51:56]))
    rear_dist        = float(np.min(ranges[33:40]))

    stop_dist_m, is_derating = thermal_twin.update(dt, car_speed_kmh, hw_state['stm32_dac'], hw_state['brake_cur'])
    aeb_trigger = brake_carpet.update(stop_dist_m, front_cone)

    tl_stop_gap, tl_state = evaluate_traffic_light_stop(est_x, est_z, est_yaw)

    is_rev = False
    auto_speed_cap = 38.0
    analog_throttle = 1.0
    red_light_hold = False
    fast_ramp = False

    if tl_stop_gap is not None:
        active_light_info = f"{'KIRMIZI' if tl_state == 'RED' else 'SARI'} ({tl_stop_gap:.1f}m)"
    else:
        active_light_info = "YESIL / SERBEST"

    parking_states = ("PARK_APPROACH", "PARK_ALIGN_LDD", "PARK_REVERSE_PRECISION", "PARKED", "PARK_EXIT")

    if autopilot_active and not fault_state['hw_estop']:
        holding_for_traffic = (tl_stop_gap is not None and tl_stop_gap < 3.0)

        if auto_state not in ("REVERSE_RECOVER", "RECOVER_TURN", "SIGN_STOP", "MPC_UTURN") + parking_states and not holding_for_traffic and abs(car_speed_kmh) < 1.2:
            stuck_timer += dt
        else:
            stuck_timer = 0.0

        if (blink_acc - last_stuck_time) > 8.0 and auto_state == "LANE_FOLLOW":
            consecutive_stucks = 0

        if auto_state == "PARKED":
            hw_state['cmd'] = 'B'
            hw_state['steer_target'] = 0
            left_sig = right_sig = False
            s_name = parked_slot["name"] if parked_slot else "PARK"
            nav_status = f"PARK EDILDI ({s_name}) - [1-8]/[O] YENI"

        elif auto_state == "PARK_EXIT":
            park_exit_timer -= dt
            if parked_slot is not None and park_exit_timer > 2.2:
                ent_x, ent_z = parked_slot["entry_pos"]
                to_ent_yaw = math.degrees(math.atan2(ent_x - car_root.x, ent_z - car_root.z)) % 360.0
                err_ent = angle_diff_deg(to_ent_yaw, car_root.rotation_y)
                hw_state['cmd'] = 'W'
                auto_speed_cap = 9.5
                hw_state['steer_target'] = int(max(-STEER_LIMIT_STEPS, min(STEER_LIMIT_STEPS, err_ent * 150.0)))
                nav_status = f"1/2 CEPTEN KORIDORA ({parked_slot['name']})"
            else:
                ex_x, ex_z = parked_slot["exit_pos"] if parked_slot else (sx0, sz0)
                to_exit_yaw = math.degrees(math.atan2(ex_x - car_root.x, ex_z - car_root.z)) % 360.0
                err_ex = angle_diff_deg(to_exit_yaw, car_root.rotation_y)
                dist_ex = math.hypot(ex_x - car_root.x, ex_z - car_root.z)
                hw_state['cmd'] = 'W'
                auto_speed_cap = 12.5
                hw_state['steer_target'] = int(max(-STEER_LIMIT_STEPS, min(STEER_LIMIT_STEPS, err_ex * 140.0)))
                left_sig = err_ex < -10.0
                right_sig = err_ex > 10.0
                nav_status = f"2/2 OTOPARK CIKISI ({dist_ex:.1f}m)"

                if dist_ex < 2.8 or park_exit_timer <= 0.0:
                    parked_slot = None
                    if pending_next_slot is not None:
                        nxt = pending_next_slot
                        pending_next_slot = None
                        plan_to_parking_slot(nxt)
                    elif pending_free_route is not None:
                        r_copy = list(pending_free_route)
                        pending_free_route = None
                        target_park_slot = None
                        clear_active_route()
                        active_waypoints = r_copy
                        last_goal_world = r_copy[-1] if r_copy else None
                        auto_state = "LANE_FOLLOW"
                        rebuild_neon_waypoints()
                    else:
                        target_park_slot = None
                        clear_active_route()
                        auto_state = "LANE_FOLLOW"

        elif auto_state == "PARK_APPROACH":
            if target_park_slot is None:
                auto_state = "LANE_FOLLOW"
            else:
                dist_lot = math.hypot(parking_lot.lot_center[0] - car_root.x, parking_lot.lot_center[1] - car_root.z)
                in_lot = dist_lot < 24.0
                prune_passed_waypoints(
                    car_root.x, car_root.z, car_root.rotation_y,
                    pop_dist=(2.2 if in_lot else 4.5),
                    behind_dist=(6.0 if in_lot else 14.0)
                )

                lx_p, lz_p = park_ldd_target
                dist_ldd = math.hypot(lx_p - car_root.x, lz_p - car_root.z)

                if dist_ldd < 3.0 or len(active_waypoints) <= 1:
                    auto_state = "PARK_ALIGN_LDD"
                elif in_lot:
                    st_cmd, reached_in, _ = precision_track_trajectory(car_root.x, car_root.z, car_root.rotation_y, active_waypoints, reverse=False)
                    if reached_in:
                        auto_state = "PARK_ALIGN_LDD"
                    else:
                        hw_state['steer_target'] = st_cmd
                        hw_state['cmd'] = 'W'
                        auto_speed_cap = 9.0
                        left_sig = st_cmd < -900
                        right_sig = st_cmd > 900
                        nav_status = f"1/3 HASSAS KORIDOR ({target_park_slot['name']} | {dist_ldd:.1f}m)"
                else:
                    pp_steer, reached_p, _ = compute_pure_pursuit_steer(car_root.x, car_root.z, car_root.rotation_y, active_waypoints)
                    pp_scaled = int(max(-STEER_LIMIT_STEPS, min(STEER_LIMIT_STEPS, (pp_steer / 1200.0) * STEER_LIMIT_STEPS)))
                    if reached_p:
                        auto_state = "PARK_ALIGN_LDD"
                    else:
                        hw_state['steer_target'] = pp_scaled
                        hw_state['cmd'] = 'W'
                        auto_speed_cap = 16.0
                        left_sig = pp_scaled < -1000
                        right_sig = pp_scaled > 1000
                        nav_status = f"1/3 OTOPARK ROTA ({target_park_slot['name']} | {dist_ldd:.1f}m)"

        elif auto_state == "PARK_ALIGN_LDD":
            if target_park_slot is None:
                auto_state = "LANE_FOLLOW"
            else:
                lx_p, lz_p = park_ldd_target
                l_yaw = target_park_slot["lane_yaw"]
                dx_l = lx_p - car_root.x
                dz_l = lz_p - car_root.z
                dist_l = math.hypot(dx_l, dz_l)
                to_ldd_yaw = math.degrees(math.atan2(dx_l, dz_l)) % 360.0
                yaw_err_l = angle_diff_deg(to_ldd_yaw, car_root.rotation_y) if dist_l > 0.9 else angle_diff_deg(l_yaw, car_root.rotation_y)

                if dist_l < 0.60 and abs(angle_diff_deg(l_yaw, car_root.rotation_y)) < 15.0:
                    hw_state['cmd'] = 'B'
                    hw_state['steer_target'] = 0
                    car_speed_kmh = 0.0
                    active_waypoints = list(park_curve_waypoints)
                    rebuild_neon_waypoints()
                    auto_state = "PARK_REVERSE_PRECISION"
                else:
                    hw_state['cmd'] = 'W'
                    auto_speed_cap = 5.5
                    hw_state['steer_target'] = int(max(-STEER_LIMIT_STEPS, min(STEER_LIMIT_STEPS, yaw_err_l * 170.0)))
                    nav_status = f"2/3 LDD KONUMLANMA ({dist_l:.2f}m)"

        elif auto_state == "PARK_REVERSE_PRECISION":
            if target_park_slot is None:
                auto_state = "LANE_FOLLOW"
            else:
                sx_p, sz_p = target_park_slot["slot_pos"]
                p_yaw = target_park_slot["park_yaw"]
                dist_center = math.hypot(sx_p - car_root.x, sz_p - car_root.z)
                yaw_err_slot = abs(angle_diff_deg(p_yaw, car_root.rotation_y))

                st_rev, reached_rev, rem_d = precision_track_trajectory(
                    car_root.x, car_root.z, car_root.rotation_y, active_waypoints, reverse=True
                )

                if reached_rev or (dist_center < 0.50 and yaw_err_slot < 8.0):
                    parked_slot = target_park_slot
                    target_park_slot = None
                    clear_active_route()
                    auto_state = "PARKED"
                    hw_state['cmd'] = 'B'
                    hw_state['steer_target'] = 0
                    car_speed_kmh = 0.0
                    banner_txt.text = f"{parked_slot['name']} HASSAS PARK TAMAM (Hata: {dist_center:.2f}m)"
                    banner_txt.color = color.rgb32(0, 255, 140)
                    banner_timer = 2.6
                else:
                    hw_state['cmd'] = 'S'
                    is_rev = True
                    auto_speed_cap = 4.8 if dist_center < 3.5 else 7.2
                    hw_state['steer_target'] = st_rev
                    right_sig = True
                    left_sig = False
                    nav_status = f"3/3 HASSAS GERI YAY ({dist_center:.2f}m | {int(yaw_err_slot)} deg)"

        elif auto_state == "SIGN_STOP":
            stop_sign_timer -= dt
            hw_state['cmd'] = 'B'
            hw_state['steer_target'] = 0
            nav_status = f"DUR LEVHASI ({stop_sign_timer:.1f}s)"
            if stop_sign_timer <= 0.0:
                auto_state = "LANE_FOLLOW"

        elif auto_state == "MPC_UTURN":
            mpc_gear_hold_t += dt
            if abs(car_speed_kmh) < 1.8:
                mpc_stall_t += dt
            else:
                mpc_stall_t = 0.0

            curr_err = abs(angle_diff_deg(locked_uturn_yaw, car_root.rotation_y))
            if curr_err < 25.0 and front_cone > 3.5:
                hide_mpc_visuals()
                prune_passed_waypoints(car_root.x, car_root.z, car_root.rotation_y)
                rebuild_neon_waypoints()
                if pending_park_after_uturn and target_park_slot is not None:
                    pending_park_after_uturn = False
                    auto_state = "PARK_APPROACH"
                else:
                    auto_state = "LANE_FOLLOW"
                hw_state['steer_target'] = 0
                nav_status = "U-DONUS TAMAM -> A* TAKIP"
            else:
                best_steer_deg, best_gear, best_traj, _ = mpc_rollout_uturn(
                    car_root.x, car_root.z, car_root.rotation_y, locked_uturn_yaw, locked_uturn_pt,
                    mpc_prev_gear, mpc_gear_hold_t, mpc_stall_t, front_cone, rear_dist
                )
                if best_gear != mpc_prev_gear:
                    mpc_prev_gear = best_gear
                    mpc_gear_hold_t = 0.0
                    mpc_stall_t = 0.0

                update_mpc_visuals(best_traj, best_gear)
                steer_cmd = int(max(-STEER_LIMIT_STEPS, min(STEER_LIMIT_STEPS, (best_steer_deg / 34.0) * STEER_LIMIT_STEPS)))
                hw_state['steer_target'] = steer_cmd
                fast_ramp = True

                if best_gear > 0:
                    hw_state['cmd'] = 'W'
                    auto_speed_cap = 18.5
                else:
                    hw_state['cmd'] = 'S'
                    is_rev = True
                    auto_speed_cap = 22.0

                left_sig = steer_cmd < -900
                right_sig = steer_cmd > 900
                nav_status = f"MPC U-DONUS ({'ILERI' if best_gear > 0 else 'GERI'} | {int(curr_err)} deg)"

        elif auto_state == "REVERSE_RECOVER":
            recover_timer -= dt
            hw_state['cmd'] = 'S'
            is_rev = True
            auto_speed_cap = 14.0
            hw_state['steer_target'] = int(-turn_dir_sign * (STEER_LIMIT_STEPS * 0.88))
            nav_status = f"1/2 GERI CEKILME ({consecutive_stucks}x)"
            if recover_timer <= 0.0 or rear_dist < 2.8:
                auto_state = "RECOVER_TURN"
                esc_ang = 55.0 if consecutive_stucks <= 1 else 95.0
                target_yaw = (est_yaw + turn_dir_sign * esc_ang) % 360.0
                stuck_timer = 0.0

        elif auto_state == "RECOVER_TURN":
            auto_speed_cap = 14.5
            err = angle_diff_deg(target_yaw, est_yaw)
            if front_cone < 3.2:
                auto_state = "REVERSE_RECOVER"
                recover_timer = 1.4
            elif abs(err) < 10.0 and front_cone > 6.5:
                prune_passed_waypoints(est_x, est_z, est_yaw)
                auto_state = "LANE_FOLLOW"
                turn_cooldown_t = 2.0
                hw_state['steer_target'] = 0
            else:
                hw_state['steer_target'] = int(turn_dir_sign * (STEER_LIMIT_STEPS * 0.92))
                hw_state['cmd'] = 'W'
                nav_status = f"2/2 YON CEVIR ({int(abs(err))} deg)"

        elif (front_cone < 3.5 and not holding_for_traffic) or stuck_timer > 1.2:
            consecutive_stucks = (consecutive_stucks + 1) if (blink_acc - last_stuck_time) < 7.0 else 1
            last_stuck_time = blink_acc
            if consecutive_stucks >= 2 and last_goal_world is not None:
                goal_copy = last_goal_world
                planner.block_near(est_x, est_z)
                new_wps = planner.plan(est_x, est_z, *goal_copy)
                active_waypoints = list(new_wps) if new_wps else []
                rebuild_neon_waypoints()
            auto_state = "REVERSE_RECOVER"
            recover_timer = min(2.6, 1.1 + consecutive_stucks * 0.4)
            turn_dir_sign = 1 if (side_right_dist + front_right_diag) >= (side_left_dist + front_left_diag) else -1
            hw_state['cmd'] = 'B'
            stuck_timer = 0.0

        elif active_waypoints:
            prune_passed_waypoints(est_x, est_z, est_yaw)
            pp_steer, reached, curve_scale = compute_pure_pursuit_steer(est_x, est_z, est_yaw, active_waypoints)
            pp_steer = int(max(-STEER_LIMIT_STEPS, min(STEER_LIMIT_STEPS, (pp_steer / 1200.0) * STEER_LIMIT_STEPS)))
            if reached:
                clear_active_route()
                rebuild_neon_waypoints()
                banner_txt.text = "HEDEF KONUMA ULASILDI!"
                banner_txt.color = color.rgb32(0, 255, 140)
                banner_timer = 2.5
            else:
                snap_x, snap_z, snap_info = city_map.snap_to_road(est_x, est_z)
                lat_err = math.hypot(est_x - snap_x, est_z - snap_z)
                road_half_w = (snap_info if isinstance(snap_info, (int, float)) and snap_info > 1.0 else 7.0) * 0.5
                if lat_err > road_half_w * 0.65:
                    to_center_yaw = math.degrees(math.atan2(snap_x - est_x, snap_z - est_z)) % 360.0
                    center_err = angle_diff_deg(to_center_yaw, est_yaw)
                    pp_steer = int(max(-STEER_LIMIT_STEPS, min(STEER_LIMIT_STEPS, pp_steer * 0.55 + center_err * 150.0)))

                if front_right_diag < 2.4:
                    pp_steer = min(pp_steer, -int(STEER_LIMIT_STEPS * 0.65))
                elif front_left_diag < 2.4:
                    pp_steer = max(pp_steer, int(STEER_LIMIT_STEPS * 0.65))

                steer_ratio = abs(pp_steer) / float(STEER_LIMIT_STEPS)
                turn_slowdown = max(0.35, 1.0 - 0.65 * steer_ratio)
                cap = 18.0 if fault_state['lidar_noise'] else cruise_speed_limit
                if is_derating:
                    cap *= 0.70
                auto_speed_cap = (cap if front_cone > 14.0 else 13.0) * min(curve_scale, turn_slowdown)

                if tl_stop_gap is not None:
                    if tl_stop_gap <= 1.2:
                        red_light_hold = True
                        auto_speed_cap = 0.0
                    else:
                        v_tl_kmh = math.sqrt(max(0.0, 2.0 * 2.2 * tl_stop_gap)) * 3.6
                        auto_speed_cap = min(auto_speed_cap, v_tl_kmh)

                hw_state['steer_target'] = pp_steer
                if aeb_trigger or red_light_hold or auto_speed_cap < 0.8:
                    hw_state['cmd'] = 'B'
                else:
                    hw_state['cmd'] = 'W'

                left_sig = pp_steer < -1400
                right_sig = pp_steer > 1400

                if red_light_hold or tl_stop_gap is not None:
                    nav_status = f"ISIK DURUS ({tl_stop_gap:.1f}m)"
                elif aeb_trigger:
                    nav_status = f"AEB FREN ({stop_dist_m:.1f}m)"
                else:
                    nav_status = f"A* SERIT TAKIP ({len(active_waypoints)} wp)"

        else:
            patrol_pt = city_map.get_patrol_target(est_x, est_z, est_yaw, lookahead_m=42.0)
            if patrol_pt is not None:
                new_wps = planner.plan(est_x, est_z, patrol_pt[0], patrol_pt[1], step_m=4.0)
                active_waypoints = list(new_wps) if new_wps else []
                rebuild_neon_waypoints()
                nav_status = "HD-MAP SERIT KILIDI"
            else:
                hw_state['steer_target'] = int(max(-STEER_LIMIT_STEPS, min(STEER_LIMIT_STEPS, (front_right_diag - front_left_diag) * 420.0)))
                hw_state['cmd'] = 'W' if front_cone > 6.0 else 'B'
                auto_speed_cap = 15.0
                nav_status = "YOL SONU TARAMA"

    else:
        if fault_state['hw_estop']:
            hw_state['cmd'] = 'B'
            nav_status = "DONANIM E-STOP (F3)!"
        elif f710.connected and pad_act:
            nav_status = "F710 ANALOG SURUS"
            hw_state['steer_target'] = int(pad_str * STEER_LIMIT_STEPS)
            if pad_brk:
                hw_state['cmd'] = 'B'
            elif pad_rt > 0:
                hw_state['cmd'] = 'W'
                analog_throttle = pad_rt
            elif pad_lt > 0:
                hw_state['cmd'] = 'S'
                is_rev = True
                analog_throttle = pad_lt
            else:
                hw_state['cmd'] = 'N'
        else:
            nav_status = "F710 / KLAVYE HAZIR"
            if held_keys['a'] and not held_keys['d']:
                hw_state['steer_target'] = max(-STEER_LIMIT_STEPS, hw_state['steer_target'] - int(5800 * dt))
            elif held_keys['d'] and not held_keys['a']:
                hw_state['steer_target'] = min(STEER_LIMIT_STEPS, hw_state['steer_target'] + int(5800 * dt))
            elif f710.connected:
                hw_state['steer_target'] = int(hw_state['steer_target'] * 0.85)
            if held_keys['space']:
                hw_state['cmd'] = 'B'
            elif held_keys['w']:
                hw_state['cmd'] = 'W'
            elif held_keys['s']:
                hw_state['cmd'] = 'S'
                is_rev = True
            else:
                hw_state['cmd'] = 'N'

    if hw_state['cmd'] in ('W', 'S') and not fault_state['hw_estop']:
        hw_state['gear'] = max(8, min(50, int((auto_speed_cap / 38.0) * 45 * analog_throttle)))

    twin_telemetry["nav_status"] = nav_status
    hw_state['signals'] = 3 if fault_state['hw_estop'] else ((1 if left_sig else 0) | (2 if right_sig else 0))

    if hw_state['connected']:
        dac_val, steer_cur, brake_cur, estop = hw_state['stm32_dac'], hw_state['steer_cur'], hw_state['brake_cur'], hw_state['estop_active']
    else:
        dac_val = int(DAC_DEADBAND + analog_throttle * (MAX_DAC_SCALE - DAC_DEADBAND)) if (hw_state['cmd'] in ('W', 'S') and not fault_state['hw_estop']) else 0
        steer_cur = hw_state['steer_target']
        brake_cur = BRAKE_MAX_STEPS if (hw_state['cmd'] == 'B' or fault_state['hw_estop']) else 0
        estop = 1 if fault_state['hw_estop'] else 0

    dac_hist.pop(0); dac_hist.append(min(1.0, max(0.0, dac_val / float(MAX_DAC_SCALE))))
    str_hist.pop(0); str_hist.append(max(-1.0, min(1.0, steer_cur / float(STEER_LIMIT_STEPS))))
    for i in range(SCOPE_PTS):
        scope_dac_dots[i].y = -0.425 + dac_hist[i] * 0.11
        scope_str_dots[i].y = -0.370 + str_hist[i] * 0.055

    blackbox.log(dt, car_root.x, car_root.z, car_root.rotation_y, car_speed_kmh, dac_val, steer_cur, brake_cur, nav_status)

    if dac_val >= DAC_DEADBAND and not estop:
        t_ratio = (dac_val - DAC_DEADBAND) / float(MAX_DAC_SCALE - DAC_DEADBAND)
        target_spd = t_ratio * auto_speed_cap * analog_throttle
        if is_rev:
            target_spd = -target_spd * 0.65
    else:
        target_spd = 0.0

    brake_eff = 0.40 if fault_state['brake_fade'] else 1.0
    brake_decel = (brake_cur / float(BRAKE_MAX_STEPS)) * 55.0 * brake_eff

    if target_spd != 0.0:
        accel_gain = 6.5 if fast_ramp else 3.2
        car_speed_kmh += (target_spd - car_speed_kmh) * accel_gain * dt
    else:
        decel = (3.5 + brake_decel) * dt
        car_speed_kmh = 0.0 if abs(car_speed_kmh) <= decel else car_speed_kmh - math.copysign(decel, car_speed_kmh)

    steer_angle_deg = (steer_cur / float(STEER_LIMIT_STEPS)) * 34.0
    fl_pivot.rotation_y = fr_pivot.rotation_y = steer_angle_deg

    speed_m_s = car_speed_kmh / 3.6
    yaw_rate_rads = (speed_m_s / wheelbase_m) * math.tan(math.radians(steer_angle_deg))

    if abs(speed_m_s) > 0.05:
        car_root.rotation_y = (car_root.rotation_y + math.degrees(yaw_rate_rads) * dt) % 360.0
        prev_pos = Vec3(car_root.position)
        rad_y = math.radians(car_root.rotation_y)
        car_root.x += math.sin(rad_y) * speed_m_s * dt
        car_root.z += math.cos(rad_y) * speed_m_s * dt

        hit_bar = any((mx0 - 1.3) < car_root.x < (mx1 + 1.3) and (mz0 - 1.3) < car_root.z < (mz1 + 1.3) for mx0, mx1, mz0, mz1, _ in barriers)
        if hit_bar:
            car_root.position = prev_pos
            car_speed_kmh = 0.0

        if auto_state not in parking_states:
            rx_s, rz_s, r_inf = city_map.snap_to_road(car_root.x, car_root.z)
            max_lat = ((r_inf if isinstance(r_inf, (int, float)) and r_inf > 1.0 else 7.5) * 0.5) + 0.8
            dist_off = math.hypot(car_root.x - rx_s, car_root.z - rz_s)
            if dist_off > max_lat:
                ratio = max_lat / dist_off
                car_root.x = rx_s + (car_root.x - rx_s) * ratio
                car_root.z = rz_s + (car_root.z - rz_s) * ratio
                car_speed_kmh *= 0.75

    car_root.y = 0.0
    current_pitch_deg = 0.0
    car_root.rotation_x = 0.0

    ekf_filter.gps_available = not manual_gps_cut
    ekf_filter.predict(dt)
    ekf_filter.update_imu_and_encoder(dt, speed_m_s, yaw_rate_rads, hw_state['enc_count'], hw_state['connected'])
    ekf_filter.update_gps(car_root.x, car_root.z, car_root.rotation_y)
    est_x, est_z, est_yaw = ekf_filter.get_estimated_pose()
    ekf_vis.update(est_x, est_z, est_yaw, ekf_filter.get_uncertainty_radius(), ekf_filter.gps_available)
    ekf_vis.ghost_box.y = 0.09
    ekf_vis.cov_ring.y  = 0.07

    is_brk = (brake_cur > (BRAKE_MAX_STEPS * 0.15)) or (hw_state['cmd'] == 'B') or (estop == 1)
    brake_light_l.color = brake_light_r.color = color.rgb32(255, 30, 30) if is_brk else color.rgb32(110, 15, 15)
    rev_light.color = color.white if is_rev else color.rgb32(40, 40, 45)

    flash = (int(blink_acc * 2.5) % 2) == 0
    sig_fl.color = sig_rl.color = color.orange if ((left_sig or estop) and flash) else color.rgb32(90, 60, 10)
    sig_fr.color = sig_rr.color = color.orange if ((right_sig or estop) and flash) else color.rgb32(90, 60, 10)

    rad_y = math.radians(car_root.rotation_y)
    fwd_x, fwd_z = math.sin(rad_y), math.cos(rad_y)
    if cam_mode == 0:
        camera.position = Vec3(car_root.x - fwd_x * 13.0, 5.2, car_root.z - fwd_z * 13.0)
        camera.rotation = Vec3(17, car_root.rotation_y, 0)
    elif cam_mode == 1:
        camera.position = Vec3(car_root.x, 55.0, car_root.z - 10.0)
        camera.rotation = Vec3(78, 0, 0)
    else:
        camera.position = Vec3(car_root.x + fwd_x * 0.6, 2.25, car_root.z + fwd_z * 0.6)
        camera.rotation = Vec3(5, car_root.rotation_y, 0)

    pa4_v = (dac_val / 65535.0) * 3.00
    f_list = [k.upper() for k, v in fault_state.items() if v]
    f_str = ",".join(f_list) if f_list else "YOK (F1/F2/F3)"
    gps_str = f"KILITLI (±{ekf_filter.pos_error_m:.2f}m)" if ekf_filter.gps_available else f"KESIK! EKF (±{ekf_filter.pos_error_m:.2f}m)"

    hud_body.text = (
        f"Donanim : {'STM32 BAGLI' if hw_state['connected'] else 'HIL DEMO'} | {'F710' if f710.connected else 'KLAVYE'}\n"
        f"Mod     : {nav_status}\n"
        f"Park    : {park_metrics_str}\n"
        f"GPS/EKF : {gps_str}\n"
        f"Termal  : {twin_telemetry['motor_temp_c']}C | {twin_telemetry['battery_volt']}V | Stop:{stop_dist_m:.1f}m\n"
        f"Ariza   : {f_str}\n"
        f"Hiz/PA4 : {abs(car_speed_kmh):.1f} km/s | {pa4_v:.2f}V | {steer_cur:+d}st\n"
        f"[O]:Otopark Harita [1-8]:Cep [U]:Cik"
    )

    bar_dac_fill.scale_x = max(0.005, (dac_val / float(MAX_DAC_SCALE)) * 0.40)
    bar_brk_fill.scale_x = max(0.005, (brake_cur / float(BRAKE_MAX_STEPS)) * 0.40)
    bar_str_mark.x = 0.64 + (steer_cur / float(STEER_LIMIT_STEPS)) * 0.19


def on_exit():
    hw_state['running'] = False
    blackbox.close()
    print(f"[OK] Kara kutu telemetri kaydi tamamlandi: {blackbox.filename}")


app.run()
on_exit()