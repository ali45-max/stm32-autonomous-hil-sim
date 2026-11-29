import os
import sys
import ssl
import json
import math
import urllib.request
import xml.etree.ElementTree as ET

# --- VARSAYILAN MERKEZ KOORDINAT (Gaziantep Universite / Teknopark) ---
DEFAULT_LAT = 37.0378
DEFAULT_LON = 37.3125
TILE_RADIUS_M = 140.0
GRID_HALF_SPAN = 1      # 3x3 Karo (~1350m x 1350m gercek sehir alani)

ROAD_WIDTH_TABLE = {
    "motorway": 18.0,
    "trunk": 17.0,
    "primary": 15.5,
    "secondary": 14.0,
    "tertiary": 12.0,
    "unclassified": 11.0,
    "residential": 10.5,
    "living_street": 9.0,
    "service": 8.5,
}

VALID_HIGHWAYS = set(ROAD_WIDTH_TABLE.keys())

class MapGraph:
    def __init__(self, lat=None, lon=None):
        if lat is None or lon is None:
            if len(sys.argv) >= 3:
                try:
                    lat = float(sys.argv[1])
                    lon = float(sys.argv[2])
                except ValueError:
                    lat, lon = DEFAULT_LAT, DEFAULT_LON
            else:
                lat, lon = DEFAULT_LAT, DEFAULT_LON

        self.center_lat = float(lat)
        self.center_lon = float(lon)

        self.nodes = {}
        self.node_latlon = {}
        self.edges = []
        self.edge_set = set()
        self.adj = {}
        self.degree = {}
        self.buildings = []
        self.building_ids = set()
        self.street_labels = []
        self._seen_names = set()

        self.source_label = "OFFLINE 3D GRID"
        self.bounds = (-250.0, 250.0, -250.0, 250.0)

    def add_node(self, nid, x, z, lat=None, lon=None, y=0.0):
        if nid not in self.nodes:
            self.nodes[nid] = [float(x), float(y), float(z)]
            if lat is not None and lon is not None:
                self.node_latlon[nid] = (float(lat), float(lon))
            self.adj[nid] = []
            self.degree[nid] = 0

    def add_edge(self, u, v, width=11.0, rtype="residential", name="", oneway=False, struct_type="NORMAL", layer=0):
        if u not in self.nodes or v not in self.nodes or u == v:
            return
        if (u, v) in self.edge_set:
            return
        x1, y1, z1 = self.nodes[u]
        x2, y2, z2 = self.nodes[v]
        dist = math.hypot(x2 - x1, z2 - z1)
        if dist < 2.0:
            return

        if struct_type == "BRIDGE" or layer > 0:
            target_y = max(5.2, layer * 5.2)
            self.nodes[u][1] = max(self.nodes[u][1], target_y)
            self.nodes[v][1] = max(self.nodes[v][1], target_y)
            struct_type = "BRIDGE"
        elif struct_type == "TUNNEL" or layer < 0:
            target_y = min(-4.2, layer * 4.2)
            self.nodes[u][1] = min(self.nodes[u][1], target_y)
            self.nodes[v][1] = min(self.nodes[v][1], target_y)
            struct_type = "TUNNEL"

        self.edge_set.add((u, v))
        self.edges.append((u, v, width, rtype, name, oneway, struct_type))

        self.adj[u].append((v, dist))
        if not oneway:
            self.adj[v].append((u, dist))
        else:
            self.adj[v].append((u, dist * 50.0))

        self.degree[u] += 1
        self.degree[v] += 1

        if name and name not in self._seen_names and dist > 16.0:
            self._seen_names.add(name)
            self.street_labels.append(((x1 + x2) * 0.5, (z1 + z2) * 0.5, name))

    def nearest_node(self, x, z, cur_y=None):
        best_id = None
        best_d = 1e12
        for nid, (nx, ny, nz) in self.nodes.items():
            d = math.hypot(nx - x, nz - z)
            if cur_y is not None:
                d += abs(ny - cur_y) * 4.0
            if d < best_d:
                best_d = d
                best_id = nid
        return best_id

    def snap_to_road(self, x, z):
        """Tiklanan (x, z) noktasini en yakin yol segmentinin tam uzerine izdusurur."""
        best_d = 1e12
        best_pt = (x, z)
        best_node = self.nearest_node(x, z)

        for u, v, _, _, _, _, _ in self.edges:
            x1, _, z1 = self.nodes[u]
            x2, _, z2 = self.nodes[v]
            dx, dz = x2 - x1, z2 - z1
            seg_sq = dx * dx + dz * dz
            if seg_sq < 0.1:
                continue
            t = max(0.0, min(1.0, ((x - x1) * dx + (z - z1) * dz) / seg_sq))
            px, pz = x1 + t * dx, z1 + t * dz
            d = math.hypot(x - px, z - pz)
            if d < best_d:
                best_d = d
                best_pt = (px, pz)
                best_node = u if t < 0.5 else v

        return best_pt[0], best_pt[1], best_node

    def get_patrol_target(self, x, z, yaw_deg, lookahead_m=42.0):
        cur_node = self.nearest_node(x, z)
        if cur_node is None:
            return None

        rad = math.radians(yaw_deg)
        fwd_x, fwd_z = math.sin(rad), math.cos(rad)

        best_target = None
        best_score = -1e9
        visited = {cur_node}
        frontier = [cur_node]

        for _ in range(4):
            nxt_frontier = []
            for u in frontier:
                for v, _ in self.adj.get(u, []):
                    if v in visited:
                        continue
                    visited.add(v)
                    nxt_frontier.append(v)
                    vx, _, vz = self.nodes[v]
                    dx, dz = vx - x, vz - z
                    dist = math.hypot(dx, dz)
                    if 12.0 <= dist <= lookahead_m * 1.8:
                        dot = (dx * fwd_x + dz * fwd_z) / max(0.1, dist)
                        if dot > 0.15:
                            score = dot * 25.0 - abs(dist - lookahead_m) * 0.4
                            if score > best_score:
                                best_score = score
                                best_target = (vx, vz)
            frontier = nxt_frontier
            if not frontier:
                break

        return best_target

    def sample_road_surface(self, x, z, cur_y):
        best_score = 1e12
        best_y = 0.0
        best_pitch = 0.0
        in_tunnel = False

        for u, v, r_width, _, _, _, struct_type in self.edges:
            x1, y1, z1 = self.nodes[u]
            x2, y2, z2 = self.nodes[v]
            dx, dz = x2 - x1, z2 - z1
            seg_len_sq = dx * dx + dz * dz
            if seg_len_sq < 0.1:
                continue

            t = max(0.0, min(1.0, ((x - x1) * dx + (z - z1) * dz) / seg_len_sq))
            px, pz = x1 + t * dx, z1 + t * dz
            horiz_dist = math.hypot(x - px, z - pz)

            if horiz_dist <= (r_width * 0.75 + 2.5):
                interp_y = y1 + t * (y2 - y1)
                score = horiz_dist + abs(interp_y - cur_y) * 2.5
                if score < best_score:
                    best_score = score
                    best_y = interp_y
                    seg_len = math.sqrt(seg_len_sq)
                    best_pitch = math.degrees(math.atan2(y2 - y1, seg_len))
                    in_tunnel = (struct_type == "TUNNEL") or (interp_y < -2.0)

        return best_y, best_pitch, in_tunnel

    def _latlon_to_enu(self, lat, lon):
        x = (lon - self.center_lon) * 111320.0 * math.cos(math.radians(self.center_lat))
        z = (lat - self.center_lat) * 110540.0
        return x, z

    def _apply_dem_elevation(self):
        if not self.node_latlon:
            return
        cache_dir = "osm_tiles_cache"
        os.makedirs(cache_dir, exist_ok=True)
        dem_cache = os.path.join(cache_dir, f"dem_{self.center_lat:.4f}_{self.center_lon:.4f}.json")

        elev_grid = None
        if os.path.exists(dem_cache):
            with open(dem_cache, "r", encoding="utf-8") as f:
                elev_grid = json.load(f)
        else:
            lats, lons = [], []
            d_lat = (TILE_RADIUS_M * 2.5) / 110540.0
            d_lon = (TILE_RADIUS_M * 2.5) / (111320.0 * math.cos(math.radians(self.center_lat)))
            for iy in range(-2, 3):
                for ix in range(-2, 3):
                    lats.append(round(self.center_lat + (iy / 2.0) * d_lat, 5))
                    lons.append(round(self.center_lon + (ix / 2.0) * d_lon, 5))

            url = (
                f"https://api.open-meteo.com/v1/elevation?"
                f"latitude={','.join(map(str, lats))}&longitude={','.join(map(str, lons))}"
            )
            try:
                ctx = ssl._create_unverified_context()
                req = urllib.request.Request(url, headers={"User-Agent": "STM32-HIL-DEM/1.0"})
                with urllib.request.urlopen(req, timeout=8.0, context=ctx) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                    elevs = res.get("elevation", [])
                    if len(elevs) == len(lats):
                        base_e = elevs[len(elevs) // 2]
                        elev_grid = []
                        for i in range(len(lats)):
                            ex, ez = self._latlon_to_enu(lats[i], lons[i])
                            elev_grid.append([ex, ez, float(elevs[i] - base_e)])
                        with open(dem_cache, "w", encoding="utf-8") as f:
                            json.dump(elev_grid, f)
            except Exception as err:
                print(f"[BILGI] DEM rakim servisi atlandi (duz zemin kullaniliyor): {err}")

        if elev_grid:
            for nid, pos in self.nodes.items():
                nx, ny, nz = pos
                num, den = 0.0, 0.0
                for gx, gz, ge in elev_grid:
                    w = 1.0 / (math.hypot(nx - gx, nz - gz) ** 2 + 25.0)
                    num += w * ge
                    den += w
                base_dem_y = num / den
                self.nodes[nid][1] = ny + base_dem_y
            print("[OK] Gercek Arazi Yokus/Rakim (DEM) Profili Yol Agina Islendi!")

    def _parse_osm_xml_bytes(self, xml_bytes):
        root = ET.fromstring(xml_bytes)
        raw_nodes = {}
        for nd in root.findall("node"):
            nid = nd.attrib["id"]
            lat, lon = float(nd.attrib["lat"]), float(nd.attrib["lon"])
            ex, ez = self._latlon_to_enu(lat, lon)
            raw_nodes[nid] = (ex, ez, lat, lon)

        road_ways = 0
        for way in root.findall("way"):
            wid  = way.attrib.get("id", "")
            tags = {t.attrib["k"]: t.attrib["v"] for t in way.findall("tag")}
            nds  = [n.attrib["ref"] for n in way.findall("nd")]

            if "highway" in tags and len(nds) >= 2:
                hw_type = tags["highway"]
                if hw_type not in VALID_HIGHWAYS:
                    continue

                r_width = ROAD_WIDTH_TABLE.get(hw_type, 10.5)
                if "lanes" in tags:
                    try:
                        lanes = max(1, min(6, int(tags["lanes"])))
                        r_width = max(8.5, lanes * 3.8)
                    except ValueError:
                        pass

                street_name = tags.get("name") or tags.get("addr:street") or tags.get("ref") or ""
                oneway_flag = tags.get("oneway", "no") in ("yes", "1", "true")

                try:
                    layer_val = int(tags.get("layer", 0))
                except ValueError:
                    layer_val = 0

                struct_type = "NORMAL"
                if tags.get("bridge", "no") not in ("no", "false") or layer_val > 0:
                    struct_type = "BRIDGE"
                elif tags.get("tunnel", "no") not in ("no", "false") or layer_val < 0:
                    struct_type = "TUNNEL"

                road_ways += 1
                for i in range(len(nds) - 1):
                    u, v = nds[i], nds[i + 1]
                    if u in raw_nodes and v in raw_nodes:
                        ux, uz, ulat, ulon = raw_nodes[u]
                        vx, vz, vlat, vlon = raw_nodes[v]
                        self.add_node(u, ux, uz, ulat, ulon)
                        self.add_node(v, vx, vz, vlat, vlon)
                        self.add_edge(u, v, r_width, hw_type, street_name, oneway_flag, struct_type, layer_val)

            elif "building" in tags and len(nds) >= 3 and wid not in self.building_ids:
                pts = [raw_nodes[n] for n in nds if n in raw_nodes]
                if len(pts) >= 3:
                    self.building_ids.add(wid)
                    xs, zs = [p[0] for p in pts], [p[1] for p in pts]
                    sx = max(5.0, min(55.0, max(xs) - min(xs)))
                    sz = max(5.0, min(55.0, max(zs) - min(zs)))
                    cx, cz = (max(xs) + min(xs)) * 0.5, (max(zs) + min(zs)) * 0.5
                    try:
                        levels = float(tags.get("building:levels", 0))
                    except ValueError:
                        levels = 0.0
                    sy = (levels * 3.3) if levels > 0 else (13.0 + (abs(int(cx + cz)) % 14))
                    self.buildings.append((cx, cz, sx, sy, sz))

        return road_ways

    def _fetch_tile(self, t_lat, t_lon, radius_m, gx, gy):
        cache_dir = "osm_tiles_cache"
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, f"tile_{self.center_lat:.4f}_{self.center_lon:.4f}_{gx}_{gy}.osm")

        if os.path.exists(cache_file):
            with open(cache_file, "rb") as f:
                return f.read()

        d_lat = radius_m / 110540.0
        d_lon = radius_m / (111320.0 * math.cos(math.radians(t_lat)))
        south, north = t_lat - d_lat, t_lat + d_lat
        west, east   = t_lon - d_lon, t_lon + d_lon

        api_url = f"https://api.openstreetmap.org/api/0.6/map?bbox={west:.6f},{south:.6f},{east:.6f},{north:.6f}"
        try:
            ctx = ssl._create_unverified_context()
            req = urllib.request.Request(
                api_url,
                headers={"User-Agent": "STM32F407-HIL-HDMap/3.0 (Academic Research)"}
            )
            with urllib.request.urlopen(req, timeout=14.0, context=ctx) as resp:
                xml_bytes = resp.read()
                with open(cache_file, "wb") as f:
                    f.write(xml_bytes)
                return xml_bytes
        except Exception as err:
            print(f"[UYARI] Karo ({gx},{gy}) indirilemedi: {err}")
            return None

    def build_from_osm(self):
        step_lat = (TILE_RADIUS_M * 1.92) / 110540.0
        step_lon = (TILE_RADIUS_M * 1.92) / (111320.0 * math.cos(math.radians(self.center_lat)))

        total_tiles = (2 * GRID_HALF_SPAN + 1) ** 2
        print(f"[HD-MAP 3D] Genis Olcekli Harita Yukleniyor ({total_tiles} Karo | {self.center_lat:.5f}, {self.center_lon:.5f})...")

        for gx in range(-GRID_HALF_SPAN, GRID_HALF_SPAN + 1):
            for gy in range(-GRID_HALF_SPAN, GRID_HALF_SPAN + 1):
                t_lat = self.center_lat + gy * step_lat
                t_lon = self.center_lon + gx * step_lon
                xml_data = self._fetch_tile(t_lat, t_lon, TILE_RADIUS_M, gx, gy)
                if xml_data is not None:
                    try:
                        self._parse_osm_xml_bytes(xml_data)
                    except Exception as e:
                        print(f"[UYARI] Karo ({gx},{gy}) ayristirma hatasi: {e}")

        if len(self.nodes) >= 6 and len(self.edges) >= 5:
            self._apply_dem_elevation()
            xs = [p[0] for p in self.nodes.values()]
            zs = [p[2] for p in self.nodes.values()]
            self.bounds = (min(xs) - 35.0, max(xs) + 35.0, min(zs) - 35.0, max(zs) + 35.0)
            span_w = int(self.bounds[1] - self.bounds[0])
            span_h = int(self.bounds[3] - self.bounds[2])
            bridges = sum(1 for e in self.edges if e[6] == "BRIDGE")
            tunnels = sum(1 for e in self.edges if e[6] == "TUNNEL")
            self.source_label = f"3D HD-MAP ({span_w}x{span_h}m | {len(self.edges)} Yol | {bridges} Kopru | {tunnels} Tunel)"
            print(f"[OK] 3D Harita Hazir: {span_w}x{span_h}m, {len(self.nodes)} dugum, {len(self.edges)} yol, {bridges} kopru, {tunnels} tunel!")
            return

        print("[BILGI] Cevrimici karolar alinamadi, 3D ust gecitli test sehri kuruluyor...")
        self.build_fallback_city()

    def build_fallback_city(self):
        xs = [-180.0, -60.0, 60.0, 180.0]
        zs = [-165.0, -55.0, 55.0, 165.0]
        for ix, x in enumerate(xs):
            for iz, z in enumerate(zs):
                y_elev = 4.5 if (ix == 2 and iz in (1, 2)) else 0.0
                self.add_node(f"N_{ix}_{iz}", x, z, y=y_elev)

        for ix in range(4):
            for iz in range(3):
                st = "BRIDGE" if (ix == 2 and iz == 1) else "NORMAL"
                self.add_edge(f"N_{ix}_{iz}", f"N_{ix}_{iz+1}", 15.0, "primary", f"Bulvar {ix+1}", struct_type=st)
        for iz in range(4):
            for ix in range(3):
                self.add_edge(f"N_{ix}_{iz}", f"N_{ix+1}_{iz}", 14.0, "secondary", f"Cadde {iz+1}")

        for bx in (-120, 0, 120):
            for bz in (-110, 0, 110):
                self.buildings.append((bx, bz, 52, 18 + (abs(bx + bz) % 14), 46))

        self.bounds = (-215.0, 215.0, -200.0, 200.0)
        self.source_label = f"3D HIL SEHRI ({self.center_lat:.4f}, {self.center_lon:.4f})"