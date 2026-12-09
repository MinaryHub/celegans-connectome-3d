#!/usr/bin/env python3
"""
예쁜 꼬마선충(C. elegans) 공개 커넥톰 원천 데이터를 디지털화하여
표준 JSON(connectome.json) 및 GraphML(connectome.graphml)로 변환하는 ETL 스크립트.

원천 데이터(OpenWorm 공식 저장소):
- data/raw/herm_full_edgelist.csv (Cook et al. / OpenWorm 전체 자웅동체 엣지 리스트)
- data/raw/owmeta_cache.json (OpenWorm owmeta 뉴런/근육 메타데이터)
- data/raw/c302_C_Full.net.nml (OpenWorm VirtualWorm 기반 3D 체세포 좌표)
"""

from __future__ import annotations

import csv
import json
import math
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PUBLIC_DATA_DIR = ROOT / "public" / "data"

# 해부학적 인두 신경계(Pharyngeal nervous system) 20개 뉴런
PHARYNGEAL_NEURONS = {
    "I1L", "I1R", "I2L", "I2R", "I3", "I4", "I5", "I6",
    "M1", "M2L", "M2R", "M3L", "M3R", "M4", "M5",
    "MCL", "MCR", "MI", "NSML", "NSMR",
}

# 검증된 대표 행동 신경회로 프리셋
PRESET_CIRCUITS = [
    {
        "id": "anterior-touch",
        "name": "전방 촉각 회피 (Anterior Touch)",
        "description": "전방 기계감각 뉴런(ALML/R, AVM) 자극 → AVD/AVA 개재뉴런을 거쳐 후진 운동 회로로 전파",
        "stimulate": ["ALML", "ALMR", "AVM"],
    },
    {
        "id": "posterior-touch",
        "name": "후방 촉각 전진 (Posterior Touch)",
        "description": "후방 기계감각 뉴런(PLML/R, PVM) 자극 → PVC/AVB 개재뉴런을 거쳐 전진 운동 회로로 전파",
        "stimulate": ["PLML", "PLMR", "PVM"],
    },
    {
        "id": "nociception",
        "name": "유해 자극 회피 (Nociception)",
        "description": "다중 유해감각 뉴런(ASHL/R, ADLL/R) 자극 → AVA/AVD/RIM 회피 반사 회로 활성화",
        "stimulate": ["ASHL", "ASHR", "ADLL", "ADLR"],
    },
    {
        "id": "chemotaxis",
        "name": "화학주성 · 먹이 탐색 (Chemotaxis)",
        "description": "미각·후각 뉴런(ASEL/R, AWCL/R) 자극 → AIY/AIB/AIZ 개재뉴런 탐색 경로",
        "stimulate": ["ASEL", "ASER", "AWCL", "AWCR"],
    },
    {
        "id": "pharyngeal",
        "name": "인두 펌핑 회로 (Pharyngeal)",
        "description": "인두 신경계(I1L/R, MCL/R, M3L/R) 자극 → 독립적 인두 20-뉴런 서브네트워크 활성",
        "stimulate": ["I1L", "I1R", "MCL", "MCR"],
    },
    {
        "id": "locomotion",
        "name": "전진 유영 · 근육 파동 (Locomotion)",
        "description": "전진 지령 개재뉴런(AVBL/R, PVCL/R) 및 운동뉴런(DB1, VB2) 자극 → 등/배 체벽 근육 굽힘 파동",
        "stimulate": ["AVBL", "AVBR", "PVCL", "PVCR", "DB1", "VB2"],
    },
]

# WormBook / Bentley et al. (2016) / Pereira et al. (2015) 기반 신경전달물질-수용체 극성 규칙
RECEPTOR_RULES: dict[str, dict[str, set[str]]] = {
    "GABA": {
        "excitatory": {"EXP-1", "LGC-35"},
        "inhibitory": {"UNC-49", "GAB-1", "LGC-37", "LGC-38", "GBB-1", "GBB-2"},
    },
    "Glutamate": {
        "excitatory": {"GLR-1", "GLR-2", "GLR-3", "GLR-4", "GLR-5", "GLR-6", "GLR-7", "GLR-8", "NMR-1", "NMR-2"},
        "inhibitory": {"AVR-14", "AVR-15", "GLC-1", "GLC-2", "GLC-3", "GLC-4", "MGL-1", "MGL-2", "MGL-3"},
    },
    "Acetylcholine": {
        "excitatory": {
            "ACR-2", "ACR-5", "ACR-8", "ACR-12", "ACR-14", "ACR-15", "ACR-16",
            "ACR-18", "ACR-20", "ACR-23", "DEG-3", "DES-2", "EAT-2", "LEV-1",
            "LEV-8", "UNC-29", "UNC-38", "UNC-63", "GAR-1", "GAR-3",
        },
        "inhibitory": {"ACC-1", "ACC-2", "ACC-3", "ACC-4", "LGC-46", "GAR-2"},
    },
    "Dopamine": {
        "excitatory": {"DOP-1", "DOP-4"},
        "inhibitory": {"DOP-2", "DOP-3", "LGC-53"},
    },
    "Serotonin": {
        "excitatory": {"SER-1", "SER-5", "SER-7"},
        "inhibitory": {"MOD-1", "SER-4"},
    },
    "Tyramine": {
        "excitatory": {"TYRA-2", "TYRA-3"},
        "inhibitory": {"LGC-55", "SER-2"},
    },
    "Octopamine": {
        "excitatory": {"SER-3", "SER-6"},
        "inhibitory": {"OCTR-1"},
    },
}


def resolve_chemical_polarity(
    src_nts: list[str],
    dst_receptors: list[str],
    simple_polarity: str,
) -> tuple[str, str]:
    """시냅스전 신경전달물질과 시냅스후 수용체 발현을 대조하여 정밀 극성과 근거를 산출."""
    rec_set = set(dst_receptors)
    exc_hits: list[str] = []
    inh_hits: list[str] = []

    for nt in src_nts:
        rule = RECEPTOR_RULES.get(nt)
        if not rule:
            continue
        for r in sorted(rec_set & rule["excitatory"]):
            exc_hits.append(f"{nt}:{r}")
        for r in sorted(rec_set & rule["inhibitory"]):
            inh_hits.append(f"{nt}:{r}")

    if inh_hits and not exc_hits:
        return "inhibitory", f"receptor({inh_hits[0]})"
    if exc_hits and not inh_hits:
        return "excitatory", f"receptor({exc_hits[0]})"
    if inh_hits and exc_hits:
        if len(inh_hits) > len(exc_hits):
            return "inhibitory", f"receptor_mixed({inh_hits[0]})"
        return "excitatory", f"receptor_mixed({exc_hits[0]})"

    if simple_polarity == "inhibitory":
        return "inhibitory", "nt_default(GABA)"
    return "excitatory", f"nt_default({src_nts[0]})" if src_nts else "nt_default"


def normalize_entity_id(raw_id: str, neurons: set[str], muscles: set[str]) -> str:
    """edgelist의 zero-padded 뉴런 ID 및 체벽근육 표기를 owmeta/NeuroML 표준 ID로 정규화."""
    s = raw_id.strip()
    if s in neurons or s in muscles:
        return s

    # 예: AS01 -> AS1, DA02 -> DA2, VA09 -> VA9
    m_neuron = re.match(r"^([A-Za-z]+)0(\d+)$", s)
    if m_neuron:
        cand = f"{m_neuron.group(1)}{m_neuron.group(2)}"
        if cand in neurons:
            return cand

    # 예: dBWML1 -> MDL01, vBWMR12 -> MVR12
    m_muscle = re.match(r"^([dv])BWM([LR])(\d+)$", s)
    if m_muscle:
        dv = "D" if m_muscle.group(1) == "d" else "V"
        lr = m_muscle.group(2)
        num = int(m_muscle.group(3))
        cand = f"M{dv}{lr}{num:02d}"
        if cand in muscles:
            return cand

    return s


def pick_primary_role(roles: list[str], neuron_id: str) -> str:
    """복수 역할을 가진 뉴런에 대해 시각화 기본 색상/그룹용 대표 역할을 결정."""
    if neuron_id in PHARYNGEAL_NEURONS:
        return "pharyngeal"
    if "sensory" in roles:
        return "sensory"
    if "motor" in roles:
        return "motor"
    if "interneuron" in roles:
        return "interneuron"
    return "unknown"


def load_neuroml_positions(nml_path: Path) -> dict[str, tuple[float, float, float]]:
    """OpenWorm c302 NeuroML 파일에서 각 population의 3D 체세포 좌표를 추출."""
    tree = ET.parse(nml_path)
    ns = {"nml": "http://www.neuroml.org/schema/neuroml2"}
    positions: dict[str, tuple[float, float, float]] = {}
    for pop in tree.getroot().findall(".//nml:population", ns):
        pop_id = pop.attrib["id"]
        loc = pop.find(".//nml:location", ns)
        if loc is not None:
            positions[pop_id] = (
                float(loc.attrib["x"]),
                float(loc.attrib["y"]),
                float(loc.attrib["z"]),
            )
    return positions


def write_graphml(nodes: list[dict], edges: list[dict], out_path: Path) -> None:
    """표준 그래프 분석 도구(NetworkX, Gephi, Cytoscape)용 GraphML 파일 생성."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gml = ET.Element(
        "graphml",
        attrib={
            "xmlns": "http://graphml.graphdrawing.org/xmlns",
        },
    )

    node_keys = [
        ("kind", "string"),
        ("primaryRole", "string"),
        ("system", "string"),
        ("polarity", "string"),
        ("neurotransmitters", "string"),
        ("x", "double"),
        ("y", "double"),
        ("z", "double"),
    ]
    edge_keys = [
        ("type", "string"),
        ("weight", "int"),
        ("polarity", "string"),
    ]

    for name, attr_type in node_keys:
        ET.SubElement(
            gml, "key", id=f"n_{name}", attrib={"for": "node", "attr.name": name, "attr.type": attr_type}
        )
    for name, attr_type in edge_keys:
        ET.SubElement(
            gml, "key", id=f"e_{name}", attrib={"for": "edge", "attr.name": name, "attr.type": attr_type}
        )

    graph = ET.SubElement(gml, "graph", id="celegans_connectome", edgedefault="directed")

    for n in nodes:
        ne = ET.SubElement(graph, "node", id=n["id"])
        vals = {
            "kind": n["kind"],
            "primaryRole": n["primaryRole"],
            "system": n["system"],
            "polarity": n["polarity"],
            "neurotransmitters": ",".join(n["neurotransmitters"]),
            "x": str(n["position"]["x"]),
            "y": str(n["position"]["y"]),
            "z": str(n["position"]["z"]),
        }
        for k, v in vals.items():
            d = ET.SubElement(ne, "data", key=f"n_{k}")
            d.text = v

    for idx, e in enumerate(edges):
        ee = ET.SubElement(graph, "edge", id=f"e{idx}", source=e["source"], target=e["target"])
        for k in ("type", "weight", "polarity"):
            d = ET.SubElement(ee, "data", key=f"e_{k}")
            d.text = str(e[k])

    tree = ET.ElementTree(gml)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=True)


def worm_radius_at_u(u: float) -> float:
    """정규화 전후 위치 u ∈ [0, 1]에서의 큐티클 외피 반경 (ConnectomeScene.wormRadiusAtU와 동일 기준)."""
    cu = max(0.0, min(1.0, u))
    taper_head = math.sin(min(1.0, cu * 4.5) * (math.pi / 2.0)) ** 0.65
    taper_tail = math.sin(min(1.0, (1.0 - cu) * 3.8) * (math.pi / 2.0)) ** 0.8
    return max(0.35, 10.5 * taper_head * taper_tail)


def _gauss_smooth(pts: list[tuple[float, float, float]], y_eval: float, sigma: float) -> float:
    num = 0.0
    den = 0.0
    for py, pz, w in pts:
        d = (y_eval - py) / sigma
        k = w * math.exp(-0.5 * d * d)
        num += k * pz
        den += k
    return num / max(1e-12, den)


def _loess_eval(pts: list[tuple[float, float, float]], y_eval: float, sigma: float) -> float:
    """경계 편향 없는 국소 선형 가우시안 회귀(LOESS)로 S자 곡선 중심선 평가."""
    s0 = s1 = s2 = sy = sxy = 0.0
    for py, pz, w in pts:
        d = (py - y_eval) / sigma
        k = w * math.exp(-0.5 * d * d)
        dx = py - y_eval
        s0 += k
        s1 += k * dx
        s2 += k * dx * dx
        sy += k * pz
        sxy += k * dx * pz
    det = s0 * s2 - s1 * s1
    if abs(det) < 1e-12:
        return sy / max(1e-12, s0)
    return (s2 * sy - s1 * sxy) / det


def compute_straightened_neuron_positions(
    neurons: set[str],
    raw_positions: dict[str, tuple[float, float, float]],
    scale: float = 0.2,
) -> dict[str, dict[str, float]]:
    """
    OpenWorm VirtualWorm(c302_C_Full.net.nml)의 원천 3D 좌표는 이미 S자로 구부러진 기어가는 자세이므로,
    해부학적 중심선(인두 중심 + 머리 등/배 쌍 중앙 + 몸통 배쪽 신경삭 법선 보정 + 꼬리 신경절)을
    LOESS 곡선으로 추출한 뒤 호길이·직교 법선 투영(Frenet straightening)으로 일직선 휴식 자세로 정규화.
    """
    # 1. 좌/우 대칭 쌍(99쌍)으로부터 정확한 정중면(raw_x 중심) 산출
    lr_mids = [
        0.5 * (raw_positions[nid][0] + raw_positions[nid[:-1] + "R"][0])
        for nid in neurons
        if nid.endswith("L") and (nid[:-1] + "R") in neurons
    ]
    center_raw_x = sum(lr_mids) / len(lr_mids) if lr_mids else 0.0

    # 2. 해부학적 중심선 앵커 수집: (raw_y, raw_z_center, weight)
    anchors: list[tuple[float, float, float]] = []

    # (a) 인두 20개 뉴런은 머리 전방의 해부학적 중심축을 직접 정의
    for nid in PHARYNGEAL_NEURONS:
        if nid in raw_positions:
            _, ry, rz = raw_positions[nid]
            anchors.append((ry, rz, 2.5))

    # (b) 머리 체성 신경의 등/배 대칭 쌍 중앙점
    for nid in neurons:
        if nid.endswith("DL") and (nid[:-2] + "VL") in neurons:
            _, y1, z1 = raw_positions[nid]
            _, y2, z2 = raw_positions[nid[:-2] + "VL"]
            if y1 < -240.0:
                anchors.append((0.5 * (y1 + y2), 0.5 * (z1 + z2), 2.0))
        elif nid.endswith("DR") and (nid[:-2] + "VR") in neurons:
            _, y1, z1 = raw_positions[nid]
            _, y2, z2 = raw_positions[nid[:-2] + "VR"]
            if y1 < -240.0:
                anchors.append((0.5 * (y1 + y2), 0.5 * (z1 + z2), 2.0))

    # (c) 몸통 배쪽 신경삭(VNC) 운동 뉴런에서 등쪽 법선 방향(+22.5 µm, 꼬리쪽으로 감쇠)으로 중심선 복원
    vnc_prefixes = ("VA", "VB", "VC", "VD", "DA", "DB", "DD", "AS")
    vnc_ids = sorted(
        (nid for nid in neurons if any(nid.startswith(p) and nid[len(p):].isdigit() for p in vnc_prefixes)),
        key=lambda nid: raw_positions[nid][1],
    )
    vnc_pts = [(raw_positions[nid][1], raw_positions[nid][2], 1.0) for nid in vnc_ids]
    for nid in vnc_ids:
        _, ry, rz = raw_positions[nid]
        if -240.0 <= ry <= 365.0:
            z_m = _gauss_smooth(vnc_pts, ry - 5.0, sigma=26.0)
            z_p = _gauss_smooth(vnc_pts, ry + 5.0, sigma=26.0)
            slope = (z_p - z_m) / 10.0
            inv_len = 1.0 / math.hypot(slope, 1.0)
            u_tail = max(0.0, (ry - 300.0) / 80.0)
            offset = 22.5 * (1.0 - 0.65 * min(1.0, u_tail))
            anchors.append((ry - slope * inv_len * offset, rz + inv_len * offset, 1.5))

    # (d) 꼬리 신경절
    for nid in neurons:
        _, ry, rz = raw_positions[nid]
        if ry >= 375.0:
            anchors.append((ry, rz, 1.0))

    # 3. 301-샘플 LOESS 중심선 및 누적 호길이(s) 계산
    raw_ys = [raw_positions[nid][1] for nid in neurons]
    y_min_c = min(raw_ys) - 15.0
    y_max_c = max(raw_ys) + 15.0
    n_samp = 301
    curve = [
        (
            y_min_c + (y_max_c - y_min_c) * i / (n_samp - 1),
            _loess_eval(anchors, y_min_c + (y_max_c - y_min_c) * i / (n_samp - 1), sigma=20.0),
        )
        for i in range(n_samp)
    ]
    arc_s = [0.0]
    for i in range(1, n_samp):
        arc_s.append(arc_s[-1] + math.hypot(curve[i][0] - curve[i - 1][0], curve[i][1] - curve[i - 1][1]))

    def project(ry: float, rz: float) -> tuple[float, float]:
        best_dist2 = 1e18
        best_s = 0.0
        best_d = 0.0
        for i in range(n_samp - 1):
            y0, z0 = curve[i]
            y1, z1 = curve[i + 1]
            vy = y1 - y0
            vz = z1 - z0
            seg_l2 = vy * vy + vz * vz
            t = max(0.0, min(1.0, ((ry - y0) * vy + (rz - z0) * vz) / max(1e-12, seg_l2)))
            py = y0 + t * vy
            pz = z0 + t * vz
            dist2 = (ry - py) ** 2 + (rz - pz) ** 2
            if dist2 < best_dist2:
                best_dist2 = dist2
                seg_l = math.sqrt(seg_l2)
                best_s = arc_s[i] + t * seg_l
                best_d = ((ry - py) * (-vz) + (rz - pz) * vy) / seg_l
        return best_s, best_d

    # 4. 모든 302 뉴런을 직교 호길이 좌표계로 사상 (sceneX=전후, sceneY=배-등, sceneZ=좌-우)
    projected: dict[str, tuple[float, float, float]] = {}
    for nid in neurons:
        rx, ry, rz = raw_positions[nid]
        s, d = project(ry, rz)
        projected[nid] = (s, d, rx - center_raw_x)

    all_s = [v[0] for v in projected.values()]
    mid_s = 0.5 * (min(all_s) + max(all_s))
    return {
        nid: {
            "x": round((s - mid_s) * scale, 3),
            "y": round(d * scale, 3),
            "z": round(lx * scale, 3),
        }
        for nid, (s, d, lx) in projected.items()
    }


def main() -> None:
    owmeta_path = RAW_DIR / "owmeta_cache.json"
    nml_path = RAW_DIR / "c302_C_Full.net.nml"
    edgelist_path = RAW_DIR / "herm_full_edgelist.csv"

    for p in (owmeta_path, nml_path, edgelist_path):
        if not p.exists():
            raise FileNotFoundError(f"필수 원천 파일 누락: {p}")

    ow = json.loads(owmeta_path.read_text(encoding="utf-8"))
    neuron_info: dict[str, list] = ow["neuron_info"]
    muscle_info: dict[str, list] = ow["muscle_info"]
    neurons = set(neuron_info.keys())
    muscles = set(muscle_info.keys())

    raw_positions = load_neuroml_positions(nml_path)

    # Three.js 씬 스케일: 선충 전장(~765 µm 호길이)을 약 153 world units로 정규화 (1 unit = 5 µm)
    scale = 0.2
    straight_neuron_pos = compute_straightened_neuron_positions(neurons, raw_positions, scale=scale)
    min_nx = min(p["x"] for p in straight_neuron_pos.values())
    max_nx = max(p["x"] for p in straight_neuron_pos.values())
    head_x = min_nx - 8.0
    tail_x = max_nx + 10.0
    body_len = tail_x - head_x

    # 1. 노드 구축 (뉴런 302 + 체벽 근육 95)
    polarity_map: dict[str, str] = {}
    nodes: list[dict] = []

    for nid in sorted(neurons):
        info = neuron_info[nid]
        roles = sorted(info[1]) if info[1] else ["unknown"]
        receptors = sorted(info[2]) if info[2] else []
        neurotransmitters = sorted(info[3]) if info[3] else []
        # OpenWorm c302 표준: GABA 뉴런은 억제성(inhibitory), 그 외는 흥분성(excitatory)
        polarity = "inhibitory" if "GABA" in neurotransmitters else "excitatory"
        polarity_map[nid] = polarity
        rx, ry, rz = raw_positions[nid]

        nodes.append(
            {
                "id": nid,
                "kind": "neuron",
                "primaryRole": pick_primary_role(roles, nid),
                "roles": roles,
                "system": "pharyngeal" if nid in PHARYNGEAL_NEURONS else "somatic",
                "neurotransmitters": neurotransmitters,
                "receptors": receptors,
                "polarity": polarity,
                "position": straight_neuron_pos[nid],
                "rawPosition": {"x": round(rx, 3), "y": round(ry, 3), "z": round(rz, 3)},
                "inDegree": 0,
                "outDegree": 0,
                "gapDegree": 0,
                "nmjDegree": 0,
            }
        )

    muscle_raw_ys = [raw_positions[mid][1] for mid in muscles]
    m_min_y = min(muscle_raw_ys)
    m_max_y = max(muscle_raw_ys)
    m_span_y = max(1e-6, m_max_y - m_min_y)

    for mid in sorted(muscles):
        rx, ry, rz = raw_positions[mid]
        quadrant = mid[1:3]  # DL, DR, VL, VR
        # 4분면 체벽 근육을 직선화된 몸통 전후 범위 및 큐티클 내벽 반경(78%)에 해부학적으로 정합 배치
        frac = (ry - m_min_y) / m_span_y
        sx = (min_nx + 4.0) + frac * ((max_nx - 3.0) - (min_nx + 4.0))
        u_body = (sx - head_x) / body_len
        r_wall = worm_radius_at_u(u_body) * 0.78
        sign_y = 1.0 if quadrant[0] == "D" else -1.0
        sign_z = 1.0 if quadrant[1] == "L" else -1.0
        diag = math.sqrt(0.5)
        nodes.append(
            {
                "id": mid,
                "kind": "muscle",
                "primaryRole": "muscle",
                "roles": ["body_wall_muscle", quadrant],
                "system": "muscular",
                "neurotransmitters": [],
                "receptors": [],
                "polarity": "target",
                "position": {
                    "x": round(sx, 3),
                    "y": round(sign_y * r_wall * diag, 3),
                    "z": round(sign_z * r_wall * diag, 3),
                },
                "rawPosition": {"x": round(rx, 3), "y": round(ry, 3), "z": round(rz, 3)},
                "inDegree": 0,
                "outDegree": 0,
                "gapDegree": 0,
                "nmjDegree": 0,
            }
        )

    node_by_id = {n["id"]: n for n in nodes}

    # 2. 엣지 파싱 및 정규화
    chemical_weights: dict[tuple[str, str], int] = defaultdict(int)
    electrical_pairs: dict[tuple[str, str], list[int]] = defaultdict(list)
    nmj_weights: dict[tuple[str, str], int] = defaultdict(int)
    skipped_non_entity_rows = 0

    with edgelist_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            u = normalize_entity_id(row["Source"], neurons, muscles)
            v = normalize_entity_id(row["Target"], neurons, muscles)
            w = int(round(float(row["Weight"])))
            edge_type = row["Type"].strip().lower()

            if w <= 0:
                continue

            if u in neurons and v in neurons:
                if edge_type == "chemical":
                    chemical_weights[(u, v)] += w
                elif edge_type == "electrical":
                    if u == v:
                        continue
                    key = (u, v) if u < v else (v, u)
                    electrical_pairs[key].append(w)
            elif u in neurons and v in muscles:
                nmj_weights[(u, v)] += w
            else:
                skipped_non_entity_rows += 1

    edges: list[dict] = []

    for (u, v), w in sorted(chemical_weights.items()):
        simple_pol = polarity_map.get(u, "excitatory")
        pol, basis = resolve_chemical_polarity(
            node_by_id[u]["neurotransmitters"],
            node_by_id[v]["receptors"],
            simple_pol,
        )
        edges.append(
            {
                "source": u,
                "target": v,
                "type": "chemical",
                "weight": w,
                "polarity": pol,
                "simplePolarity": simple_pol,
                "polarityBasis": basis,
            }
        )
        node_by_id[u]["outDegree"] += 1
        node_by_id[v]["inDegree"] += 1

    for (u, v), ws in sorted(electrical_pairs.items()):
        # 대칭으로 두 번 기재된 전기 시냅스는 평균 반올림으로 단일 무향 엣지로 통합
        w = max(1, int(round(sum(ws) / len(ws))))
        edges.append(
            {
                "source": u,
                "target": v,
                "type": "electrical",
                "weight": w,
                "polarity": "bidirectional",
                "simplePolarity": "bidirectional",
                "polarityBasis": "gap_junction",
            }
        )
        node_by_id[u]["gapDegree"] += 1
        node_by_id[v]["gapDegree"] += 1

    for (u, v), w in sorted(nmj_weights.items()):
        pol = polarity_map.get(u, "excitatory")
        edges.append(
            {
                "source": u,
                "target": v,
                "type": "nmj",
                "weight": w,
                "polarity": pol,
                "simplePolarity": pol,
                "polarityBasis": "nmj_gaba" if pol == "inhibitory" else "nmj_ach",
            }
        )
        node_by_id[u]["nmjDegree"] += 1
        node_by_id[v]["inDegree"] += 1

    # 통계 집계
    role_counts: dict[str, int] = defaultdict(int)
    for n in nodes:
        if n["kind"] == "neuron":
            role_counts[n["primaryRole"]] += 1

    chem_count = sum(1 for e in edges if e["type"] == "chemical")
    elec_count = sum(1 for e in edges if e["type"] == "electrical")
    nmj_count = sum(1 for e in edges if e["type"] == "nmj")
    receptor_matched = sum(
        1 for e in edges if e["type"] == "chemical" and e["polarityBasis"].startswith("receptor")
    )
    receptor_inhibitory = sum(
        1
        for e in edges
        if e["type"] == "chemical" and e["polarity"] == "inhibitory" and e["polarityBasis"].startswith("receptor")
    )
    total_chem_inhibitory = sum(
        1 for e in edges if e["type"] == "chemical" and e["polarity"] == "inhibitory"
    )
    max_weight = max((e["weight"] for e in edges), default=1)

    payload = {
        "meta": {
            "species": "Caenorhabditis elegans",
            "sex": "hermaphrodite",
            "sources": [
                "OpenWorm CElegansNeuroML (herm_full_edgelist.csv)",
                "OpenWorm c302 (owmeta_cache.json, c302_C_Full.net.nml)",
            ],
            "coordinateUnits": "micrometers (rawPosition), 1 scene unit = 5 micrometers",
            "axisMapping": "sceneX=anterior-posterior (centerline-straightened arc-length), sceneY=ventral-dorsal, sceneZ=left-right",
            "polarityAssumption": "Receptor-aware polarity (GluCl, ACh Cl-/Gi, DA/5-HT/TA inhibitory receptors & EXP-1 excitatory GABA) with toggleable GABA-only fallback.",
            "counts": {
                "neurons": len(neurons),
                "muscles": len(muscles),
                "chemicalSynapses": chem_count,
                "gapJunctions": elec_count,
                "nmjSynapses": nmj_count,
                "totalEdges": len(edges),
                "receptorMatchedSynapses": receptor_matched,
                "receptorInhibitorySynapses": receptor_inhibitory,
                "totalChemicalInhibitory": total_chem_inhibitory,
                "skippedNonSomaticOrganRows": skipped_non_entity_rows,
                "maxEdgeWeight": max_weight,
                "neuronRoles": dict(sorted(role_counts.items())),
            },
        },
        "nodes": nodes,
        "edges": edges,
        "circuits": PRESET_CIRCUITS,
    }

    PUBLIC_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    json_out = PUBLIC_DATA_DIR / "connectome.json"
    json_out.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # 사람이 읽기 쉬운 요약 통계 및 GraphML 저장
    graphml_out = PROCESSED_DIR / "connectome.graphml"
    write_graphml(nodes, edges, graphml_out)

    print(f"디지털화 완료: {json_out} ({json_out.stat().st_size / 1024:.1f} KB)")
    print(f"GraphML 내보내기 완료: {graphml_out} ({graphml_out.stat().st_size / 1024:.1f} KB)")
    print("요약 통계:", json.dumps(payload["meta"]["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
