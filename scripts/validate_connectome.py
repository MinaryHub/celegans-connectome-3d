#!/usr/bin/env python3
"""
생성된 디지털 커넥톰(public/data/connectome.json 및 data/processed/connectome.graphml)의
스키마 무결성·생물학적 정합성을 검증하는 테스트 스크립트.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JSON_PATH = ROOT / "public" / "data" / "connectome.json"
GRAPHML_PATH = ROOT / "data" / "processed" / "connectome.graphml"


def main() -> None:
    assert JSON_PATH.exists(), f"JSON 파일 없음: {JSON_PATH}"
    assert GRAPHML_PATH.exists(), f"GraphML 파일 없음: {GRAPHML_PATH}"

    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    nodes = data["nodes"]
    edges = data["edges"]
    circuits = data["circuits"]

    neurons = [n for n in nodes if n["kind"] == "neuron"]
    muscles = [n for n in nodes if n["kind"] == "muscle"]

    assert len(neurons) == 302, f"뉴런 수 불일치: {len(neurons)} != 302"
    assert len(muscles) == 95, f"체벽 근육 수 불일치: {len(muscles)} != 95"

    node_ids = {n["id"] for n in nodes}
    assert len(node_ids) == len(nodes), "중복 노드 ID 발견"

    # 좌표 유한성 검증
    for n in nodes:
        for axis in ("x", "y", "z"):
            val = n["position"][axis]
            assert isinstance(val, (int, float)) and math.isfinite(val), f"비정상 좌표: {n['id']} {axis}={val}"

    # 억제성(GABA) 뉴런 수 검증 (C. elegans 표준 26개)
    inhibitory = [n for n in neurons if n["polarity"] == "inhibitory"]
    assert len(inhibitory) == 26, f"GABA 억제성 뉴런 수 불일치: {len(inhibitory)} != 26"

    # 엣지 참조 무결성 및 중복 검사
    seen_edges = set()
    chem_cnt = elec_cnt = nmj_cnt = 0
    for e in edges:
        assert e["source"] in node_ids, f"존재하지 않는 source: {e['source']}"
        assert e["target"] in node_ids, f"존재하지 않는 target: {e['target']}"
        assert e["weight"] > 0, f"가중치 0 이하: {e}"
        key = (e["source"], e["target"], e["type"])
        assert key not in seen_edges, f"중복 엣지 발견: {key}"
        seen_edges.add(key)

        if e["type"] == "chemical":
            chem_cnt += 1
            assert "simplePolarity" in e and "polarityBasis" in e, f"수용체 극성 메타 누락: {e}"
        elif e["type"] == "electrical":
            elec_cnt += 1
            assert e["source"] < e["target"], f"무향 갭 정션 정규화 위반: {e}"
        elif e["type"] == "nmj":
            nmj_cnt += 1
        else:
            raise AssertionError(f"알 수 없는 엣지 타입: {e['type']}")

    assert chem_cnt > 3500, f"화학 시냅스 과소: {chem_cnt}"
    assert elec_cnt > 1000, f"갭 정션 과소: {elec_cnt}"
    assert nmj_cnt > 800, f"NMJ 시냅스 과소: {nmj_cnt}"
    assert data["meta"]["counts"]["receptorMatchedSynapses"] > 500, "수용체 매칭 시냅스 과소"
    assert data["meta"]["counts"]["receptorInhibitorySynapses"] > 100, "수용체 기반 억제 시냅스 과소"

    # 프리셋 회로 자극 뉴런 존재 검증
    for c in circuits:
        for sid in c["stimulate"]:
            assert sid in node_ids, f"프리셋 '{c['id']}'의 뉴런 미존재: {sid}"

    # GraphML 파싱 검증
    tree = ET.parse(GRAPHML_PATH)
    ns = {"g": "http://graphml.graphdrawing.org/xmlns"}
    gml_nodes = tree.getroot().findall(".//g:node", ns)
    gml_edges = tree.getroot().findall(".//g:edge", ns)
    assert len(gml_nodes) == len(nodes), f"GraphML 노드 수 불일치: {len(gml_nodes)}"
    assert len(gml_edges) == len(edges), f"GraphML 엣지 수 불일치: {len(gml_edges)}"

    print(
        f"[PASS] 커넥톰 정합성 검증 통과: 뉴런 {len(neurons)}개(억제성 GABA {len(inhibitory)}개), "
        f"체벽 근육 {len(muscles)}개, 화학 시냅스 {chem_cnt}개, 갭 정션 {elec_cnt}개, NMJ {nmj_cnt}개"
    )


if __name__ == "__main__":
    main()
