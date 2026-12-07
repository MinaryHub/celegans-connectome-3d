/**
 * SynapticPathFinder(최단 시냅스 경로 탐색기) 단위 테스트.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { ConnectomeDataset } from "../src/types/connectome.ts";
import { SynapticPathFinder } from "../src/sim/PathFinder.ts";

const dataPath = resolve(process.cwd(), "public/data/connectome.json");
const dataset = JSON.parse(readFileSync(dataPath, "utf-8")) as ConnectomeDataset;
const pf = new SynapticPathFinder(dataset);

// 1. 전방 촉각 감각뉴런(ALML) -> 후진 운동뉴런(DA1) 경로 탐색
const p1 = pf.findPath("ALML", "DA1", { includeGapJunctions: true, mode: "weighted" });
assert.ok(p1 !== null, "ALML -> DA1 경로를 찾지 못함");
assert.equal(p1.nodes[0], "ALML");
assert.equal(p1.nodes[p1.nodes.length - 1], "DA1");
assert.ok(p1.hops >= 2 && p1.hops <= 5, `비정상 홉 수: ${p1.hops}`);

// 2. 화학 시냅스 전용 탐색 (유해감각 ASHL -> 운동뉴런 VA5)
const p2 = pf.findPath("ASHL", "VA5", { includeGapJunctions: false, mode: "hops" });
assert.ok(p2 !== null, "ASHL -> VA5 화학 전용 경로를 찾지 못함");
assert.ok(p2.steps.every((s) => s.edge.type === "chemical"), "화학 전용 모드에 전기 엣지 혼입");

// 3. 시냅스가 없는 CANL -> AVAL은 null 반환
const p3 = pf.findPath("CANL", "AVAL");
assert.equal(p3, null, "고립 뉴런 CANL에서 경로가 반환됨");

console.log(
  `[PASS] 경로 탐색기 검증 통과: ALML→DA1 (${p1.nodes.join(" → ")}, ${p1.hops}홉, 총 가중치=${p1.totalWeight}), ` +
    `ASHL→VA5 화학전용 (${p2.nodes.join(" → ")})`
);
