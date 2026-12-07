/**
 * ConnectomeSimulator의 생물학적 신호 전파(감각 -> 개재 -> 운동 -> 근육)와
 * GABA 억제성 감쇠 및 수치 안정성(NaN/폭주 없음)을 검증하는 테스트 스크립트.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { ConnectomeDataset } from "../src/types/connectome.ts";
import { ConnectomeSimulator } from "../src/sim/ConnectomeSimulator.ts";

const dataPath = resolve(process.cwd(), "public/data/connectome.json");
const dataset = JSON.parse(readFileSync(dataPath, "utf-8")) as ConnectomeDataset;

const sim = new ConnectomeSimulator(dataset);

// 1. 전방 촉각 회피 회로(ALML, ALMR, AVM) 자극 -> AVD/AVA 개재뉴런으로 전파 피크 검증
sim.stimulate(["ALML", "ALMR", "AVM"], 2.1, 0.9, true);

const avaIdx = sim.indexById.get("AVAL")!;
const avdIdx = sim.indexById.get("AVDL")!;
let peakAvd = 0;
let peakAva = 0;
let peakActive = 0;

for (let i = 0; i < 120; i++) {
  sim.step(1 / 60); // 2.0초 동안 파동 전파 관찰
  peakAvd = Math.max(peakAvd, sim.activity[avdIdx]);
  peakAva = Math.max(peakAva, sim.activity[avaIdx]);
  peakActive = Math.max(peakActive, sim.getTelemetry().activeCount);
}

assert.ok(peakAvd > 0.15, `AVDL 개재뉴런으로 신호가 충분히 전파되지 않음: peak=${peakAvd}`);
assert.ok(peakAva > 0.12, `AVAL 지령 개재뉴런으로 신호가 충분히 전파되지 않음: peak=${peakAva}`);
assert.ok(peakActive >= 12, `네트워크 전파 범위 과소: peakActive=${peakActive}`);

// 2. 모든 노드 수치 안정성 검증 (NaN / 범위 초과 없음)
for (let i = 0; i < sim.nodes.length; i++) {
  const v = sim.potential[i];
  const a = sim.activity[i];
  assert.ok(Number.isFinite(v) && v >= -0.6 && v <= 1.5, `비정상 막전위: ${sim.nodes[i].id}=${v}`);
  assert.ok(Number.isFinite(a) && a >= 0 && a <= 1.0, `비정상 활성도: ${sim.nodes[i].id}=${a}`);
}

// 3. 자극 중단 후 감쇠(안정화) 검증
for (let i = 0; i < 360; i++) {
  sim.step(1 / 60); // 추가 6초 경과
}
const telAfterDecay = sim.getTelemetry();
assert.ok(
  telAfterDecay.meanActivity < 0.25,
  `자극 종료 후 네트워크가 과도하게 폭주 상태로 유지됨: meanActivity=${telAfterDecay.meanActivity}`
);

// 4. 수용체 정밀 극성 ON vs OFF 동작 차이 검증
const simRec = new ConnectomeSimulator(dataset);
const simSimple = new ConnectomeSimulator(dataset);
simRec.params.useReceptorPolarity = true;
simSimple.params.useReceptorPolarity = false;
simRec.stimulate(["ASHL", "ASHR", "ADLL", "ADLR"], 2.1, 0.9, true);
simSimple.stimulate(["ASHL", "ASHR", "ADLL", "ADLR"], 2.1, 0.9, true);
for (let i = 0; i < 90; i++) {
  simRec.step(1 / 60);
  simSimple.step(1 / 60);
}
let maxPolDiff = 0;
for (let i = 0; i < simRec.nodes.length; i++) {
  maxPolDiff = Math.max(maxPolDiff, Math.abs(simRec.activity[i] - simSimple.activity[i]));
}
assert.ok(maxPolDiff > 0.01, `수용체 정밀 극성 ON/OFF 간 활성 차이가 감지되지 않음: maxDiff=${maxPolDiff}`);

// 5. 전진 운동 회로 자극 -> 24-체절 체벽 근육 파동 및 굽힘 곡률 검증
const simLoco = new ConnectomeSimulator(dataset);
simLoco.stimulate(["AVBL", "AVBR", "PVCL", "PVCR", "DB1", "VB2"], 2.2, 1.0, true);
let peakMuscleAct = 0;
let peakCurvature = 0;
for (let i = 0; i < 120; i++) {
  simLoco.step(1 / 60);
  for (let s = 0; s < 24; s++) {
    peakMuscleAct = Math.max(peakMuscleAct, simLoco.dorsalMuscleWave[s], simLoco.ventralMuscleWave[s]);
    peakCurvature = Math.max(peakCurvature, Math.abs(simLoco.segmentCurvature[s]));
  }
}
assert.ok(peakMuscleAct > 0.08, `체벽 근육 파동이 충분히 구동되지 않음: peakMuscleAct=${peakMuscleAct}`);
assert.ok(peakCurvature > 0.02 && Number.isFinite(peakCurvature), `체형 굽힘 곡률 비정상: peakCurvature=${peakCurvature}`);

// 6. 리셋 검증
sim.reset();
assert.equal(sim.getTelemetry().activeCount, 0);
assert.equal(sim.simTime, 0);

console.log(
  `[PASS] 시뮬레이터 검증 통과: AVDL=${peakAvd.toFixed(2)}, AVAL=${peakAva.toFixed(2)}, ` +
    `수용체 극성 차이 Δ=${maxPolDiff.toFixed(3)}, 근육 파동 피크=${peakMuscleAct.toFixed(2)}, 곡률=${peakCurvature.toFixed(3)}, ` +
    `감쇠 후 평균 활성=${telAfterDecay.meanActivity.toFixed(4)}`
);
