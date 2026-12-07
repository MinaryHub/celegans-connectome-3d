import type { ConnectomeDataset, ConnectomeEdge, ConnectomeNode, SimParams } from "../types/connectome.ts";

interface CompiledChemicalEdge {
  edgeIdx: number;
  src: number;
  dst: number;
  normWeight: number;
  isReceptorInhibitory: boolean;
  isSimpleInhibitory: boolean;
}

interface CompiledMuscleSlot {
  nodeIdx: number;
  segment: number; // 0..23 (전방 -> 후방)
  isDorsal: boolean;
}

interface CompiledGapEdge {
  edgeIdx: number;
  a: number;
  b: number;
  normWeight: number;
}

/**
 * C. elegans 연속 등급 전위(Graded-Potential) 기반 커넥톰 신호 전파 시뮬레이터.
 *
 * 생물학적 근거:
 * - C. elegans 뉴런 대부분은 고전적 all-or-none 활동전위 대신 연속적 등급 전위로 신호를 전달함.
 * - 화학 시냅스(Chemical): 단방향, GABA 뉴런은 억제(-inhibitionScale), 그 외는 흥분(+1),
 *   시냅스 수(weight)는 log(1 + w) 스케일로 정규화하여 허브 과포화를 방지.
 * - 갭 정션(Gap Junction): 양방향 전기적 확산 결합 g * (V_other - V_self).
 * - NMJ: 운동 뉴런에서 체벽 근육으로의 단방향 구동.
 */
export class ConnectomeSimulator {
  public readonly nodes: ConnectomeNode[];
  public readonly edges: ConnectomeEdge[];
  public readonly indexById: Map<string, number>;
  public readonly neuronIndices: number[];

  /** 내부 막전위 상태 ([-0.6, 1.5]) */
  public readonly potential: Float32Array;
  /** 생물학적 피로/적응 변수 (Adaptation / Refractory, [0, 1]) — 폭주 방지 및 파동/진동 생성 */
  private readonly adaptation: Float32Array;
  /** 정규화 출력 활성도 ([0, 1]) — 시냅스 방출률 및 시각화 기준값 */
  public readonly activity: Float32Array;
  /** 각 엣지의 실시간 신호 흐름 강도 ([0, 1]) */
  public readonly edgeFlow: Float32Array;
  /** 24개 체절별 등쪽(Dorsal) 체벽 근육 평균 활성도 ([0, 1]) */
  public readonly dorsalMuscleWave = new Float32Array(24);
  /** 24개 체절별 배쪽(Ventral) 체벽 근육 평균 활성도 ([0, 1]) */
  public readonly ventralMuscleWave = new Float32Array(24);
  /** 24개 체절별 점탄성 굽힘 곡률 (등 수축 > 배 수축이면 양수) */
  public readonly segmentCurvature = new Float32Array(24);
  private readonly muscleSlots: CompiledMuscleSlot[] = [];
  /** 일회성 펄스 자극의 남은 지속 시간(초) */
  private readonly pulseRemaining: Float32Array;
  /** 일회성 펄스 자극 세기 */
  private readonly pulseStrength: Float32Array;
  /** 지속 자극 대상 인덱스 집합 */
  private sustainedTargets: Set<number> = new Set();

  /** 선택 뉴런 시계열 스파크라인용 링버퍼 */
  private readonly historyLength = 120;
  private readonly history: Float32Array[];
  private historyCursor = 0;

  private readonly chemicalEdges: CompiledChemicalEdge[] = [];
  private readonly gapEdges: CompiledGapEdge[] = [];
  private readonly nmjEdges: CompiledChemicalEdge[] = [];
  /** 시냅스 항상성 정규화(노드별 입력 차수 보정) 계수 */
  private readonly inNormFactor: Float32Array;
  private readonly nextPotential: Float32Array;

  public params: SimParams = {
    chemicalGain: 1.45,
    gapGain: 0.6,
    inhibitionScale: 1.25,
    decayRate: 1.35,
    sustainedStimulus: false,
    useReceptorPolarity: true,
  };

  public simTime = 0;
  public running = true;

  constructor(dataset: ConnectomeDataset) {
    this.nodes = dataset.nodes;
    this.edges = dataset.edges;
    this.indexById = new Map();
    this.neuronIndices = [];

    const n = this.nodes.length;
    for (let i = 0; i < n; i++) {
      const node = this.nodes[i];
      this.indexById.set(node.id, i);
      if (node.kind === "neuron") {
        this.neuronIndices.push(i);
      } else {
        // 예: MDL01 -> segment 0, dorsal=true / MVR24 -> segment 23, dorsal=false
        const segNum = parseInt(node.id.slice(3), 10);
        if (Number.isFinite(segNum) && segNum >= 1 && segNum <= 24) {
          this.muscleSlots.push({
            nodeIdx: i,
            segment: segNum - 1,
            isDorsal: node.id[1] === "D",
          });
        }
      }
    }

    this.potential = new Float32Array(n);
    this.adaptation = new Float32Array(n);
    this.nextPotential = new Float32Array(n);
    this.inNormFactor = new Float32Array(n);
    this.activity = new Float32Array(n);
    this.edgeFlow = new Float32Array(this.edges.length);
    this.pulseRemaining = new Float32Array(n);
    this.pulseStrength = new Float32Array(n);
    this.history = Array.from({ length: n }, () => new Float32Array(this.historyLength));

    // 시냅스 가중치 로그 정규화 기준값 (weight=12 일 때 ~1.0 근방)
    const logRef = Math.log1p(12);
    const inWeightSum = new Float32Array(n);

    for (let eIdx = 0; eIdx < this.edges.length; eIdx++) {
      const e = this.edges[eIdx];
      const src = this.indexById.get(e.source);
      const dst = this.indexById.get(e.target);
      if (src === undefined || dst === undefined) continue;

      const normWeight = Math.log1p(e.weight) / logRef;
      if (e.type === "chemical") {
        this.chemicalEdges.push({
          edgeIdx: eIdx,
          src,
          dst,
          normWeight,
          isReceptorInhibitory: e.polarity === "inhibitory",
          isSimpleInhibitory: (e.simplePolarity ?? e.polarity) === "inhibitory",
        });
        inWeightSum[dst] += normWeight;
      } else if (e.type === "electrical") {
        this.gapEdges.push({
          edgeIdx: eIdx,
          a: src,
          b: dst,
          normWeight,
        });
      } else if (e.type === "nmj") {
        this.nmjEdges.push({
          edgeIdx: eIdx,
          src,
          dst,
          normWeight,
          isReceptorInhibitory: e.polarity === "inhibitory",
          isSimpleInhibitory: (e.simplePolarity ?? e.polarity) === "inhibitory",
        });
        inWeightSum[dst] += normWeight;
      }
    }

    // 제곱근 차수 정규화: 소수 감각 입력의 민감도와 허브 안정성의 균형 유지
    for (let i = 0; i < n; i++) {
      this.inNormFactor[i] = 1.0 / (1.0 + Math.sqrt(inWeightSum[i]));
    }
  }

  /** 지정된 뉴런 집합에 자극 주입 */
  public stimulate(ids: string[], strength = 1.6, durationSec = 0.75, replaceSustained = true): void {
    if (replaceSustained) {
      this.sustainedTargets.clear();
    }
    for (const id of ids) {
      const idx = this.indexById.get(id);
      if (idx === undefined) continue;
      this.pulseStrength[idx] = Math.max(this.pulseStrength[idx], strength);
      this.pulseRemaining[idx] = Math.max(this.pulseRemaining[idx], durationSec);
      this.potential[idx] = Math.max(this.potential[idx], 0.85);
      this.activity[idx] = this.activation(this.potential[idx]);
      this.sustainedTargets.add(idx);
    }
  }

  /** 모든 막전위 및 자극 상태 초기화 */
  public reset(): void {
    this.potential.fill(0);
    this.adaptation.fill(0);
    this.nextPotential.fill(0);
    this.activity.fill(0);
    this.edgeFlow.fill(0);
    this.dorsalMuscleWave.fill(0);
    this.ventralMuscleWave.fill(0);
    this.segmentCurvature.fill(0);
    this.pulseRemaining.fill(0);
    this.pulseStrength.fill(0);
    this.sustainedTargets.clear();
    for (const buf of this.history) {
      buf.fill(0);
    }
    this.simTime = 0;
  }

  /** 비선형 포화 활성화 함수: 임계값(0.04) 이하에서는 시냅스 방출 억제, 양수 전위에서 부드럽게 포화 */
  private activation(v: number): number {
    if (v <= 0.04) return 0;
    return Math.tanh((v - 0.04) * 1.25);
  }

  /** 시뮬레이션 1 스텝 전진 (안정성을 위해 내부 서브스텝 분할) */
  public step(dtSec: number): void {
    if (!this.running) return;
    const clampedDt = Math.min(Math.max(dtSec, 0.001), 0.05);
    const subSteps = 2;
    const dt = clampedDt / subSteps;

    const n = this.nodes.length;
    const { chemicalGain, gapGain, inhibitionScale, decayRate, sustainedStimulus, useReceptorPolarity } = this.params;

    for (let s = 0; s < subSteps; s++) {
      // 1. 누수(Leak) + 적응 피드백(Adaptation) + 외부 자극 초기화
      for (let i = 0; i < n; i++) {
        let drive = -decayRate * this.potential[i] - 2.4 * this.adaptation[i];
        if (this.pulseRemaining[i] > 0) {
          drive += this.pulseStrength[i];
          this.pulseRemaining[i] = Math.max(0, this.pulseRemaining[i] - dt);
        } else if (sustainedStimulus && this.sustainedTargets.has(i)) {
          drive += 1.95;
        }
        this.nextPotential[i] = drive;
      }

      // 2. 화학 시냅스 전류 (단방향, 수용체 정밀 극성 또는 GABA 단순 극성 적용)
      const chemScale = chemicalGain * 1.3;
      for (let k = 0; k < this.chemicalEdges.length; k++) {
        const ce = this.chemicalEdges[k];
        const preAct = this.activity[ce.src];
        if (preAct <= 0.005) {
          this.edgeFlow[ce.edgeIdx] *= 0.85;
          continue;
        }
        const isInh = useReceptorPolarity ? ce.isReceptorInhibitory : ce.isSimpleInhibitory;
        const sign = isInh ? -inhibitionScale : 1.0;
        const current = chemScale * sign * ce.normWeight * preAct * this.inNormFactor[ce.dst];
        this.nextPotential[ce.dst] += current;
        this.edgeFlow[ce.edgeIdx] = Math.min(1, preAct * ce.normWeight * 0.9);
      }

      // 3. 갭 정션 전류 (양방향 전기 확산)
      const gScale = gapGain * 0.38;
      for (let k = 0; k < this.gapEdges.length; k++) {
        const ge = this.gapEdges[k];
        const diff = this.potential[ge.a] - this.potential[ge.b];
        if (Math.abs(diff) <= 0.005) {
          this.edgeFlow[ge.edgeIdx] *= 0.85;
          continue;
        }
        const current = gScale * ge.normWeight * diff;
        this.nextPotential[ge.a] -= current;
        this.nextPotential[ge.b] += current;
        this.edgeFlow[ge.edgeIdx] = Math.min(1, Math.abs(diff) * ge.normWeight);
      }

      // 4. NMJ 전류 (운동 뉴런 -> 체벽 근육)
      const nmjScale = chemicalGain * 1.8;
      for (let k = 0; k < this.nmjEdges.length; k++) {
        const ne = this.nmjEdges[k];
        const preAct = this.activity[ne.src];
        if (preAct <= 0.005) {
          this.edgeFlow[ne.edgeIdx] *= 0.85;
          continue;
        }
        const isInh = useReceptorPolarity ? ne.isReceptorInhibitory : ne.isSimpleInhibitory;
        const sign = isInh ? -inhibitionScale : 1.0;
        this.nextPotential[ne.dst] += nmjScale * sign * ne.normWeight * preAct * this.inNormFactor[ne.dst];
        this.edgeFlow[ne.edgeIdx] = Math.min(1, preAct * ne.normWeight * 0.9);
      }

      // 5. 상태 적분 및 적응 변수 갱신 (τ_a = 1.1s)
      for (let i = 0; i < n; i++) {
        const v = this.potential[i] + this.nextPotential[i] * dt;
        const clamped = v < -0.6 ? -0.6 : v > 1.5 ? 1.5 : v;
        this.potential[i] = clamped;
        const act = this.activation(clamped);
        this.activity[i] = act;
        this.adaptation[i] += ((act - this.adaptation[i]) / 1.1) * dt;
      }
    }

    this.simTime += clampedDt;
    this.updateMuscleMechanics(clampedDt);

    // 6. 시계열 히스토리 기록
    this.historyCursor = (this.historyCursor + 1) % this.historyLength;
    for (let i = 0; i < n; i++) {
      this.history[i][this.historyCursor] = this.activity[i];
    }
  }

  /** 95개 체벽 근육 활성도를 24개 전후 체절 등/배 파동 및 점탄성 굽힘 곡률로 집계 */
  private updateMuscleMechanics(dtSec: number): void {
    const dSum = new Float32Array(24);
    const dCnt = new Uint8Array(24);
    const vSum = new Float32Array(24);
    const vCnt = new Uint8Array(24);

    for (let i = 0; i < this.muscleSlots.length; i++) {
      const slot = this.muscleSlots[i];
      const act = this.activity[slot.nodeIdx];
      if (slot.isDorsal) {
        dSum[slot.segment] += act;
        dCnt[slot.segment] += 1;
      } else {
        vSum[slot.segment] += act;
        vCnt[slot.segment] += 1;
      }
    }

    const alpha = Math.min(1, dtSec / 0.22);
    const rawDiff = new Float32Array(24);
    for (let s = 0; s < 24; s++) {
      const d = dCnt[s] > 0 ? dSum[s] / dCnt[s] : 0;
      const v = vCnt[s] > 0 ? vSum[s] / vCnt[s] : 0;
      this.dorsalMuscleWave[s] = d;
      this.ventralMuscleWave[s] = v;
      rawDiff[s] = d - v;
    }

    // 인접 체절 탄성 평활화(cuticle elasticity) 후 점탄성 곡률 적분
    for (let s = 0; s < 24; s++) {
      const prev = s > 0 ? rawDiff[s - 1] : rawDiff[s];
      const next = s < 23 ? rawDiff[s + 1] : rawDiff[s];
      const smoothedTarget = prev * 0.25 + rawDiff[s] * 0.5 + next * 0.25;
      this.segmentCurvature[s] += (smoothedTarget - this.segmentCurvature[s]) * alpha;
    }
  }

  /** 현재 선택된 극성 모델에 따른 엣지 실효 극성 반환 */
  public getEffectivePolarity(edge: ConnectomeEdge): "excitatory" | "inhibitory" | "bidirectional" {
    if (edge.type === "electrical") return "bidirectional";
    return this.params.useReceptorPolarity ? edge.polarity : edge.simplePolarity ?? edge.polarity;
  }

  /** 특정 노드의 최근 시계열 히스토리 (오래된 순 -> 최신 순) */
  public getNodeHistory(nodeIdx: number): Float32Array {
    const src = this.history[nodeIdx];
    const out = new Float32Array(this.historyLength);
    const start = (this.historyCursor + 1) % this.historyLength;
    for (let i = 0; i < this.historyLength; i++) {
      out[i] = src[(start + i) % this.historyLength];
    }
    return out;
  }

  /** 현재 가장 활발하게 발화 중인 상위 뉴런 목록 */
  public getTopActiveNeurons(limit = 5, threshold = 0.05): Array<{ id: string; activity: number; role: string }> {
    const active: Array<{ id: string; activity: number; role: string }> = [];
    for (const idx of this.neuronIndices) {
      const a = this.activity[idx];
      if (a >= threshold) {
        active.push({
          id: this.nodes[idx].id,
          activity: a,
          role: this.nodes[idx].primaryRole,
        });
      }
    }
    active.sort((a, b) => b.activity - a.activity);
    return active.slice(0, limit);
  }

  /** 뉴런 전체 텔레메트리 요약 */
  public getTelemetry(): { activeCount: number; meanActivity: number } {
    let activeCount = 0;
    let sum = 0;
    for (const idx of this.neuronIndices) {
      const a = this.activity[idx];
      sum += a;
      if (a > 0.15) activeCount++;
    }
    return {
      activeCount,
      meanActivity: sum / Math.max(1, this.neuronIndices.length),
    };
  }
}
