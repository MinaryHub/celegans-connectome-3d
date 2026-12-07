import type { ConnectomeDataset, ConnectomeEdge } from "../types/connectome.ts";

export interface PathStep {
  from: string;
  to: string;
  edge: ConnectomeEdge;
}

export interface SynapticPathResult {
  nodes: string[];
  steps: PathStep[];
  totalWeight: number;
  hops: number;
}

interface AdjEntry {
  to: string;
  edge: ConnectomeEdge;
  cost: number;
}

/**
 * C. elegans 커넥톰 내 두 뉴런 간 최단 시냅스 경로 탐색기.
 * - mode="weighted": 강한 시냅스(높은 weight)를 선호하는 Dijkstra (비용 = 1 / log2(2 + weight))
 * - mode="hops": 최소 시냅스 홉 수 기준 BFS
 */
export class SynapticPathFinder {
  private readonly dataset: ConnectomeDataset;
  private readonly neuronSet: Set<string>;

  constructor(dataset: ConnectomeDataset) {
    this.dataset = dataset;
    this.neuronSet = new Set(dataset.nodes.filter((n) => n.kind === "neuron").map((n) => n.id));
  }

  public findPath(
    sourceId: string,
    targetId: string,
    options: { includeGapJunctions?: boolean; mode?: "weighted" | "hops" } = {}
  ): SynapticPathResult | null {
    const src = sourceId.trim().toUpperCase();
    const dst = targetId.trim().toUpperCase();
    const includeGap = options.includeGapJunctions ?? true;
    const mode = options.mode ?? "weighted";

    // 대소문자 무시하고 실제 노드 ID 매칭
    const realSrc = this.resolveId(src);
    const realDst = this.resolveId(dst);
    if (!realSrc || !realDst || realSrc === realDst) return null;

    // 인접 리스트 구축 (뉴런 간 연결만 포함)
    const adj = new Map<string, AdjEntry[]>();
    const pushAdj = (u: string, v: string, edge: ConnectomeEdge) => {
      const cost = mode === "hops" ? 1 : 1 / Math.log2(2 + edge.weight);
      const list = adj.get(u);
      if (list) list.push({ to: v, edge, cost });
      else adj.set(u, [{ to: v, edge, cost }]);
    };

    for (const e of this.dataset.edges) {
      if (e.type === "nmj") continue;
      if (!this.neuronSet.has(e.source) || !this.neuronSet.has(e.target)) continue;
      if (e.source === e.target) continue;

      if (e.type === "chemical") {
        pushAdj(e.source, e.target, e);
      } else if (e.type === "electrical" && includeGap) {
        pushAdj(e.source, e.target, e);
        pushAdj(e.target, e.source, e);
      }
    }

    // Dijkstra (302노드 규모이므로 단순 우선순위 탐색으로 <0.5ms)
    const dist = new Map<string, number>();
    const prev = new Map<string, { from: string; edge: ConnectomeEdge }>();
    const visited = new Set<string>();

    dist.set(realSrc, 0);

    while (true) {
      let current: string | null = null;
      let bestDist = Infinity;
      for (const [nodeId, d] of dist) {
        if (!visited.has(nodeId) && d < bestDist) {
          bestDist = d;
          current = nodeId;
        }
      }
      if (current === null || current === realDst) break;
      visited.add(current);

      const neighbors = adj.get(current);
      if (!neighbors) continue;
      for (const entry of neighbors) {
        if (visited.has(entry.to)) continue;
        const cand = bestDist + entry.cost;
        if (cand < (dist.get(entry.to) ?? Infinity)) {
          dist.set(entry.to, cand);
          prev.set(entry.to, { from: current, edge: entry.edge });
        }
      }
    }

    if (!prev.has(realDst)) return null;

    // 경로 복원
    const steps: PathStep[] = [];
    const nodes: string[] = [realDst];
    let cur = realDst;
    let totalWeight = 0;

    while (cur !== realSrc) {
      const p = prev.get(cur);
      if (!p) return null;
      steps.push({ from: p.from, to: cur, edge: p.edge });
      totalWeight += p.edge.weight;
      nodes.push(p.from);
      cur = p.from;
    }

    nodes.reverse();
    steps.reverse();

    return {
      nodes,
      steps,
      totalWeight,
      hops: steps.length,
    };
  }

  private resolveId(upper: string): string | null {
    for (const id of this.neuronSet) {
      if (id.toUpperCase() === upper) return id;
    }
    return null;
  }
}
