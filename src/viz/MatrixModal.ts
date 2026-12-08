import type { ConnectomeDataset, ConnectomeEdge, ConnectomeNode, PrimaryRole } from "../types/connectome.ts";
import type { ConnectomeSimulator } from "../sim/ConnectomeSimulator.ts";
import { TRANSLATIONS, type Locale } from "../ui/i18n.ts";

const ROLE_ORDER: PrimaryRole[] = ["sensory", "interneuron", "motor", "pharyngeal", "unknown"];

interface RoleBlock {
  role: PrimaryRole;
  start: number;
  count: number;
}

/**
 * 302×302 C. elegans 커넥톰 2D 인접 행렬(Adjacency Matrix) 탐색 모달.
 * - 해부학적 역할 블록(Sensory → Interneuron → Motor → Pharyngeal → CAN)별 전후좌표 순 정렬
 * - 화학 흥분(시안), 수용체/GABA 억제(로즈), 갭 정션(에메랄드) 색상 매핑 + 실시간 활성 오버레이
 * - 셀 호버 시 시냅스 메타데이터 조회, 클릭 시 3D 최단 경로 및 인스펙터로 즉시 이동
 */
export class MatrixModal {
  private readonly modalEl: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly hoverInfoEl: HTMLElement;
  private readonly summaryEl: HTMLElement;

  private readonly simulator: ConnectomeSimulator;
  private readonly orderedNeurons: ConnectomeNode[] = [];
  private readonly rankById = new Map<string, number>();
  private readonly blocks: RoleBlock[] = [];
  private readonly cellMap = new Map<string, ConnectomeEdge[]>();
  private readonly neuronEdges: Array<{ r: number; c: number; edgeIdx: number; edge: ConnectomeEdge }> = [];

  private readonly cellSize = 2; // 302 * 2 = 604 px
  private readonly pad = 32;
  private readonly chemCount: number;
  private readonly gapCount: number;
  private readonly density: number;
  private readonly meanOut: number;
  private locale: Locale = "en";
  private filterMode: "all" | "chemical" | "electrical" = "all";
  private onSelectPair?: (srcId: string, dstId: string) => void;

  public isOpen = false;

  constructor(
    modalEl: HTMLElement,
    canvas: HTMLCanvasElement,
    hoverInfoEl: HTMLElement,
    summaryEl: HTMLElement,
    dataset: ConnectomeDataset,
    simulator: ConnectomeSimulator,
    initialLocale: Locale = "en"
  ) {
    this.modalEl = modalEl;
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d")!;
    this.hoverInfoEl = hoverInfoEl;
    this.summaryEl = summaryEl;
    this.simulator = simulator;
    this.locale = initialLocale;

    // 역할 블록별 + 전후축(position.x) 오름차순 정렬
    const neurons = dataset.nodes.filter((n) => n.kind === "neuron");
    let offset = 0;
    for (const role of ROLE_ORDER) {
      const group = neurons
        .filter((n) => n.primaryRole === role)
        .sort((a, b) => a.position.x - b.position.x);
      if (group.length > 0) {
        this.blocks.push({ role, start: offset, count: group.length });
        for (const n of group) {
          this.rankById.set(n.id, this.orderedNeurons.length);
          this.orderedNeurons.push(n);
        }
        offset += group.length;
      }
    }

    // 엣지 인덱싱
    let chemCount = 0;
    let gapCount = 0;
    let totalDegreeSum = 0;
    for (let eIdx = 0; eIdx < dataset.edges.length; eIdx++) {
      const e = dataset.edges[eIdx];
      if (e.type === "nmj") continue;
      const r = this.rankById.get(e.source);
      const c = this.rankById.get(e.target);
      if (r === undefined || c === undefined) continue;

      this.neuronEdges.push({ r, c, edgeIdx: eIdx, edge: e });
      const key = `${r}:${c}`;
      const list = this.cellMap.get(key);
      if (list) list.push(e);
      else this.cellMap.set(key, [e]);

      if (e.type === "chemical") {
        chemCount++;
        totalDegreeSum += 1;
      } else {
        gapCount++;
        totalDegreeSum += 2;
        this.neuronEdges.push({ r: c, c: r, edgeIdx: eIdx, edge: e });
        const revKey = `${c}:${r}`;
        const revList = this.cellMap.get(revKey);
        if (revList) revList.push(e);
        else this.cellMap.set(revKey, [e]);
      }
    }

    const n = this.orderedNeurons.length;
    this.chemCount = chemCount;
    this.gapCount = gapCount;
    this.density = ((chemCount + gapCount * 2) / (n * (n - 1))) * 100;
    this.meanOut = totalDegreeSum / n;

    this.renderSummary();

    const size = this.pad + n * this.cellSize + 8;
    this.canvas.width = size;
    this.canvas.height = size;

    this.canvas.addEventListener("mousemove", this.handleMouseMove);
    this.canvas.addEventListener("click", this.handleClick);
  }

  public setLocale(locale: Locale): void {
    this.locale = locale;
    this.renderSummary();
    this.hoverInfoEl.textContent = TRANSLATIONS[this.locale].matrixHoverDefault;
    if (this.isOpen) this.render();
  }

  private renderSummary(): void {
    const t = TRANSLATIONS[this.locale];
    const n = this.orderedNeurons.length;
    this.summaryEl.innerHTML = `
      <div class="m-stat"><span>${t.matrixStatNodes}</span><strong>${t.matrixStatNodesVal(n)}</strong></div>
      <div class="m-stat"><span>${t.matrixStatDensity}</span><strong>${this.density.toFixed(2)}%</strong></div>
      <div class="m-stat"><span>${t.matrixStatMeanDeg}</span><strong>${this.meanOut.toFixed(1)}</strong></div>
      <div class="m-stat"><span>${t.matrixStatChemGap}</span><strong>${this.chemCount.toLocaleString()} / ${this.gapCount.toLocaleString()}</strong></div>
    `;
  }

  public setOnSelectPair(cb: (srcId: string, dstId: string) => void): void {
    this.onSelectPair = cb;
  }

  public setFilterMode(mode: "all" | "chemical" | "electrical"): void {
    this.filterMode = mode;
    if (this.isOpen) this.render();
  }

  public open(): void {
    this.isOpen = true;
    this.modalEl.classList.remove("hidden");
    this.render();
  }

  public close(): void {
    this.isOpen = false;
    this.modalEl.classList.add("hidden");
  }

  public render(): void {
    if (!this.isOpen) return;
    const ctx = this.ctx;
    const t = TRANSLATIONS[this.locale];
    const n = this.orderedNeurons.length;
    const gridPx = n * this.cellSize;

    ctx.fillStyle = "#070b14";
    ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);

    // 행렬 영역 배경
    ctx.fillStyle = "#0b1324";
    ctx.fillRect(this.pad, this.pad, gridPx, gridPx);

    // 역할 블록 경계선 및 축 라벨
    ctx.font = "600 10px -apple-system, sans-serif";
    ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
    ctx.lineWidth = 1;

    for (const blk of this.blocks) {
      const pos = this.pad + blk.start * this.cellSize;
      const mid = pos + (blk.count * this.cellSize) / 2;

      if (blk.start > 0) {
        ctx.beginPath();
        ctx.moveTo(pos, this.pad);
        ctx.lineTo(pos, this.pad + gridPx);
        ctx.moveTo(this.pad, pos);
        ctx.lineTo(this.pad + gridPx, pos);
        ctx.stroke();
      }

      if (blk.count >= 12) {
        const lbl = t.matrixRoleShort[blk.role];
        ctx.fillStyle = "#94a3b8";
        ctx.textAlign = "center";
        ctx.fillText(lbl, mid, 18);
        ctx.save();
        ctx.translate(15, mid);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText(lbl, 0, 0);
        ctx.restore();
      }
    }

    // 시냅스 셀 렌더링
    for (let i = 0; i < this.neuronEdges.length; i++) {
      const item = this.neuronEdges[i];
      const e = item.edge;
      if (this.filterMode === "chemical" && e.type !== "chemical") continue;
      if (this.filterMode === "electrical" && e.type !== "electrical") continue;

      const flow = this.simulator.edgeFlow[item.edgeIdx];
      const alpha = Math.min(1, 0.35 + Math.log1p(e.weight) * 0.22 + flow * 0.55);

      if (e.type === "electrical") {
        ctx.fillStyle = flow > 0.2 ? `rgba(153, 246, 228, ${alpha})` : `rgba(45, 212, 191, ${alpha})`;
      } else if (this.simulator.getEffectivePolarity(e) === "inhibitory") {
        ctx.fillStyle = flow > 0.2 ? `rgba(254, 205, 211, ${alpha})` : `rgba(244, 63, 94, ${alpha})`;
      } else {
        ctx.fillStyle = flow > 0.2 ? `rgba(254, 240, 138, ${alpha})` : `rgba(56, 189, 248, ${alpha})`;
      }

      ctx.fillRect(
        this.pad + item.c * this.cellSize,
        this.pad + item.r * this.cellSize,
        this.cellSize,
        this.cellSize
      );
    }

    // 외곽 테두리
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.strokeRect(this.pad, this.pad, gridPx, gridPx);
  }

  private getCellFromEvent(e: MouseEvent): { r: number; c: number } | null {
    const rect = this.canvas.getBoundingClientRect();
    const scaleX = this.canvas.width / rect.width;
    const scaleY = this.canvas.height / rect.height;
    const x = (e.clientX - rect.left) * scaleX - this.pad;
    const y = (e.clientY - rect.top) * scaleY - this.pad;
    const c = Math.floor(x / this.cellSize);
    const r = Math.floor(y / this.cellSize);
    const n = this.orderedNeurons.length;
    if (r < 0 || c < 0 || r >= n || c >= n) return null;
    return { r, c };
  }

  private handleMouseMove = (e: MouseEvent): void => {
    const t = TRANSLATIONS[this.locale];
    const cell = this.getCellFromEvent(e);
    if (!cell) {
      this.hoverInfoEl.textContent = t.matrixHoverDefault;
      return;
    }
    const src = this.orderedNeurons[cell.r];
    const dst = this.orderedNeurons[cell.c];
    const edges = this.cellMap.get(`${cell.r}:${cell.c}`);
    if (!edges || edges.length === 0) {
      this.hoverInfoEl.innerHTML = `<strong>${src.id}</strong> (${t.roleLabels[src.primaryRole]}) → <strong>${dst.id}</strong> (${t.roleLabels[dst.primaryRole]}) · ${t.matrixNoDirectEdge}`;
      return;
    }
    const desc = edges
      .map((ed) => {
        const pol = this.simulator.getEffectivePolarity(ed);
        return `${ed.type === "electrical" ? "Gap" : pol === "inhibitory" ? "Inh" : "Exc"} w=${ed.weight} [${ed.polarityBasis}]`;
      })
      .join(" | ");
    this.hoverInfoEl.innerHTML = `<strong>${src.id} → ${dst.id}</strong> · <span style="color:#38bdf8">${desc}</span>`;
  };

  private handleClick = (e: MouseEvent): void => {
    const cell = this.getCellFromEvent(e);
    if (!cell) return;
    const src = this.orderedNeurons[cell.r];
    const dst = this.orderedNeurons[cell.c];
    if (src.id !== dst.id) {
      this.close();
      this.onSelectPair?.(src.id, dst.id);
    }
  };
}
