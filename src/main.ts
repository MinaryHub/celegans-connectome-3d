import "./ui/styles.css";
import type { ConnectomeDataset, ConnectomeEdge, ConnectomeNode, PrimaryRole } from "./types/connectome.ts";
import { ConnectomeSimulator } from "./sim/ConnectomeSimulator.ts";
import { SynapticPathFinder } from "./sim/PathFinder.ts";
import { ConnectomeScene, type CameraPreset } from "./viz/ConnectomeScene.ts";
import { MatrixModal } from "./viz/MatrixModal.ts";

const ROLE_LABELS: Record<PrimaryRole, string> = {
  sensory: "감각 (Sensory)",
  interneuron: "개재 (Interneuron)",
  motor: "운동 (Motor)",
  pharyngeal: "인두 (Pharyngeal)",
  unknown: "미분류 (CAN)",
  muscle: "체벽 근육 (Muscle)",
};

const SYSTEM_LABELS: Record<ConnectomeNode["system"], string> = {
  somatic: "체성 신경계 (Somatic Nervous System)",
  pharyngeal: "인두 신경계 (Pharyngeal Nervous System)",
  muscular: "체벽 근육계 (Body Wall Muscle)",
};

function mustEl<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`필수 DOM 요소 누락: #${id}`);
  return el as T;
}

async function bootstrap(): Promise<void> {
  const loadingOverlay = mustEl<HTMLDivElement>("loading-overlay");

  const dataUrl = `${import.meta.env.BASE_URL}data/connectome.json`;
  const res = await fetch(dataUrl);
  if (!res.ok) {
    loadingOverlay.innerHTML = `<p style="color:#fda4af">커넥톰 데이터 로드 실패 (HTTP ${res.status})</p>`;
    return;
  }
  const dataset = (await res.json()) as ConnectomeDataset;

  const simulator = new ConnectomeSimulator(dataset);
  const pathFinder = new SynapticPathFinder(dataset);
  const scene = new ConnectomeScene(mustEl<HTMLDivElement>("viewport"), dataset, simulator);
  const matrixModal = new MatrixModal(
    mustEl<HTMLDivElement>("matrix-modal"),
    mustEl<HTMLCanvasElement>("matrix-canvas"),
    mustEl<HTMLDivElement>("matrix-hover-info"),
    mustEl<HTMLDivElement>("matrix-summary"),
    dataset,
    simulator
  );

  // 인접 리스트 캐시 (인스펙터용)
  const outEdgesByNode = new Map<string, ConnectomeEdge[]>();
  const inEdgesByNode = new Map<string, ConnectomeEdge[]>();
  const gapEdgesByNode = new Map<string, ConnectomeEdge[]>();

  for (const e of dataset.edges) {
    if (e.type === "electrical") {
      (gapEdgesByNode.get(e.source) ?? gapEdgesByNode.set(e.source, []).get(e.source)!).push(e);
      (gapEdgesByNode.get(e.target) ?? gapEdgesByNode.set(e.target, []).get(e.target)!).push(e);
    } else {
      (outEdgesByNode.get(e.source) ?? outEdgesByNode.set(e.source, []).get(e.source)!).push(e);
      (inEdgesByNode.get(e.target) ?? inEdgesByNode.set(e.target, []).get(e.target)!).push(e);
    }
  }
  for (const map of [outEdgesByNode, inEdgesByNode, gapEdgesByNode]) {
    for (const list of map.values()) {
      list.sort((a, b) => b.weight - a.weight);
    }
  }

  // 요약 통계 렌더링
  const statsEl = mustEl<HTMLDivElement>("dataset-stats");
  const c = dataset.meta.counts;
  statsEl.innerHTML = `
    <div class="stat-card"><div class="k">뉴런 · 근육</div><div class="v">${c.neurons} / ${c.muscles}</div></div>
    <div class="stat-card"><div class="k">화학 · 갭·NMJ</div><div class="v">${c.chemicalSynapses.toLocaleString()} / ${(c.gapJunctions + c.nmjSynapses).toLocaleString()}</div></div>
    <div class="stat-card"><div class="k">수용체 매칭 극성</div><div class="v">${c.receptorMatchedSynapses}</div></div>
    <div class="stat-card"><div class="k">억제 시냅스 (총)</div><div class="v">${c.totalChemicalInhibitory}</div></div>
  `;

  // 행동 회로 프리셋 버튼 구성
  const circuitList = mustEl<HTMLDivElement>("circuit-list");
  let activeCircuitId: string | null = null;

  for (const circuit of dataset.circuits) {
    const btn = document.createElement("button");
    btn.className = "circuit-btn";
    btn.dataset.circuitId = circuit.id;
    btn.innerHTML = `
      <div class="circuit-name">
        <span>${circuit.name}</span>
        <span style="font-size:10px;color:#38bdf8">${circuit.stimulate.length} 뉴런</span>
      </div>
      <div class="circuit-desc">${circuit.description}</div>
    `;
    btn.addEventListener("click", () => {
      activeCircuitId = circuit.id;
      circuitList.querySelectorAll(".circuit-btn").forEach((el) => {
        el.classList.toggle("active", (el as HTMLElement).dataset.circuitId === activeCircuitId);
      });
      simulator.stimulate(circuit.stimulate, 1.85, 0.9, true);
      if (!simulator.running) {
        simulator.running = true;
        playPauseBtn.textContent = "일시정지";
      }
    });
    circuitList.appendChild(btn);
  }

  // 시뮬레이션 제어 바인딩
  const playPauseBtn = mustEl<HTMLButtonElement>("btn-play-pause");
  const resetBtn = mustEl<HTMLButtonElement>("btn-reset-sim");
  const sustainedChk = mustEl<HTMLInputElement>("chk-sustained");

  playPauseBtn.addEventListener("click", () => {
    simulator.running = !simulator.running;
    playPauseBtn.textContent = simulator.running ? "일시정지" : "재생";
  });

  resetBtn.addEventListener("click", () => {
    simulator.reset();
    activeCircuitId = null;
    circuitList.querySelectorAll(".circuit-btn").forEach((el) => el.classList.remove("active"));
  });

  sustainedChk.addEventListener("change", () => {
    simulator.params.sustainedStimulus = sustainedChk.checked;
  });

  // 슬라이더 바인딩
  const bindSlider = (id: string, valId: string, onChange: (val: number) => void, digits = 2) => {
    const input = mustEl<HTMLInputElement>(id);
    const label = mustEl<HTMLSpanElement>(valId);
    input.addEventListener("input", () => {
      const v = Number(input.value);
      label.textContent = digits === 0 ? String(Math.round(v)) : v.toFixed(digits);
      onChange(v);
    });
  };

  bindSlider("sl-chem-gain", "val-chem-gain", (v) => (simulator.params.chemicalGain = v));
  bindSlider("sl-gap-gain", "val-gap-gain", (v) => (simulator.params.gapGain = v));
  bindSlider("sl-inh-scale", "val-inh-scale", (v) => (simulator.params.inhibitionScale = v));
  bindSlider("sl-decay", "val-decay", (v) => (simulator.params.decayRate = v));
  bindSlider(
    "sl-min-weight",
    "val-min-weight",
    (v) => {
      scene.visibility.minWeight = Math.round(v);
      scene.applyVisibility();
    },
    0
  );

  const receptorPolChk = mustEl<HTMLInputElement>("chk-receptor-polarity");
  receptorPolChk.addEventListener("change", () => {
    simulator.params.useReceptorPolarity = receptorPolChk.checked;
    if (scene.selectedNodeIdx !== null) {
      renderConnections(scene.getNodeByIndex(scene.selectedNodeIdx));
    }
  });

  // 레이어 체크박스
  const bindLayer = (id: string, onChange: (checked: boolean) => void) => {
    const el = mustEl<HTMLInputElement>(id);
    el.addEventListener("change", () => {
      onChange(el.checked);
      scene.applyVisibility();
    });
  };
  bindLayer("chk-chemical", (v) => (scene.visibility.showChemical = v));
  bindLayer("chk-electrical", (v) => (scene.visibility.showElectrical = v));
  bindLayer("chk-pulses", (v) => (scene.visibility.showPulses = v));
  bindLayer("chk-muscles", (v) => (scene.visibility.showMuscles = v));
  bindLayer("chk-body", (v) => (scene.visibility.showBody = v));
  bindLayer("chk-undulation", (v) => (scene.visibility.enableUndulation = v));

  // 뉴런 역할 필터
  document.querySelectorAll<HTMLButtonElement>(".role-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      const role = btn.dataset.role as PrimaryRole;
      if (scene.visibility.visibleRoles.has(role)) {
        scene.visibility.visibleRoles.delete(role);
        btn.classList.remove("active");
      } else {
        scene.visibility.visibleRoles.add(role);
        btn.classList.add("active");
      }
      scene.applyVisibility();
    });
  });

  // 카메라 프리셋
  const camButtons = Array.from(document.querySelectorAll<HTMLButtonElement>("[data-cam]"));
  camButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = btn.dataset.cam as CameraPreset;
      camButtons.forEach((b) => b.classList.toggle("active", b === btn));
      scene.setCameraPreset(preset);
    });
  });

  // 뉴런 검색 자동완성
  const searchInput = mustEl<HTMLInputElement>("neuron-search");
  const searchResults = mustEl<HTMLDivElement>("search-results");
  const neuronNodes = dataset.nodes.filter((n) => n.kind === "neuron");

  const renderSearch = (query: string) => {
    const q = query.trim().toUpperCase();
    if (!q) {
      searchResults.classList.add("hidden");
      return;
    }
    const matches = neuronNodes
      .filter((n) => n.id.toUpperCase().includes(q) || n.neurotransmitters.some((nt) => nt.toUpperCase().includes(q)))
      .slice(0, 12);
    if (matches.length === 0) {
      searchResults.innerHTML = `<div class="search-item"><span>일치하는 뉴런 없음</span></div>`;
    } else {
      searchResults.innerHTML = matches
        .map(
          (n) => `
          <div class="search-item" data-nid="${n.id}">
            <strong>${n.id}</strong>
            <span>${ROLE_LABELS[n.primaryRole]} · ${n.neurotransmitters.join(", ") || "N/A"}</span>
          </div>`
        )
        .join("");
    }
    searchResults.classList.remove("hidden");
  };

  searchInput.addEventListener("input", () => renderSearch(searchInput.value));
  searchInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      const first = searchResults.querySelector<HTMLElement>("[data-nid]");
      if (first?.dataset.nid) {
        const idx = simulator.indexById.get(first.dataset.nid);
        if (idx !== undefined) {
          scene.selectNode(idx);
          scene.focusNode(idx);
          searchResults.classList.add("hidden");
          searchInput.value = first.dataset.nid;
        }
      }
    } else if (e.key === "Escape") {
      searchResults.classList.add("hidden");
    }
  });
  searchResults.addEventListener("click", (e) => {
    const item = (e.target as HTMLElement).closest<HTMLElement>("[data-nid]");
    if (!item?.dataset.nid) return;
    const idx = simulator.indexById.get(item.dataset.nid);
    if (idx !== undefined) {
      scene.selectNode(idx);
      scene.focusNode(idx);
      searchResults.classList.add("hidden");
      searchInput.value = item.dataset.nid;
    }
  });
  document.addEventListener("click", (e) => {
    if (!(e.target as HTMLElement).closest(".search-box")) {
      searchResults.classList.add("hidden");
    }
  });

  // 우측 인스펙터
  const inspector = mustEl<HTMLElement>("inspector");
  const inspId = mustEl<HTMLElement>("insp-id");
  const inspRole = mustEl<HTMLElement>("insp-role-badge");
  const inspPol = mustEl<HTMLElement>("insp-pol-badge");
  const inspSystem = mustEl<HTMLElement>("insp-system");
  const inspMeta = mustEl<HTMLDListElement>("insp-meta");
  const inspActVal = mustEl<HTMLElement>("insp-activity-val");
  const inspConns = mustEl<HTMLUListElement>("insp-connections");
  const cntOut = mustEl<HTMLElement>("cnt-out");
  const cntIn = mustEl<HTMLElement>("cnt-in");
  const cntGap = mustEl<HTMLElement>("cnt-gap");
  const chartCanvas = mustEl<HTMLCanvasElement>("activity-chart");
  const chartCtx = chartCanvas.getContext("2d")!;

  let activeConnTab: "out" | "in" | "gap" = "out";

  const renderConnections = (node: ConnectomeNode) => {
    const outs = outEdgesByNode.get(node.id) ?? [];
    const ins = inEdgesByNode.get(node.id) ?? [];
    const gaps = gapEdgesByNode.get(node.id) ?? [];
    cntOut.textContent = String(outs.length);
    cntIn.textContent = String(ins.length);
    cntGap.textContent = String(gaps.length);

    const list = activeConnTab === "out" ? outs : activeConnTab === "in" ? ins : gaps;
    if (list.length === 0) {
      inspConns.innerHTML = `<li class="conn-item"><span style="color:#94a3b8">연결 없음</span></li>`;
      return;
    }

    inspConns.innerHTML = list
      .slice(0, 30)
      .map((e) => {
        const peerId = e.source === node.id ? e.target : e.source;
        const effPol = simulator.getEffectivePolarity(e);
        const isRec = simulator.params.useReceptorPolarity && e.polarityBasis.startsWith("receptor");
        const recMatch = isRec ? e.polarityBasis.match(/\(([^)]+)\)/)?.[1]?.split(":")[1] : null;
        let typeTag: string;
        if (e.type === "nmj") {
          typeTag = effPol === "inhibitory" ? "NMJ-" : "NMJ+";
        } else if (e.type === "electrical") {
          typeTag = "Gap";
        } else if (recMatch) {
          typeTag = `${effPol === "inhibitory" ? "Inh" : "Exc"}·${recMatch}`;
        } else {
          typeTag = effPol === "inhibitory" ? "GABA-" : "Chem+";
        }
        const cls = `conn-basis${effPol === "inhibitory" ? " inh" : ""}${isRec ? " rec" : ""}`;
        return `
          <li class="conn-item" data-peer="${peerId}" title="${e.polarityBasis}">
            <span class="nid">${peerId}</span>
            <span class="${cls}">${typeTag}</span>
            <span class="w">w=${e.weight}</span>
          </li>`;
      })
      .join("");
  };

  const renderInspector = (nodeIdx: number | null) => {
    if (nodeIdx === null) {
      inspector.classList.add("hidden");
      return;
    }
    const node = scene.getNodeByIndex(nodeIdx);
    inspector.classList.remove("hidden");
    inspId.textContent = node.id;
    inspRole.textContent = ROLE_LABELS[node.primaryRole];
    inspPol.textContent = node.polarity === "inhibitory" ? "억제성 (GABA)" : "흥분성";
    inspPol.className = `badge ${node.polarity}`;
    inspSystem.textContent = SYSTEM_LABELS[node.system];

    inspMeta.innerHTML = `
      <dt>신경전달물질</dt><dd>${node.neurotransmitters.join(", ") || "미확인"}</dd>
      <dt>해부학 역할</dt><dd>${node.roles.join(", ")}</dd>
      <dt>3D 좌표 (µm)</dt><dd>x=${node.rawPosition.x}, y=${node.rawPosition.y}, z=${node.rawPosition.z}</dd>
      <dt>시냅스 차수</dt><dd>In ${node.inDegree} · Out ${node.outDegree} · Gap ${node.gapDegree}</dd>
      <dt>주요 수용체</dt><dd>${node.receptors.slice(0, 6).join(", ") || "—"}</dd>
    `;

    renderConnections(node);
  };

  document.querySelectorAll<HTMLButtonElement>(".conn-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      activeConnTab = tab.dataset.tab as "out" | "in" | "gap";
      document.querySelectorAll(".conn-tab").forEach((t) => t.classList.toggle("active", t === tab));
      if (scene.selectedNodeIdx !== null) {
        renderConnections(scene.getNodeByIndex(scene.selectedNodeIdx));
      }
    });
  });

  inspConns.addEventListener("click", (e) => {
    const li = (e.target as HTMLElement).closest<HTMLElement>("[data-peer]");
    if (!li?.dataset.peer) return;
    const idx = simulator.indexById.get(li.dataset.peer);
    if (idx !== undefined && dataset.nodes[idx].kind === "neuron") {
      scene.selectNode(idx);
      scene.focusNode(idx);
    }
  });

  mustEl<HTMLButtonElement>("btn-close-inspector").addEventListener("click", () => {
    scene.selectNode(null);
  });
  mustEl<HTMLButtonElement>("btn-stimulate-node").addEventListener("click", () => {
    if (scene.selectedNodeIdx === null) return;
    const node = scene.getNodeByIndex(scene.selectedNodeIdx);
    simulator.stimulate([node.id], 1.9, 0.85, false);
  });
  mustEl<HTMLButtonElement>("btn-focus-node").addEventListener("click", () => {
    if (scene.selectedNodeIdx !== null) {
      scene.focusNode(scene.selectedNodeIdx);
    }
  });

  // 호버 툴팁
  const tooltip = mustEl<HTMLDivElement>("hover-tooltip");
  scene.setCallbacks({
    onSelect: renderInspector,
    onHover: (nodeIdx, cx, cy) => {
      if (nodeIdx === null) {
        tooltip.classList.add("hidden");
        return;
      }
      const n = scene.getNodeByIndex(nodeIdx);
      const act = simulator.activity[nodeIdx];
      tooltip.innerHTML = `
        <strong>${n.id}</strong> <span style="color:#94a3b8">(${ROLE_LABELS[n.primaryRole]})</span><br/>
        전달물질: ${n.neurotransmitters.join(", ") || "—"} · 활성도: <strong style="color:#38bdf8">${act.toFixed(2)}</strong>
      `;
      tooltip.style.left = `${cx + 14}px`;
      tooltip.style.top = `${cy + 14}px`;
      tooltip.classList.remove("hidden");
    },
    onDoubleClick: (nodeIdx) => {
      const n = scene.getNodeByIndex(nodeIdx);
      simulator.stimulate([n.id], 1.9, 0.85, false);
    },
  });

  // 하단 텔레메트리
  const telTime = mustEl<HTMLElement>("tel-time");
  const telActive = mustEl<HTMLElement>("tel-active");
  const telMean = mustEl<HTMLElement>("tel-mean");
  const telTopList = mustEl<HTMLElement>("tel-top-list");

  telTopList.addEventListener("click", (e) => {
    const tag = (e.target as HTMLElement).closest<HTMLElement>("[data-nid]");
    if (!tag?.dataset.nid) return;
    const idx = simulator.indexById.get(tag.dataset.nid);
    if (idx !== undefined) {
      scene.selectNode(idx);
      scene.focusNode(idx);
    }
  });

  const drawSparkline = (nodeIdx: number) => {
    const hist = simulator.getNodeHistory(nodeIdx);
    const w = chartCanvas.width;
    const h = chartCanvas.height;
    chartCtx.clearRect(0, 0, w, h);

    // 기준선
    chartCtx.strokeStyle = "rgba(148, 163, 184, 0.16)";
    chartCtx.lineWidth = 1;
    chartCtx.beginPath();
    chartCtx.moveTo(0, h * 0.5);
    chartCtx.lineTo(w, h * 0.5);
    chartCtx.stroke();

    // 파형
    chartCtx.strokeStyle = "#38bdf8";
    chartCtx.lineWidth = 2;
    chartCtx.beginPath();
    for (let i = 0; i < hist.length; i++) {
      const x = (i / (hist.length - 1)) * w;
      const y = h - 6 - hist[i] * (h - 12);
      if (i === 0) chartCtx.moveTo(x, y);
      else chartCtx.lineTo(x, y);
    }
    chartCtx.stroke();
  };

  const muscleCanvas = mustEl<HTMLCanvasElement>("muscle-heatmap");
  const muscleCtx = muscleCanvas.getContext("2d")!;

  // 최단 시냅스 경로 탐색기 & 멀티-뉴런 동시 오실로스코프
  const SCOPE_COLORS = ["#38bdf8", "#fde047", "#34d399", "#f472b6", "#a78bfa", "#fb923c"];
  const pathSrcInput = mustEl<HTMLInputElement>("path-src");
  const pathDstInput = mustEl<HTMLInputElement>("path-dst");
  const pathGapChk = mustEl<HTMLInputElement>("chk-path-gap");
  const pathResultEl = mustEl<HTMLDivElement>("path-result");
  const multiScopeCanvas = mustEl<HTMLCanvasElement>("multi-scope");
  const multiScopeCtx = multiScopeCanvas.getContext("2d")!;
  const multiScopeLegend = mustEl<HTMLDivElement>("multi-scope-legend");
  let scopeNodeIds: string[] = ["ALML", "AVDL", "AVAL", "DA1"];

  const renderScopeLegend = () => {
    multiScopeLegend.innerHTML = scopeNodeIds
      .slice(0, SCOPE_COLORS.length)
      .map((id, i) => `<span><i class="dot" style="background:${SCOPE_COLORS[i]}"></i>${id}</span>`)
      .join("");
  };

  const drawMultiScope = () => {
    const w = multiScopeCanvas.width;
    const h = multiScopeCanvas.height;
    multiScopeCtx.clearRect(0, 0, w, h);

    // 배경 격자선
    multiScopeCtx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    multiScopeCtx.lineWidth = 1;
    multiScopeCtx.beginPath();
    multiScopeCtx.moveTo(0, h * 0.5);
    multiScopeCtx.lineTo(w, h * 0.5);
    multiScopeCtx.stroke();

    const list = scopeNodeIds.slice(0, SCOPE_COLORS.length);
    for (let k = 0; k < list.length; k++) {
      const idx = simulator.indexById.get(list[k]);
      if (idx === undefined) continue;
      const hist = simulator.getNodeHistory(idx);
      multiScopeCtx.strokeStyle = SCOPE_COLORS[k];
      multiScopeCtx.lineWidth = 1.65;
      multiScopeCtx.beginPath();
      for (let i = 0; i < hist.length; i++) {
        const x = (i / (hist.length - 1)) * w;
        const y = h - 5 - hist[i] * (h - 10);
        if (i === 0) multiScopeCtx.moveTo(x, y);
        else multiScopeCtx.lineTo(x, y);
      }
      multiScopeCtx.stroke();
    }
  };

  const runPathSearch = (stimulateSource = false) => {
    const src = pathSrcInput.value.trim();
    const dst = pathDstInput.value.trim();
    const res = pathFinder.findPath(src, dst, {
      includeGapJunctions: pathGapChk.checked,
      mode: "weighted",
    });

    if (!res) {
      scene.setHighlightedPath([]);
      pathResultEl.innerHTML = `<span style="color:#fda4af">경로를 찾을 수 없습니다 (${src || "?"} → ${dst || "?"}).</span>`;
      return;
    }

    scene.setHighlightedPath(res.nodes);
    scopeNodeIds = res.nodes.slice(0, SCOPE_COLORS.length);
    renderScopeLegend();

    const chainHtml = res.nodes
      .map((nid, idx) => {
        const color = SCOPE_COLORS[idx % SCOPE_COLORS.length];
        const chip = `<span class="path-node-chip" data-nid="${nid}" style="background:${color}">${nid}</span>`;
        if (idx === res.nodes.length - 1) return chip;
        const st = res.steps[idx];
        const tag = st.edge.type === "electrical" ? `Gap(${st.edge.weight})` : `w=${st.edge.weight}`;
        return `${chip}<span class="path-edge-lbl">→${tag}→</span>`;
      })
      .join("");

    pathResultEl.innerHTML = `
      <div style="margin-bottom:4px;color:#e2e8f0"><strong>${res.hops}홉</strong> · 총 가중치 ${res.totalWeight}</div>
      <div class="path-chain">${chainHtml}</div>
    `;

    if (stimulateSource) {
      simulator.stimulate([res.nodes[0]], 2.15, 1.0, true);
      if (!simulator.running) {
        simulator.running = true;
        playPauseBtn.textContent = "일시정지";
      }
    }
  };

  mustEl<HTMLButtonElement>("btn-find-path").addEventListener("click", () => runPathSearch(false));
  mustEl<HTMLButtonElement>("btn-stim-path").addEventListener("click", () => runPathSearch(true));
  mustEl<HTMLButtonElement>("btn-clear-path").addEventListener("click", () => {
    scene.setHighlightedPath([]);
    pathResultEl.textContent = "경로 하이라이트가 해제되었습니다.";
  });
  pathResultEl.addEventListener("click", (e) => {
    const chip = (e.target as HTMLElement).closest<HTMLElement>("[data-nid]");
    if (!chip?.dataset.nid) return;
    const idx = simulator.indexById.get(chip.dataset.nid);
    if (idx !== undefined) {
      scene.selectNode(idx);
      scene.focusNode(idx);
    }
  });
  renderScopeLegend();

  // 2D 인접 행렬 모달 제어
  mustEl<HTMLButtonElement>("btn-open-matrix").addEventListener("click", () => matrixModal.open());
  mustEl<HTMLButtonElement>("btn-close-matrix").addEventListener("click", () => matrixModal.close());
  mustEl<HTMLDivElement>("matrix-modal").addEventListener("click", (e) => {
    if (e.target === e.currentTarget) matrixModal.close();
  });
  document.querySelectorAll<HTMLButtonElement>("[data-mfilter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-mfilter]").forEach((b) => b.classList.toggle("active", b === btn));
      matrixModal.setFilterMode(btn.dataset.mfilter as "all" | "chemical" | "electrical");
    });
  });
  matrixModal.setOnSelectPair((srcId, dstId) => {
    pathSrcInput.value = srcId;
    pathDstInput.value = dstId;
    runPathSearch(true);
    const idx = simulator.indexById.get(srcId);
    if (idx !== undefined) {
      scene.selectNode(idx);
      scene.focusNode(idx);
    }
  });

  const drawMuscleHeatmap = () => {
    const w = muscleCanvas.width;
    const h = muscleCanvas.height;
    muscleCtx.clearRect(0, 0, w, h);

    const padL = 16;
    const cellW = (w - padL - 4) / 24;
    const rowH = 16;

    muscleCtx.font = "600 9px ui-monospace, monospace";
    muscleCtx.fillStyle = "#94a3b8";
    muscleCtx.fillText("D", 4, 15);
    muscleCtx.fillText("V", 4, 37);

    for (let s = 0; s < 24; s++) {
      const x = padL + s * cellW;
      const d = simulator.dorsalMuscleWave[s];
      const v = simulator.ventralMuscleWave[s];

      // 등쪽(Dorsal): 딥네이비 -> 로즈/앰버 발광
      const dAlpha = 0.14 + Math.min(1, d * 1.4) * 0.86;
      muscleCtx.fillStyle = `rgba(251, 113, 133, ${dAlpha.toFixed(2)})`;
      muscleCtx.fillRect(x + 1, 4, cellW - 2, rowH);

      // 배쪽(Ventral): 딥네이비 -> 시안/에메랄드 발광
      const vAlpha = 0.14 + Math.min(1, v * 1.4) * 0.86;
      muscleCtx.fillStyle = `rgba(56, 189, 248, ${vAlpha.toFixed(2)})`;
      muscleCtx.fillRect(x + 1, 24, cellW - 2, rowH);

      // 하단 곡률 인디케이터(D-V 차이)
      const cVal = simulator.segmentCurvature[s];
      const barH = Math.min(8, Math.abs(cVal) * 24);
      muscleCtx.fillStyle = cVal >= 0 ? "#fb7185" : "#38bdf8";
      muscleCtx.fillRect(x + 2, 44, cellW - 4, Math.max(1.5, barH * 0.6));
    }
  };

  // 초기 데모 자극: 전방 촉각 회피(Anterior Touch) 회로를 지속 모드로 점화하여 즉시 살아있는 신경망 파동 표시
  const defaultCircuit = dataset.circuits[0];
  if (defaultCircuit) {
    activeCircuitId = defaultCircuit.id;
    const firstBtn = circuitList.querySelector<HTMLElement>(`[data-circuit-id="${defaultCircuit.id}"]`);
    firstBtn?.classList.add("active");
    sustainedChk.checked = true;
    simulator.params.sustainedStimulus = true;
    simulator.stimulate(defaultCircuit.stimulate, 2.1, 1.0, true);
  }

  loadingOverlay.classList.add("hidden");

  // 메인 애니메이션 루프
  let lastTime = performance.now();
  let hudAccum = 0;

  const animate = (now: number) => {
    requestAnimationFrame(animate);
    const dt = Math.min((now - lastTime) / 1000, 0.05);
    lastTime = now;

    simulator.step(dt);
    scene.renderFrame(dt);

    hudAccum += dt;
    if (hudAccum >= 0.08) {
      hudAccum = 0;
      const tel = simulator.getTelemetry();
      telTime.textContent = `${simulator.simTime.toFixed(2)} s`;
      telActive.textContent = `${tel.activeCount} / ${dataset.meta.counts.neurons}`;
      telMean.textContent = tel.meanActivity.toFixed(3);

      const top = simulator.getTopActiveNeurons(5, 0.08);
      telTopList.innerHTML =
        top.length === 0
          ? `<span style="color:#64748b">안정 상태 (회로 프리셋 또는 뉴런 더블클릭으로 자극)</span>`
          : top
              .map(
                (t) =>
                  `<span class="top-tag" data-nid="${t.id}">${t.id} ${t.activity.toFixed(2)}</span>`
              )
              .join("");

      drawMuscleHeatmap();
      drawMultiScope();
      if (matrixModal.isOpen) {
        matrixModal.render();
      }

      if (scene.selectedNodeIdx !== null) {
        inspActVal.textContent = simulator.activity[scene.selectedNodeIdx].toFixed(3);
        drawSparkline(scene.selectedNodeIdx);
      }
    }
  };

  requestAnimationFrame(animate);
}

bootstrap().catch((err) => {
  console.error("앱 초기화 오류:", err);
  const el = document.getElementById("loading-overlay");
  if (el) {
    el.innerHTML = `<p style="color:#fda4af">초기화 오류: ${String(err)}</p>`;
  }
});
