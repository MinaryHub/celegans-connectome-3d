import "./ui/styles.css";
import type { ConnectomeDataset, ConnectomeEdge, ConnectomeNode, PrimaryRole } from "./types/connectome.ts";
import { ConnectomeSimulator } from "./sim/ConnectomeSimulator.ts";
import { SynapticPathFinder, type SynapticPathResult } from "./sim/PathFinder.ts";
import { ConnectomeScene, type CameraPreset, type VisualTheme } from "./viz/ConnectomeScene.ts";
import { MatrixModal } from "./viz/MatrixModal.ts";
import { getInitialLocale, persistLocale, TRANSLATIONS, type Locale, type TranslationBundle } from "./ui/i18n.ts";

function mustEl<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing required DOM element: #${id}`);
  return el as T;
}

const isCompactViewport = (): boolean => window.innerWidth <= 960;

async function bootstrap(): Promise<void> {
  let locale: Locale = getInitialLocale();
  const tr = (): TranslationBundle => TRANSLATIONS[locale];

  const loadingOverlay = mustEl<HTMLDivElement>("loading-overlay");

  // Apply initial static text immediately so loading overlay matches active locale
  const applyStaticDomTranslations = () => {
    const t = tr();
    document.documentElement.lang = locale;
    document.title = t.pageTitle;

    document.querySelectorAll<HTMLElement>("[data-i18n]").forEach((el) => {
      const key = el.dataset.i18n as keyof TranslationBundle;
      const val = t[key];
      if (typeof val === "string") {
        el.textContent = val;
      }
    });
    document.querySelectorAll<HTMLInputElement>("[data-i18n-placeholder]").forEach((el) => {
      const key = el.dataset.i18nPlaceholder as keyof TranslationBundle;
      const val = t[key];
      if (typeof val === "string") {
        el.placeholder = val;
      }
    });
    document.querySelectorAll<HTMLElement>("[data-i18n-title]").forEach((el) => {
      const key = el.dataset.i18nTitle as keyof TranslationBundle;
      const val = t[key];
      if (typeof val === "string") {
        el.title = val;
      }
    });
  };
  applyStaticDomTranslations();

  const dataUrl = `${import.meta.env.BASE_URL}data/connectome.json`;
  const res = await fetch(dataUrl);
  if (!res.ok) {
    loadingOverlay.innerHTML = `<p style="color:#fda4af">${tr().loadError(res.status)}</p>`;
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
    simulator,
    locale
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

  // 모바일 좌측 드로어 제어
  const leftPanel = mustEl<HTMLElement>("left-panel");
  const mobileBackdrop = mustEl<HTMLDivElement>("mobile-backdrop");
  const mobileControlsBtn = mustEl<HTMLButtonElement>("btn-mobile-controls");
  const closeLeftBtn = mustEl<HTMLButtonElement>("btn-close-left");
  let leftDrawerOpen = false;

  const setLeftDrawerOpen = (open: boolean) => {
    leftDrawerOpen = open;
    leftPanel.classList.toggle("mobile-open", open);
    mobileBackdrop.classList.toggle("hidden", !open);
    mobileControlsBtn.classList.toggle("active", open);
  };

  mobileControlsBtn.addEventListener("click", () => {
    if (!leftDrawerOpen && isCompactViewport() && scene.selectedNodeIdx !== null) {
      scene.selectNode(null);
    }
    setLeftDrawerOpen(!leftDrawerOpen);
  });
  closeLeftBtn.addEventListener("click", () => setLeftDrawerOpen(false));
  mobileBackdrop.addEventListener("click", () => setLeftDrawerOpen(false));

  // 요약 통계 렌더링
  const statsEl = mustEl<HTMLDivElement>("dataset-stats");
  const renderDatasetStats = () => {
    const t = tr();
    const c = dataset.meta.counts;
    statsEl.innerHTML = `
      <div class="stat-card"><div class="k">${t.statNeuronsMuscles}</div><div class="v">${c.neurons} / ${c.muscles}</div></div>
      <div class="stat-card"><div class="k">${t.statSynapses}</div><div class="v">${c.chemicalSynapses.toLocaleString()} / ${(c.gapJunctions + c.nmjSynapses).toLocaleString()}</div></div>
      <div class="stat-card"><div class="k">${t.statReceptorMatched}</div><div class="v">${c.receptorMatchedSynapses}</div></div>
      <div class="stat-card"><div class="k">${t.statInhibitory}</div><div class="v">${c.totalChemicalInhibitory}</div></div>
    `;
  };

  // 시뮬레이션 제어 바인딩
  const playPauseBtn = mustEl<HTMLButtonElement>("btn-play-pause");
  const resetBtn = mustEl<HTMLButtonElement>("btn-reset-sim");
  const sustainedChk = mustEl<HTMLInputElement>("chk-sustained");

  const updatePlayPauseLabel = () => {
    playPauseBtn.textContent = simulator.running ? tr().pause : tr().play;
  };

  // 행동 회로 프리셋 버튼 구성
  const circuitList = mustEl<HTMLDivElement>("circuit-list");
  let activeCircuitId: string | null = null;

  const renderCircuitList = () => {
    const t = tr();
    circuitList.innerHTML = "";
    for (const circuit of dataset.circuits) {
      const localized = t.circuits[circuit.id];
      const name = localized?.name ?? circuit.name;
      const desc = localized?.description ?? circuit.description;
      const btn = document.createElement("button");
      btn.className = "circuit-btn";
      if (circuit.id === activeCircuitId) btn.classList.add("active");
      btn.dataset.circuitId = circuit.id;
      btn.innerHTML = `
        <div class="circuit-name">
          <span>${name}</span>
          <span style="font-size:10px;color:#38bdf8;white-space:nowrap">${circuit.stimulate.length} ${t.neuronCountUnit}</span>
        </div>
        <div class="circuit-desc">${desc}</div>
      `;
      btn.addEventListener("click", () => {
        activeCircuitId = circuit.id;
        circuitList.querySelectorAll(".circuit-btn").forEach((el) => {
          el.classList.toggle("active", (el as HTMLElement).dataset.circuitId === activeCircuitId);
        });
        simulator.stimulate(circuit.stimulate, 1.85, 0.9, true);
        scene.triggerStimulusWave(circuit.stimulate);
        if (!simulator.running) {
          simulator.running = true;
          updatePlayPauseLabel();
        }
        if (isCompactViewport()) {
          setLeftDrawerOpen(false);
        }
      });
      circuitList.appendChild(btn);
    }
  };

  playPauseBtn.addEventListener("click", () => {
    simulator.running = !simulator.running;
    updatePlayPauseLabel();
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
  bindSlider("sl-bloom", "val-bloom", (v) => scene.setBloomStrength(v));
  bindSlider(
    "sl-min-weight",
    "val-min-weight",
    (v) => {
      scene.visibility.minWeight = Math.round(v);
      scene.applyVisibility();
    },
    0
  );

  // 그래픽 테마 프리셋 전환
  const bloomInput = mustEl<HTMLInputElement>("sl-bloom");
  const bloomValLabel = mustEl<HTMLSpanElement>("val-bloom");
  const themeButtons = Array.from(document.querySelectorAll<HTMLButtonElement>("[data-theme]"));
  themeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const theme = btn.dataset.theme as VisualTheme;
      themeButtons.forEach((b) => b.classList.toggle("active", b === btn));
      const nextBloom = scene.setVisualTheme(theme);
      bloomInput.value = nextBloom.toFixed(2);
      bloomValLabel.textContent = nextBloom.toFixed(2);
    });
  });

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
  bindLayer("chk-roam", (v) => (scene.visibility.freeRoam = v));
  bindLayer("chk-follow", (v) => (scene.visibility.followWorm = v));
  bindLayer("chk-curved", (v) => (scene.visibility.curvedEdges = v));
  bindLayer("chk-labels", (v) => (scene.visibility.showLabels = v));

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

  // 카메라 프리셋 + 자동 회전 + 시네마 모드(HUD 숨김)
  const camButtons = Array.from(document.querySelectorAll<HTMLButtonElement>("[data-cam]"));
  camButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = btn.dataset.cam as CameraPreset;
      camButtons.forEach((b) => b.classList.toggle("active", b === btn));
      scene.setCameraPreset(preset);
    });
  });

  let autoRotateOn = false;
  const autoRotateBtn = mustEl<HTMLButtonElement>("btn-auto-rotate");
  autoRotateBtn.addEventListener("click", () => {
    autoRotateOn = !autoRotateOn;
    autoRotateBtn.classList.toggle("active", autoRotateOn);
    scene.setAutoRotate(autoRotateOn);
  });

  const appRoot = mustEl<HTMLDivElement>("app");
  const cinemaBtn = mustEl<HTMLButtonElement>("btn-cinema-mode");
  const restoreHudBtn = mustEl<HTMLButtonElement>("btn-restore-hud");
  let cinemaMode = false;
  const setCinemaMode = (enabled: boolean) => {
    cinemaMode = enabled;
    if (enabled && leftDrawerOpen) setLeftDrawerOpen(false);
    appRoot.classList.toggle("cinema-mode", cinemaMode);
    cinemaBtn.classList.toggle("active", cinemaMode);
    restoreHudBtn.classList.toggle("hidden", !cinemaMode);
  };
  cinemaBtn.addEventListener("click", () => setCinemaMode(!cinemaMode));
  restoreHudBtn.addEventListener("click", () => setCinemaMode(false));
  window.addEventListener("keydown", (e) => {
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA") return;
    if (e.key === "h" || e.key === "H") {
      setCinemaMode(!cinemaMode);
    } else if (e.key === "Escape" && leftDrawerOpen) {
      setLeftDrawerOpen(false);
    }
  });

  // 뉴런 검색 자동완성
  const searchInput = mustEl<HTMLInputElement>("neuron-search");
  const searchResults = mustEl<HTMLDivElement>("search-results");
  const neuronNodes = dataset.nodes.filter((n) => n.kind === "neuron");

  const renderSearch = (query: string) => {
    const t = tr();
    const q = query.trim().toUpperCase();
    if (!q) {
      searchResults.classList.add("hidden");
      return;
    }
    const matches = neuronNodes
      .filter((n) => n.id.toUpperCase().includes(q) || n.neurotransmitters.some((nt) => nt.toUpperCase().includes(q)))
      .slice(0, 12);
    if (matches.length === 0) {
      searchResults.innerHTML = `<div class="search-item"><span>${t.searchNoMatch}</span></div>`;
    } else {
      searchResults.innerHTML = matches
        .map(
          (n) => `
          <div class="search-item" data-nid="${n.id}">
            <strong>${n.id}</strong>
            <span>${t.roleLabels[n.primaryRole]} · ${n.neurotransmitters.join(", ") || "N/A"}</span>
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
          searchInput.blur();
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

  let activeConnTab: "out" | "in" | "gap" = "out";

  const renderConnections = (node: ConnectomeNode) => {
    const t = tr();
    const outs = outEdgesByNode.get(node.id) ?? [];
    const ins = inEdgesByNode.get(node.id) ?? [];
    const gaps = gapEdgesByNode.get(node.id) ?? [];
    cntOut.textContent = String(outs.length);
    cntIn.textContent = String(ins.length);
    cntGap.textContent = String(gaps.length);

    const list = activeConnTab === "out" ? outs : activeConnTab === "in" ? ins : gaps;
    if (list.length === 0) {
      inspConns.innerHTML = `<li class="conn-item"><span style="color:#94a3b8">${t.noConnections}</span></li>`;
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
    if (isCompactViewport() && leftDrawerOpen) {
      setLeftDrawerOpen(false);
    }
    const t = tr();
    const node = scene.getNodeByIndex(nodeIdx);
    inspector.classList.remove("hidden");
    inspId.textContent = node.id;
    inspRole.textContent = t.roleLabels[node.primaryRole];
    inspPol.textContent = node.polarity === "inhibitory" ? t.polInhibitory : t.polExcitatory;
    inspPol.className = `badge ${node.polarity}`;
    inspSystem.textContent = t.systemLabels[node.system];

    inspMeta.innerHTML = `
      <dt>${t.metaNT}</dt><dd>${node.neurotransmitters.join(", ") || t.metaUnknown}</dd>
      <dt>${t.metaRoles}</dt><dd>${node.roles.join(", ")}</dd>
      <dt>${t.metaPos}</dt><dd>x=${node.rawPosition.x}, y=${node.rawPosition.y}, z=${node.rawPosition.z}</dd>
      <dt>${t.metaDegree}</dt><dd>In ${node.inDegree} · Out ${node.outDegree} · Gap ${node.gapDegree}</dd>
      <dt>${t.metaReceptors}</dt><dd>${node.receptors.slice(0, 6).join(", ") || "—"}</dd>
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
    scene.triggerStimulusWave([node.id]);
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
      const t = tr();
      const n = scene.getNodeByIndex(nodeIdx);
      const act = simulator.activity[nodeIdx];
      tooltip.innerHTML = `
        <strong>${n.id}</strong> <span style="color:#94a3b8">(${t.roleLabels[n.primaryRole]})</span><br/>
        ${t.tooltipNT}: ${n.neurotransmitters.join(", ") || "—"} · ${t.tooltipActivity}: <strong style="color:#38bdf8">${act.toFixed(2)}</strong>
      `;
      tooltip.style.left = `${cx + 14}px`;
      tooltip.style.top = `${cy + 14}px`;
      tooltip.classList.remove("hidden");
    },
    onDoubleClick: (nodeIdx) => {
      const n = scene.getNodeByIndex(nodeIdx);
      simulator.stimulate([n.id], 1.9, 0.85, false);
      scene.triggerStimulusWave([n.id]);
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

  // HiDPI 2D 캔버스 보정 유틸
  const setupHiDpiCanvas = (canvas: HTMLCanvasElement, cssW: number, cssH: number) => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: cssW, h: cssH };
  };

  const chartSetup = setupHiDpiCanvas(chartCanvas, 256, 70);

  const drawSparkline = (nodeIdx: number) => {
    const hist = simulator.getNodeHistory(nodeIdx);
    const { ctx, w, h } = chartSetup;
    ctx.clearRect(0, 0, w, h);

    // 미세 오실로스코프 격자
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const frac of [0.25, 0.5, 0.75]) {
      ctx.moveTo(0, h * frac);
      ctx.lineTo(w, h * frac);
    }
    ctx.stroke();

    // 그라데이션 영역 채우기
    const areaGrad = ctx.createLinearGradient(0, 4, 0, h);
    areaGrad.addColorStop(0, "rgba(56, 189, 248, 0.34)");
    areaGrad.addColorStop(1, "rgba(56, 189, 248, 0.0)");
    ctx.beginPath();
    for (let i = 0; i < hist.length; i++) {
      const x = (i / (hist.length - 1)) * w;
      const y = h - 6 - hist[i] * (h - 12);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.lineTo(w, h);
    ctx.lineTo(0, h);
    ctx.closePath();
    ctx.fillStyle = areaGrad;
    ctx.fill();

    // 발광 파형 선
    ctx.save();
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.shadowColor = "rgba(56, 189, 248, 0.85)";
    ctx.shadowBlur = 7;
    ctx.beginPath();
    for (let i = 0; i < hist.length; i++) {
      const x = (i / (hist.length - 1)) * w;
      const y = h - 6 - hist[i] * (h - 12);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  };

  const muscleCanvas = mustEl<HTMLCanvasElement>("muscle-heatmap");
  const muscleSetup = setupHiDpiCanvas(muscleCanvas, 242, 54);

  // 최단 시냅스 경로 탐색기 & 멀티-뉴런 동시 오실로스코프
  const SCOPE_COLORS = ["#38bdf8", "#fde047", "#34d399", "#f472b6", "#a78bfa", "#fb923c"];
  const pathSrcInput = mustEl<HTMLInputElement>("path-src");
  const pathDstInput = mustEl<HTMLInputElement>("path-dst");
  const pathGapChk = mustEl<HTMLInputElement>("chk-path-gap");
  const pathResultEl = mustEl<HTMLDivElement>("path-result");
  const multiScopeCanvas = mustEl<HTMLCanvasElement>("multi-scope");
  const multiScopeSetup = setupHiDpiCanvas(multiScopeCanvas, 242, 72);
  const multiScopeLegend = mustEl<HTMLDivElement>("multi-scope-legend");
  let scopeNodeIds: string[] = ["ALML", "AVDL", "AVAL", "DA1"];
  let lastPathResult: SynapticPathResult | null = null;
  let lastPathStatus: "idle" | "cleared" | "found" | "not_found" = "idle";
  let lastPathQuery = { src: "", dst: "" };

  const renderScopeLegend = () => {
    multiScopeLegend.innerHTML = scopeNodeIds
      .slice(0, SCOPE_COLORS.length)
      .map((id, i) => `<span><i class="dot" style="background:${SCOPE_COLORS[i]}"></i>${id}</span>`)
      .join("");
  };

  const renderPathResult = () => {
    const t = tr();
    if (lastPathStatus === "idle") {
      pathResultEl.textContent = t.pathIdleHint;
      return;
    }
    if (lastPathStatus === "cleared") {
      pathResultEl.textContent = t.pathClearedHint;
      return;
    }
    if (lastPathStatus === "not_found" || !lastPathResult) {
      pathResultEl.innerHTML = `<span style="color:#fda4af">${t.pathNotFound(lastPathQuery.src, lastPathQuery.dst)}</span>`;
      return;
    }
    const res = lastPathResult;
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
      <div style="margin-bottom:4px;color:#e2e8f0">${t.pathSummary(res.hops, res.totalWeight)}</div>
      <div class="path-chain">${chainHtml}</div>
    `;
  };

  const drawMultiScope = () => {
    const { ctx, w, h } = multiScopeSetup;
    ctx.clearRect(0, 0, w, h);

    // 배경 격자선
    ctx.strokeStyle = "rgba(148, 163, 184, 0.11)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const frac of [0.25, 0.5, 0.75]) {
      ctx.moveTo(0, h * frac);
      ctx.lineTo(w, h * frac);
    }
    ctx.stroke();

    const list = scopeNodeIds.slice(0, SCOPE_COLORS.length);
    for (let k = 0; k < list.length; k++) {
      const idx = simulator.indexById.get(list[k]);
      if (idx === undefined) continue;
      const hist = simulator.getNodeHistory(idx);
      ctx.save();
      ctx.strokeStyle = SCOPE_COLORS[k];
      ctx.shadowColor = SCOPE_COLORS[k];
      ctx.shadowBlur = 5;
      ctx.lineWidth = 1.65;
      ctx.beginPath();
      for (let i = 0; i < hist.length; i++) {
        const x = (i / (hist.length - 1)) * w;
        const y = h - 5 - hist[i] * (h - 10);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    }
  };

  const runPathSearch = (stimulateSource = false) => {
    const src = pathSrcInput.value.trim();
    const dst = pathDstInput.value.trim();
    lastPathQuery = { src, dst };
    const res = pathFinder.findPath(src, dst, {
      includeGapJunctions: pathGapChk.checked,
      mode: "weighted",
    });

    if (!res) {
      lastPathResult = null;
      lastPathStatus = "not_found";
      scene.setHighlightedPath([]);
      renderPathResult();
      return;
    }

    lastPathResult = res;
    lastPathStatus = "found";
    scene.setHighlightedPath(res.nodes);
    scopeNodeIds = res.nodes.slice(0, SCOPE_COLORS.length);
    renderScopeLegend();
    renderPathResult();

    if (stimulateSource) {
      simulator.stimulate([res.nodes[0]], 2.15, 1.0, true);
      scene.triggerStimulusWave([res.nodes[0]]);
      if (!simulator.running) {
        simulator.running = true;
        updatePlayPauseLabel();
      }
      if (isCompactViewport()) {
        setLeftDrawerOpen(false);
      }
    }
  };

  mustEl<HTMLButtonElement>("btn-find-path").addEventListener("click", () => runPathSearch(false));
  mustEl<HTMLButtonElement>("btn-stim-path").addEventListener("click", () => runPathSearch(true));
  mustEl<HTMLButtonElement>("btn-clear-path").addEventListener("click", () => {
    lastPathResult = null;
    lastPathStatus = "cleared";
    scene.setHighlightedPath([]);
    renderPathResult();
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
  mustEl<HTMLButtonElement>("btn-open-matrix").addEventListener("click", () => {
    if (leftDrawerOpen) setLeftDrawerOpen(false);
    matrixModal.open();
  });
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
    const { ctx, w, h } = muscleSetup;
    ctx.clearRect(0, 0, w, h);

    const padL = 16;
    const cellW = (w - padL - 4) / 24;
    const rowH = 15;

    ctx.font = "700 9px ui-monospace, monospace";
    ctx.fillStyle = "#fb7185";
    ctx.fillText("D", 4, 15);
    ctx.fillStyle = "#38bdf8";
    ctx.fillText("V", 4, 35);

    for (let s = 0; s < 24; s++) {
      const x = padL + s * cellW;
      const d = simulator.dorsalMuscleWave[s];
      const v = simulator.ventralMuscleWave[s];

      // 등쪽(Dorsal): 딥네이비 -> 로즈/앰버 발광 셀
      const dNorm = Math.min(1, d * 1.4);
      const dAlpha = 0.14 + dNorm * 0.86;
      ctx.fillStyle =
        dNorm > 0.65
          ? `rgba(253, 224, 71, ${dAlpha.toFixed(2)})`
          : `rgba(251, 113, 133, ${dAlpha.toFixed(2)})`;
      ctx.beginPath();
      ctx.roundRect(x + 1, 4, cellW - 2, rowH, 2.5);
      ctx.fill();

      // 배쪽(Ventral): 딥네이비 -> 시안/에메랄드 발광 셀
      const vNorm = Math.min(1, v * 1.4);
      const vAlpha = 0.14 + vNorm * 0.86;
      ctx.fillStyle =
        vNorm > 0.65
          ? `rgba(110, 231, 183, ${vAlpha.toFixed(2)})`
          : `rgba(56, 189, 248, ${vAlpha.toFixed(2)})`;
      ctx.beginPath();
      ctx.roundRect(x + 1, 23, cellW - 2, rowH, 2.5);
      ctx.fill();

      // 하단 곡률 인디케이터(D-V 차이)
      const cVal = simulator.segmentCurvature[s];
      const barH = Math.min(8, Math.abs(cVal) * 24);
      ctx.fillStyle = cVal >= 0 ? "#fb7185" : "#38bdf8";
      ctx.beginPath();
      ctx.roundRect(x + 2, 43, cellW - 4, Math.max(2, barH * 0.7), 1.5);
      ctx.fill();
    }
  };

  // 한영 언어 전환 핸들러 (기본값: 영어)
  const langButtons = Array.from(document.querySelectorAll<HTMLButtonElement>("[data-lang]"));
  // 실시간 유영 상태 배지 갱신
  const telBehavior = mustEl<HTMLElement>("tel-behavior");
  const updateBehaviorBadge = () => {
    const st = scene.locomotionState;
    telBehavior.textContent = tr().behaviorLabels[st];
    telBehavior.className = `behavior-pill ${st}`;
  };

  const setLocale = (next: Locale) => {
    locale = next;
    persistLocale(next);
    langButtons.forEach((b) => b.classList.toggle("active", b.dataset.lang === next));
    applyStaticDomTranslations();
    updatePlayPauseLabel();
    updateBehaviorBadge();
    renderDatasetStats();
    renderCircuitList();
    renderPathResult();
    matrixModal.setLocale(next);
    scene.setLocale(next);
    if (scene.selectedNodeIdx !== null) {
      renderInspector(scene.selectedNodeIdx);
    }
    if (searchInput.value.trim()) {
      renderSearch(searchInput.value);
    }
  };

  langButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const next = btn.dataset.lang as Locale;
      if (next !== locale) setLocale(next);
    });
  });

  // 초기 데모 자극: 전진 유영 · 근육 파동(Locomotion) 회로를 지속 점화하여 즉시 살아있는 3D 유영 시연
  const defaultCircuit =
    dataset.circuits.find((c) => c.id === "locomotion") ?? dataset.circuits[0];
  if (defaultCircuit) {
    activeCircuitId = defaultCircuit.id;
    sustainedChk.checked = true;
    simulator.params.sustainedStimulus = true;
    simulator.stimulate(defaultCircuit.stimulate, 2.1, 1.0, true);
    scene.triggerStimulusWave(defaultCircuit.stimulate);
  }

  // 초기 언어 적용 (영어 기본, 저장된 설정이 있으면 복원)
  setLocale(locale);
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
      updateBehaviorBadge();

      const top = simulator.getTopActiveNeurons(5, 0.08);
      telTopList.innerHTML =
        top.length === 0
          ? `<span style="color:#64748b">${tr().telRestingHint}</span>`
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
  console.error("App initialization error:", err);
  const el = document.getElementById("loading-overlay");
  if (el) {
    const t = TRANSLATIONS[getInitialLocale()];
    el.innerHTML = `<p style="color:#fda4af">${t.initError(String(err))}</p>`;
  }
});
