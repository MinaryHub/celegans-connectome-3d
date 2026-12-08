import type { ConnectomeNode, PrimaryRole } from "../types/connectome.ts";

export type Locale = "en" | "ko";

const STORAGE_KEY = "celegans-connectome-locale";

export function getInitialLocale(): Locale {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === "ko" || saved === "en") return saved;
  } catch {
    // Ignore storage access errors in restricted contexts
  }
  return "en";
}

export function persistLocale(locale: Locale): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, locale);
  } catch {
    // Ignore storage access errors
  }
}

export interface TranslationBundle {
  pageTitle: string;
  subtitle: string;
  searchPlaceholder: string;
  searchNoMatch: string;
  controlsBtn: string;
  controlsDrawerTitle: string;
  camLateral: string;
  camLateralTitle: string;
  camHead: string;
  camHeadTitle: string;
  camDorsal: string;
  camDorsalTitle: string;
  camTail: string;
  camTailTitle: string;
  autoRotate: string;
  autoRotateTitle: string;
  cinemaMode: string;
  cinemaModeTitle: string;
  matrixBtn: string;
  matrixBtnTitle: string;
  restoreHud: string;
  restoreHudTitle: string;
  secStimulus: string;
  neuronCountUnit: string;
  pause: string;
  play: string;
  resetPotential: string;
  sustained: string;
  sustainedTitle: string;
  secDynamics: string;
  chemGain: string;
  gapGain: string;
  inhScale: string;
  decayRate: string;
  receptorPolarity: string;
  receptorPolarityTitle: string;
  secVisualization: string;
  themeDarkfield: string;
  themeCyber: string;
  themeBiolab: string;
  layerChemical: string;
  layerElectrical: string;
  layerPulses: string;
  layerMuscles: string;
  layerBody: string;
  layerUndulation: string;
  layerFreeRoam: string;
  layerFollowWorm: string;
  layerCurved: string;
  layerLabels: string;
  bloomIntensity: string;
  minWeight: string;
  rolePillSensory: string;
  rolePillInterneuron: string;
  rolePillMotor: string;
  rolePillPharyngeal: string;
  rolePillUnknown: string;
  secPath: string;
  pathFromPlaceholder: string;
  pathToPlaceholder: string;
  pathFind: string;
  pathIncludeGap: string;
  pathStimSource: string;
  pathClear: string;
  pathIdleHint: string;
  pathClearedHint: string;
  pathNotFound: (src: string, dst: string) => string;
  pathSummary: (hops: number, totalWeight: number) => string;
  secMuscleWave: string;
  muscleHead: string;
  muscleLegendMid: string;
  muscleTail: string;
  secStats: string;
  statNeuronsMuscles: string;
  statSynapses: string;
  statReceptorMatched: string;
  statInhibitory: string;
  stimulateNode: string;
  focusNode: string;
  gradedPotential: string;
  bioMetadata: string;
  topConnections: string;
  tabOut: string;
  tabIn: string;
  tabGap: string;
  noConnections: string;
  polInhibitory: string;
  polExcitatory: string;
  metaNT: string;
  metaRoles: string;
  metaPos: string;
  metaDegree: string;
  metaReceptors: string;
  metaUnknown: string;
  tooltipNT: string;
  tooltipActivity: string;
  telSimTime: string;
  telActiveNeurons: string;
  telMeanPotential: string;
  telBehavior: string;
  telTopFiring: string;
  telRestingHint: string;
  axisHintDesktop: string;
  axisHintMobile: string;
  matrixTitle: string;
  matrixSubtitle: string;
  matrixAll: string;
  matrixChem: string;
  matrixGap: string;
  matrixLegendExc: string;
  matrixLegendInh: string;
  matrixLegendGap: string;
  matrixLegendActive: string;
  matrixHoverDefault: string;
  matrixStatNodes: string;
  matrixStatNodesVal: (n: number) => string;
  matrixStatDensity: string;
  matrixStatMeanDeg: string;
  matrixStatChemGap: string;
  matrixNoDirectEdge: string;
  loadingText: string;
  loadError: (status: number) => string;
  initError: (err: string) => string;
  roleLabels: Record<PrimaryRole, string>;
  matrixRoleShort: Record<PrimaryRole, string>;
  systemLabels: Record<ConnectomeNode["system"], string>;
  circuits: Record<string, { name: string; description: string }>;
  behaviorLabels: Record<"forward" | "reversal" | "omega" | "foraging" | "stationary", string>;
  labels3d: {
    anteriorSub: string;
    nerveRingSub: string;
    posteriorSub: string;
  };
}

export const TRANSLATIONS: Record<Locale, TranslationBundle> = {
  en: {
    pageTitle: "C. elegans Connectome 3D — Whole-Brain Neural Network & Signal Simulator",
    subtitle: "302-Neuron Hermaphrodite Digital Connectome · Real-Time Signal Propagation",
    searchPlaceholder: "Search neuron (e.g. AVAL, ALML, ASHL, DA1...)",
    searchNoMatch: "No matching neurons",
    controlsBtn: "Controls",
    controlsDrawerTitle: "Simulation & Graphics",
    camLateral: "Lateral",
    camLateralTitle: "Full lateral view",
    camHead: "Head Ring",
    camHeadTitle: "Head nerve ring close-up",
    camDorsal: "Dorsal",
    camDorsalTitle: "Dorsal top-down view",
    camTail: "Tail",
    camTailTitle: "Tail ganglion close-up",
    autoRotate: "Auto Orbit",
    autoRotateTitle: "Toggle camera auto-orbit",
    cinemaMode: "Cinema",
    cinemaModeTitle: "Hide HUD for full-screen 3D view (Shortcut: H)",
    matrixBtn: "2D Matrix",
    matrixBtnTitle: "Open 302×302 connectome adjacency matrix",
    restoreHud: "Show HUD (H)",
    restoreHudTitle: "Restore HUD (Shortcut: H)",
    secStimulus: "Behavioral Circuit Stimulus Presets",
    neuronCountUnit: "neurons",
    pause: "Pause",
    play: "Play",
    resetPotential: "Reset",
    sustained: "Sustained",
    sustainedTitle: "Continuously stimulate the selected behavioral circuit",
    secDynamics: "Simulation Dynamics",
    chemGain: "Chemical Synapse Gain",
    gapGain: "Gap Junction Coupling",
    inhScale: "GABA Inhibition Scale",
    decayRate: "Membrane Leak Decay",
    receptorPolarity: "Receptor-Specific Polarity (GluCl·ACh·5-HT)",
    receptorPolarityTitle: "Apply postsynaptic receptor-matched inhibitory/excitatory polarity (654 matched synapses)",
    secVisualization: "Visualization Layers · Graphics",
    themeDarkfield: "Dark-Field",
    themeCyber: "Cyber Neon",
    themeBiolab: "Bio Lab",
    layerChemical: "Chemical Synapses",
    layerElectrical: "Gap Junctions",
    layerPulses: "Signal Pulses",
    layerMuscles: "Muscles · NMJ",
    layerBody: "Worm Cuticle",
    layerUndulation: "Body Undulation",
    layerFreeRoam: "3D Free Swim",
    layerFollowWorm: "Follow Camera",
    layerCurved: "Curved Axons",
    layerLabels: "3D Anatomy Labels",
    bloomIntensity: "Bloom Glow Intensity",
    minWeight: "Min Synapse Weight",
    rolePillSensory: "Sensory",
    rolePillInterneuron: "Inter",
    rolePillMotor: "Motor",
    rolePillPharyngeal: "Pharynx",
    rolePillUnknown: "CAN",
    secPath: "Shortest Synaptic Path · Multi-Scope",
    pathFromPlaceholder: "From",
    pathToPlaceholder: "To",
    pathFind: "Find",
    pathIncludeGap: "Include Gap",
    pathStimSource: "Stim Source",
    pathClear: "Clear",
    pathIdleHint: "Enter source and target neurons, then click Find.",
    pathClearedHint: "Path highlight cleared.",
    pathNotFound: (src, dst) => `No synaptic path found (${src || "?"} → ${dst || "?"}).`,
    pathSummary: (hops, totalWeight) => `<strong>${hops} hops</strong> · Total weight ${totalWeight}`,
    secMuscleWave: "Body Wall Muscle Wave (24 Segments · D/V)",
    muscleHead: "Head (01)",
    muscleLegendMid: "D: Dorsal · V: Ventral",
    muscleTail: "Tail (24)",
    secStats: "Digital Connectome Summary (OpenWorm)",
    statNeuronsMuscles: "Neurons · Muscles",
    statSynapses: "Chem · Gap+NMJ",
    statReceptorMatched: "Receptor-Matched",
    statInhibitory: "Inhibitory (Total)",
    stimulateNode: "Inject Stimulus",
    focusNode: "Focus Camera",
    gradedPotential: "Live Graded Potential",
    bioMetadata: "Biological Metadata",
    topConnections: "Top Synaptic Connections (Tap to jump)",
    tabOut: "Out",
    tabIn: "In",
    tabGap: "Gap",
    noConnections: "No connections",
    polInhibitory: "Inhibitory (GABA)",
    polExcitatory: "Excitatory",
    metaNT: "Neurotrans.",
    metaRoles: "Anatomy",
    metaPos: "3D Pos (µm)",
    metaDegree: "Degree",
    metaReceptors: "Receptors",
    metaUnknown: "Unclassified",
    tooltipNT: "NT",
    tooltipActivity: "Activity",
    telSimTime: "SIM TIME",
    telActiveNeurons: "ACTIVE (>0.15)",
    telMeanPotential: "MEAN POT.",
    telBehavior: "LOCOMOTION",
    telTopFiring: "TOP FIRING",
    telRestingHint: "Resting (pick a circuit or double-click a neuron)",
    axisHintDesktop: "Click: Select · Dbl-Click: Stimulate · Drag: Orbit · Scroll: Zoom",
    axisHintMobile: "Tap: Select · Pinch: Zoom · Drag: Orbit",
    matrixTitle: "302×302 Connectome Adjacency Matrix",
    matrixSubtitle: "Row (Source) → Col (Target) · Sorted by Role × Anterior-Posterior Axis · Live Firing Overlay",
    matrixAll: "All",
    matrixChem: "Chemical",
    matrixGap: "Gap Junction",
    matrixLegendExc: "Chemical Excitatory",
    matrixLegendInh: "Inhibitory (Receptor/GABA)",
    matrixLegendGap: "Gap Junction (Electrical)",
    matrixLegendActive: "Live Active Synapse",
    matrixHoverDefault: "Hover a cell to inspect synapses, or click/tap to trace the shortest 3D path.",
    matrixStatNodes: "Ordered Nodes",
    matrixStatNodesVal: (n) => `${n} neurons (Role × A-P)`,
    matrixStatDensity: "Network Density",
    matrixStatMeanDeg: "Mean Degree",
    matrixStatChemGap: "Chemical / Gap",
    matrixNoDirectEdge: "No direct synapse (click to find shortest path)",
    loadingText: "Loading OpenWorm 302-neuron digital connectome...",
    loadError: (status) => `Failed to load connectome data (HTTP ${status})`,
    initError: (err) => `Initialization error: ${err}`,
    roleLabels: {
      sensory: "Sensory",
      interneuron: "Interneuron",
      motor: "Motor",
      pharyngeal: "Pharyngeal",
      unknown: "CAN (Unknown)",
      muscle: "Body Wall Muscle",
    },
    matrixRoleShort: {
      sensory: "Sensory",
      interneuron: "Inter",
      motor: "Motor",
      pharyngeal: "Pharynx",
      unknown: "CAN",
      muscle: "Muscle",
    },
    systemLabels: {
      somatic: "Somatic Nervous System",
      pharyngeal: "Pharyngeal Nervous System",
      muscular: "Body Wall Muscle System",
    },
    circuits: {
      "anterior-touch": {
        name: "Anterior Touch Avoidance",
        description: "Mechanosensory (ALML/R, AVM) → AVD/AVA command interneurons → backward locomotion",
      },
      "posterior-touch": {
        name: "Posterior Touch Escape",
        description: "Posterior touch (PLML/R, PVM) → PVC/AVB command interneurons → forward acceleration",
      },
      nociception: {
        name: "Nociceptive Withdrawal",
        description: "Polymodal nociceptors (ASHL/R, ADLL/R) → AVA/AVD/RIM rapid avoidance reflex",
      },
      chemotaxis: {
        name: "Chemotaxis · Foraging",
        description: "Gustatory & olfactory (ASEL/R, AWCL/R) → AIY/AIB/AIZ navigation interneurons",
      },
      pharyngeal: {
        name: "Pharyngeal Pumping",
        description: "Pharyngeal circuit (I1L/R, MCL/R) → autonomous 20-neuron feeding subnetwork",
      },
      locomotion: {
        name: "Forward Undulation Wave",
        description: "Command (AVBL/R, PVCL/R) & motor (DB1, VB2) → dorsal/ventral body wall undulation",
      },
    },
    behaviorLabels: {
      forward: "SWIM · FWD",
      reversal: "REVERSAL",
      omega: "OMEGA TURN",
      foraging: "FORAGING",
      stationary: "FIXED",
    },
    labels3d: {
      anteriorSub: "Head · Sensory Organs",
      nerveRingSub: "Central Ring · Pharynx",
      posteriorSub: "Tail Ganglion",
    },
  },
  ko: {
    pageTitle: "C. elegans Connectome 3D — 예쁜 꼬마선충 신경망 디지털화 · 시뮬레이터",
    subtitle: "예쁜 꼬마선충 자웅동체 302-뉴런 디지털 커넥톰 · 실시간 신호 전파 시뮬레이터",
    searchPlaceholder: "뉴런 검색 (예: AVAL, ALML, ASHL, DA1...)",
    searchNoMatch: "일치하는 뉴런 없음",
    controlsBtn: "제어 패널",
    controlsDrawerTitle: "시뮬레이션 · 그래픽 설정",
    camLateral: "측면 전체",
    camLateralTitle: "측면 전체 보기",
    camHead: "머리 신경환",
    camHeadTitle: "머리 신경환(Nerve Ring) 클로즈업",
    camDorsal: "등쪽 조감",
    camDorsalTitle: "등쪽(Dorsal) 위에서 보기",
    camTail: "꼬리",
    camTailTitle: "꼬리 신경절(Tail Ganglion)",
    autoRotate: "자동 회전",
    autoRotateTitle: "카메라 자동 궤도 회전 토글",
    cinemaMode: "시네마",
    cinemaModeTitle: "HUD 숨기고 전체화면 3D 감상 (단축키 H)",
    matrixBtn: "2D 행렬",
    matrixBtnTitle: "302×302 커넥톰 2D 인접 행렬 열기",
    restoreHud: "HUD 복원 (H)",
    restoreHudTitle: "HUD 복원 (단축키 H)",
    secStimulus: "행동 신경회로 자극 (Stimulus Presets)",
    neuronCountUnit: "뉴런",
    pause: "일시정지",
    play: "재생",
    resetPotential: "전위 리셋",
    sustained: "지속 자극",
    sustainedTitle: "체크 시 선택한 회로를 지속적으로 자극",
    secDynamics: "시뮬레이션 동역학 파라미터",
    chemGain: "화학 시냅스 이득",
    gapGain: "갭 정션 결합 강도",
    inhScale: "GABA 억제 배율",
    decayRate: "막전위 감쇠율 (Leak)",
    receptorPolarity: "수용체 정밀 극성 (GluCl·ACh·5-HT)",
    receptorPolarityTitle: "시냅스후 수용체(GluCl, LGC-46, MOD-1, DOP-3, EXP-1 등 654개 매칭) 기반 정밀 억제/흥분 분기 적용",
    secVisualization: "가시화 레이어 · 그래픽 프리셋",
    themeDarkfield: "암시야 형광",
    themeCyber: "사이버 네온",
    themeBiolab: "바이오 랩",
    layerChemical: "화학 시냅스",
    layerElectrical: "갭 정션(전기)",
    layerPulses: "신호 펄스 입자",
    layerMuscles: "체벽 근육 · NMJ",
    layerBody: "선충 체형 윤곽",
    layerUndulation: "체형 굽힘 연동",
    layerFreeRoam: "3D 자유 유영",
    layerFollowWorm: "카메라 추적",
    layerCurved: "곡선 축삭 섬유",
    layerLabels: "3D 해부학 라벨",
    bloomIntensity: "발광(Bloom) 강도",
    minWeight: "최소 시냅스 가중치 (표시 필터)",
    rolePillSensory: "감각",
    rolePillInterneuron: "개재",
    rolePillMotor: "운동",
    rolePillPharyngeal: "인두",
    rolePillUnknown: "CAN",
    secPath: "최단 시냅스 경로 · 멀티 오실로스코프",
    pathFromPlaceholder: "출발",
    pathToPlaceholder: "도착",
    pathFind: "탐색",
    pathIncludeGap: "갭 정션 포함",
    pathStimSource: "출발 자극",
    pathClear: "해제",
    pathIdleHint: "출발·도착 뉴런을 입력하고 탐색을 누르세요.",
    pathClearedHint: "경로 하이라이트가 해제되었습니다.",
    pathNotFound: (src, dst) => `경로를 찾을 수 없습니다 (${src || "?"} → ${dst || "?"}).`,
    pathSummary: (hops, totalWeight) => `<strong>${hops}홉</strong> · 총 가중치 ${totalWeight}`,
    secMuscleWave: "체벽 근육 파동 모니터 (24 체절 · 등/배)",
    muscleHead: "머리 (01)",
    muscleLegendMid: "D: 등쪽 · V: 배쪽 수축",
    muscleTail: "꼬리 (24)",
    secStats: "디지털 커넥톰 요약 (OpenWorm)",
    statNeuronsMuscles: "뉴런 · 근육",
    statSynapses: "화학 · 갭·NMJ",
    statReceptorMatched: "수용체 매칭 극성",
    statInhibitory: "억제 시냅스 (총)",
    stimulateNode: "이 뉴런 자극 주입",
    focusNode: "카메라 포커스",
    gradedPotential: "실시간 막전위 (Graded Potential)",
    bioMetadata: "생물학적 메타데이터",
    topConnections: "상위 시냅스 연결 (클릭하여 이동)",
    tabOut: "출력",
    tabIn: "입력",
    tabGap: "갭 정션",
    noConnections: "연결 없음",
    polInhibitory: "억제성 (GABA)",
    polExcitatory: "흥분성",
    metaNT: "신경전달물질",
    metaRoles: "해부학 역할",
    metaPos: "3D 좌표 (µm)",
    metaDegree: "시냅스 차수",
    metaReceptors: "주요 수용체",
    metaUnknown: "미확인",
    tooltipNT: "전달물질",
    tooltipActivity: "활성도",
    telSimTime: "SIM TIME",
    telActiveNeurons: "ACTIVE (>0.15)",
    telMeanPotential: "MEAN POT.",
    telBehavior: "유영 상태",
    telTopFiring: "TOP FIRING",
    telRestingHint: "안정 상태 (회로 프리셋 또는 뉴런 더블클릭으로 자극)",
    axisHintDesktop: "좌클릭: 선택 · 더블클릭: 자극 · 드래그: 회전 · 휠: 줌",
    axisHintMobile: "탭: 선택 · 핀치: 줌 · 드래그: 회전",
    matrixTitle: "302×302 커넥톰 인접 행렬 (Adjacency Matrix)",
    matrixSubtitle: "행(Source) → 열(Target) · 해부학적 역할 블록 × 전후축(머리→꼬리) 정렬 · 실시간 발화 오버레이",
    matrixAll: "전체",
    matrixChem: "화학",
    matrixGap: "갭 정션",
    matrixLegendExc: "화학 흥분",
    matrixLegendInh: "화학 억제(수용체/GABA)",
    matrixLegendGap: "갭 정션(전기)",
    matrixLegendActive: "실시간 활성 시냅스",
    matrixHoverDefault: "행렬 셀에 마우스를 올리면 시냅스 정보를 확인하고, 클릭하면 3D 최단 경로로 이동합니다.",
    matrixStatNodes: "정렬 노드",
    matrixStatNodesVal: (n) => `${n} 뉴런 (역할 × 전후축)`,
    matrixStatDensity: "네트워크 밀도",
    matrixStatMeanDeg: "평균 연결 차수",
    matrixStatChemGap: "화학 / 갭 정션",
    matrixNoDirectEdge: "직접 시냅스 없음 (클릭하여 최단 경로 탐색)",
    loadingText: "OpenWorm 302-뉴런 커넥톰 디지털 데이터 로딩 중...",
    loadError: (status) => `커넥톰 데이터 로드 실패 (HTTP ${status})`,
    initError: (err) => `초기화 오류: ${err}`,
    roleLabels: {
      sensory: "감각 (Sensory)",
      interneuron: "개재 (Interneuron)",
      motor: "운동 (Motor)",
      pharyngeal: "인두 (Pharyngeal)",
      unknown: "미분류 (CAN)",
      muscle: "체벽 근육 (Muscle)",
    },
    matrixRoleShort: {
      sensory: "감각",
      interneuron: "개재",
      motor: "운동",
      pharyngeal: "인두",
      unknown: "CAN",
      muscle: "근육",
    },
    systemLabels: {
      somatic: "체성 신경계 (Somatic Nervous System)",
      pharyngeal: "인두 신경계 (Pharyngeal Nervous System)",
      muscular: "체벽 근육계 (Body Wall Muscle)",
    },
    circuits: {
      "anterior-touch": {
        name: "전방 촉각 회피 (Anterior Touch)",
        description: "전방 기계감각 뉴런(ALML/R, AVM) 자극 → AVD/AVA 개재뉴런을 거쳐 후진 운동 회로로 전파",
      },
      "posterior-touch": {
        name: "후방 촉각 전진 (Posterior Touch)",
        description: "후방 기계감각 뉴런(PLML/R, PVM) 자극 → PVC/AVB 개재뉴런을 거쳐 전진 운동 회로로 전파",
      },
      nociception: {
        name: "유해 자극 회피 (Nociception)",
        description: "다중 유해감각 뉴런(ASHL/R, ADLL/R) 자극 → AVA/AVD/RIM 회피 반사 회로 활성화",
      },
      chemotaxis: {
        name: "화학주성 · 먹이 탐색 (Chemotaxis)",
        description: "미각·후각 뉴런(ASEL/R, AWCL/R) 자극 → AIY/AIB/AIZ 개재뉴런 탐색 경로",
      },
      pharyngeal: {
        name: "인두 펌핑 회로 (Pharyngeal)",
        description: "인두 신경계(I1L/R, MCL/R, M3L/R) 자극 → 독립적 인두 20-뉴런 서브네트워크 활성",
      },
      locomotion: {
        name: "전진 유영 · 근육 파동 (Locomotion)",
        description: "전진 지령 개재뉴런(AVBL/R, PVCL/R) 및 운동뉴런(DB1, VB2) 자극 → 등/배 체벽 근육 굽힘 파동",
      },
    },
    behaviorLabels: {
      forward: "전진 유영",
      reversal: "후진 회피",
      omega: "오메가 회전",
      foraging: "탐색 유영",
      stationary: "정지 고정",
    },
    labels3d: {
      anteriorSub: "머리 · 감각기관",
      nerveRingSub: "중추 신경환 · 인두",
      posteriorSub: "꼬리 신경절",
    },
  },
};
