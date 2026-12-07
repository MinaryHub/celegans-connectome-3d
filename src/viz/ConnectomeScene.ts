import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { ConnectomeDataset, ConnectomeNode, PrimaryRole } from "../types/connectome.ts";
import type { ConnectomeSimulator } from "../sim/ConnectomeSimulator.ts";

export interface VisibilityOptions {
  showChemical: boolean;
  showElectrical: boolean;
  showPulses: boolean;
  showMuscles: boolean;
  showBody: boolean;
  enableUndulation: boolean;
  minWeight: number;
  visibleRoles: Set<PrimaryRole>;
}

export type CameraPreset = "lateral" | "head" | "dorsal" | "tail";

const ROLE_COLORS: Record<PrimaryRole, THREE.Color> = {
  sensory: new THREE.Color("#38bdf8"),     // Cyan
  interneuron: new THREE.Color("#f59e0b"), // Amber
  motor: new THREE.Color("#10b981"),       // Emerald
  pharyngeal: new THREE.Color("#a78bfa"),  // Violet
  unknown: new THREE.Color("#94a3b8"),     // Slate (CANL/R)
  muscle: new THREE.Color("#fb7185"),      // Rose (body wall muscle)
};

const HOT_EXCITATORY = new THREE.Color("#fff3c4");
const HOT_INHIBITORY = new THREE.Color("#f43f5e");
const HIGHLIGHT_OUT = new THREE.Color("#38bdf8");
const HIGHLIGHT_IN = new THREE.Color("#fb923c");
const HIGHLIGHT_GAP = new THREE.Color("#2dd4bf");
const DIM_COLOR = new THREE.Color("#1e293b");

interface PulseParticle {
  edgeIdx: number;
  t: number;
  speed: number;
  srcPos: THREE.Vector3;
  dstPos: THREE.Vector3;
  isInhibitory: boolean;
  isElectrical: boolean;
}

/**
 * Three.js 기반 C. elegans 302-뉴런 + 95-근육 3D 커넥톰 렌더러.
 * - InstancedMesh로 302뉴런 및 95근육을 단일 드로우콜 렌더링
 * - LineSegments + 동적 Vertex Colors로 화학 시냅스/갭 정션/NMJ 가시화
 * - Points 기반 신호 펄스 입자로 활성 경로의 방향성 전파 시각화
 */
export class ConnectomeScene {
  private readonly container: HTMLElement;
  private readonly dataset: ConnectomeDataset;
  private readonly simulator: ConnectomeSimulator;

  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly controls: OrbitControls;

  private readonly neuronIndices: number[] = [];
  private readonly muscleIndices: number[] = [];
  private readonly basePositions: THREE.Vector3[] = [];
  private readonly nodePositions: THREE.Vector3[] = [];
  private readonly neuronMesh: THREE.InstancedMesh;
  private readonly muscleMesh: THREE.InstancedMesh;
  private readonly selectionHalo: THREE.Mesh;
  private readonly bodyGroup: THREE.Group;

  // 체형 굽힘(Body Undulation) 연동용 버퍼
  private bodyMinX = -70;
  private bodyMaxX = 70;
  private readonly spineDispY = new Float32Array(24);
  private bodyShellGeo!: THREE.BufferGeometry;
  private bodyShellRestPos!: Float32Array;
  private bodyAxisGeo!: THREE.BufferGeometry;
  private bodyAxisRestPos!: Float32Array;
  private nerveRingMesh!: THREE.Mesh;
  private nerveRingRestY = 5.5;
  private wasDeformed = false;

  // 최단 시냅스 경로 3D 하이라이트 오버레이
  private pathNodeIndices: number[] = [];
  private pathNodeSet = new Set<number>();
  private pathLine: THREE.Line;
  private pathLineGeo: THREE.BufferGeometry;
  private pathMarkers: THREE.Points;
  private pathMarkersGeo: THREE.BufferGeometry;

  private chemicalLines!: THREE.LineSegments;
  private electricalLines!: THREE.LineSegments;
  private nmjLines!: THREE.LineSegments;

  private chemicalEdgeIndices: number[] = [];
  private electricalEdgeIndices: number[] = [];
  private nmjEdgeIndices: number[] = [];

  // 신호 펄스 파티클 풀
  private readonly maxPulses = 900;
  private readonly pulseGeometry: THREE.BufferGeometry;
  private readonly pulsePositions: Float32Array;
  private readonly pulseColors: Float32Array;
  private readonly pulsePoints: THREE.Points;
  private readonly pulses: PulseParticle[] = [];

  private readonly raycaster = new THREE.Raycaster();
  private readonly pointer = new THREE.Vector2(-99, -99);
  private pointerDownPos = { x: 0, y: 0 };

  public selectedNodeIdx: number | null = null;
  public hoveredNodeIdx: number | null = null;
  private selectedNeighbors = new Map<number, "out" | "in" | "gap">();

  public visibility: VisibilityOptions = {
    showChemical: true,
    showElectrical: true,
    showPulses: true,
    showMuscles: false,
    showBody: true,
    enableUndulation: true,
    minWeight: 3,
    visibleRoles: new Set<PrimaryRole>(["sensory", "interneuron", "motor", "pharyngeal", "unknown"]),
  };

  private cameraLerpTargetPos: THREE.Vector3 | null = null;
  private cameraLerpLookAt: THREE.Vector3 | null = null;

  private readonly dummy = new THREE.Object3D();
  private readonly tempColor = new THREE.Color();

  private onSelectCallback?: (nodeIdx: number | null) => void;
  private onHoverCallback?: (nodeIdx: number | null, clientX: number, clientY: number) => void;
  private onDoubleClickCallback?: (nodeIdx: number) => void;

  private resizeObserver: ResizeObserver;

  constructor(container: HTMLElement, dataset: ConnectomeDataset, simulator: ConnectomeSimulator) {
    this.container = container;
    this.dataset = dataset;
    this.simulator = simulator;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#070b14");
    this.scene.fog = new THREE.FogExp2("#070b14", 0.0022);

    const w = Math.max(container.clientWidth, 1);
    const h = Math.max(container.clientHeight, 1);
    this.camera = new THREE.PerspectiveCamera(45, w / h, 0.5, 1200);
    this.camera.position.set(-10, 26, 155);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.minDistance = 8;
    this.controls.maxDistance = 380;
    this.controls.target.set(-10, 0, 0);

    // 조명 설정
    const ambient = new THREE.AmbientLight("#b8cce8", 0.9);
    const keyLight = new THREE.DirectionalLight("#e0f2fe", 1.4);
    keyLight.position.set(40, 80, 90);
    const rimLight = new THREE.DirectionalLight("#6366f1", 0.7);
    rimLight.position.set(-70, -40, -60);
    this.scene.add(ambient, keyLight, rimLight);

    // 노드 좌표 & 인덱스 분리 (원본 정적 좌표 + 동적 변형 좌표)
    for (let i = 0; i < dataset.nodes.length; i++) {
      const n = dataset.nodes[i];
      this.basePositions.push(new THREE.Vector3(n.position.x, n.position.y, n.position.z));
      this.nodePositions.push(new THREE.Vector3(n.position.x, n.position.y, n.position.z));
      if (n.kind === "neuron") {
        this.neuronIndices.push(i);
      } else {
        this.muscleIndices.push(i);
      }
    }

    // 1. 선충 해부학적 체형 가이드(반투명 외피 실린더 + 해부학 축 마커)
    this.bodyGroup = this.buildWormBodyContour();
    this.scene.add(this.bodyGroup);

    // 2. 뉴런 302개 InstancedMesh (머리 신경환 밀집 구간에서도 개별 구분되도록 정밀 반지름)
    const neuronGeo = new THREE.SphereGeometry(0.62, 16, 14);
    const neuronMat = new THREE.MeshStandardMaterial({
      color: "#ffffff",
      roughness: 0.28,
      metalness: 0.12,
    });
    this.neuronMesh = new THREE.InstancedMesh(neuronGeo, neuronMat, this.neuronIndices.length);
    this.neuronMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.scene.add(this.neuronMesh);

    // 3. 체벽 근육 95개 InstancedMesh
    const muscleGeo = new THREE.CapsuleGeometry(0.45, 1.9, 6, 10);
    muscleGeo.rotateZ(Math.PI / 2);
    const muscleMat = new THREE.MeshStandardMaterial({
      color: "#ffffff",
      roughness: 0.45,
      metalness: 0.05,
      transparent: true,
      opacity: 0.5,
    });
    this.muscleMesh = new THREE.InstancedMesh(muscleGeo, muscleMat, this.muscleIndices.length);
    this.muscleMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.muscleMesh.visible = this.visibility.showMuscles;
    this.scene.add(this.muscleMesh);

    // 4. 선택 노드 외곽 링 할로
    const haloGeo = new THREE.RingGeometry(1.05, 1.28, 32);
    const haloMat = new THREE.MeshBasicMaterial({
      color: "#38bdf8",
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.85,
      depthTest: false,
    });
    this.selectionHalo = new THREE.Mesh(haloGeo, haloMat);
    this.selectionHalo.visible = false;
    this.scene.add(this.selectionHalo);

    // 5. 시냅스 라인 세그먼트 초기화
    this.buildEdgeLayers();

    // 6. 실시간 신호 펄스 파티클 레이어
    this.pulsePositions = new Float32Array(this.maxPulses * 3);
    this.pulseColors = new Float32Array(this.maxPulses * 3);
    this.pulseGeometry = new THREE.BufferGeometry();
    this.pulseGeometry.setAttribute("position", new THREE.BufferAttribute(this.pulsePositions, 3));
    this.pulseGeometry.setAttribute("color", new THREE.BufferAttribute(this.pulseColors, 3));
    this.pulseGeometry.setDrawRange(0, 0);

    const pulseMat = new THREE.PointsMaterial({
      size: 2.3,
      vertexColors: true,
      transparent: true,
      opacity: 0.95,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      sizeAttenuation: true,
    });
    this.pulsePoints = new THREE.Points(this.pulseGeometry, pulseMat);
    this.scene.add(this.pulsePoints);

    // 7. 최단 경로 3D 하이라이트 오버레이 (금빛 라인 + 경로 노드 마커)
    this.pathLineGeo = new THREE.BufferGeometry();
    const pathLineMat = new THREE.LineBasicMaterial({
      color: "#fde047",
      transparent: true,
      opacity: 0.95,
      depthTest: false,
    });
    this.pathLine = new THREE.Line(this.pathLineGeo, pathLineMat);
    this.pathLine.visible = false;
    this.pathLine.renderOrder = 10;

    this.pathMarkersGeo = new THREE.BufferGeometry();
    const pathMarkerMat = new THREE.PointsMaterial({
      color: "#fef08a",
      size: 5.5,
      transparent: true,
      opacity: 0.95,
      depthTest: false,
      sizeAttenuation: true,
    });
    this.pathMarkers = new THREE.Points(this.pathMarkersGeo, pathMarkerMat);
    this.pathMarkers.visible = false;
    this.pathMarkers.renderOrder = 11;
    this.scene.add(this.pathLine, this.pathMarkers);

    // 초기 행렬/색상 세팅
    this.updateNodesVisual();
    this.updateEdgeColors();

    // 이벤트 바인딩
    const dom = this.renderer.domElement;
    dom.addEventListener("pointermove", this.handlePointerMove);
    dom.addEventListener("pointerdown", this.handlePointerDown);
    dom.addEventListener("pointerup", this.handlePointerUp);
    dom.addEventListener("dblclick", this.handleDoubleClick);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
  }

  public setCallbacks(opts: {
    onSelect?: (nodeIdx: number | null) => void;
    onHover?: (nodeIdx: number | null, clientX: number, clientY: number) => void;
    onDoubleClick?: (nodeIdx: number) => void;
  }): void {
    this.onSelectCallback = opts.onSelect;
    this.onHoverCallback = opts.onHover;
    this.onDoubleClickCallback = opts.onDoubleClick;
  }

  /** 선충의 실제 전후/반경 비율을 반영한 반투명 해부학적 윤곽 쉘 */
  private buildWormBodyContour(): THREE.Group {
    const group = new THREE.Group();

    // 실제 뉴런 좌표 X 범위(전후축) 계산
    let minX = Infinity;
    let maxX = -Infinity;
    for (const idx of this.neuronIndices) {
      const p = this.nodePositions[idx];
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
    }

    const headX = minX - 10;
    const tailX = maxX + 10;
    this.bodyMinX = headX;
    this.bodyMaxX = tailX;
    const length = tailX - headX;

    // 양 끝(입/꼬리)이 가늘어지는 방추형 프로파일(LatheGeometry)
    const lathePts: THREE.Vector2[] = [];
    const segments = 48;
    for (let i = 0; i <= segments; i++) {
      const u = i / segments;
      const yPos = headX + u * length;
      // 머리(u=0)는 완만히 둥글고, 몸통 중앙은 반경 ~14.5, 꼬리(u=1)는 뾰족하게 수렴
      const taperHead = Math.pow(Math.sin(Math.min(1, u * 4.5) * (Math.PI / 2)), 0.65);
      const taperTail = Math.pow(Math.sin(Math.min(1, (1 - u) * 3.8) * (Math.PI / 2)), 0.8);
      const radius = Math.max(0.35, 14.5 * taperHead * taperTail);
      lathePts.push(new THREE.Vector2(radius, yPos));
    }

    const shellGeo = new THREE.LatheGeometry(lathePts, 28);
    // LatheGeometry는 Y축 중심이므로 X축(전후축)으로 회전
    shellGeo.rotateZ(-Math.PI / 2);
    this.bodyShellGeo = shellGeo;
    this.bodyShellRestPos = new Float32Array((shellGeo.getAttribute("position") as THREE.BufferAttribute).array);

    const shellMat = new THREE.MeshBasicMaterial({
      color: "#38bdf8",
      wireframe: true,
      transparent: true,
      opacity: 0.055,
      depthWrite: false,
    });
    const shellMesh = new THREE.Mesh(shellGeo, shellMat);
    group.add(shellMesh);

    // 전후 중심축 가이드 라인 (체형 굽힘 시 함께 휘어지도록 다중 세그먼트 생성)
    const axisPts: THREE.Vector3[] = [];
    for (let i = 0; i <= 32; i++) {
      axisPts.push(new THREE.Vector3(headX + (i / 32) * length, 0, 0));
    }
    const axisGeo = new THREE.BufferGeometry().setFromPoints(axisPts);
    this.bodyAxisGeo = axisGeo;
    this.bodyAxisRestPos = new Float32Array((axisGeo.getAttribute("position") as THREE.BufferAttribute).array);
    const axisMat = new THREE.LineBasicMaterial({
      color: "#334155",
      transparent: true,
      opacity: 0.35,
    });
    group.add(new THREE.Line(axisGeo, axisMat));

    // 신경환(Nerve Ring) 대략적 위치 (머리쪽 anterior 구간)
    const ringGeo = new THREE.TorusGeometry(10.5, 0.08, 8, 48);
    ringGeo.rotateY(Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({
      color: "#f59e0b",
      transparent: true,
      opacity: 0.16,
      depthWrite: false,
    });
    const ringMesh = new THREE.Mesh(ringGeo, ringMat);
    ringMesh.position.set(minX + 12, this.nerveRingRestY, 0);
    this.nerveRingMesh = ringMesh;
    group.add(ringMesh);

    return group;
  }

  /** 시뮬레이터의 24-체절 근육 곡률로 등-배 굽힘 중심선(spineDispY)을 적분 */
  private computeSpineDisplacement(): boolean {
    if (!this.visibility.enableUndulation) {
      this.spineDispY.fill(0);
      return false;
    }

    const curv = this.simulator.segmentCurvature;
    let maxCurv = 0;
    for (let s = 0; s < 24; s++) {
      const a = Math.abs(curv[s]);
      if (a > maxCurv) maxCurv = a;
    }
    if (maxCurv < 0.002) {
      this.spineDispY.fill(0);
      return false;
    }

    // 1차 적분(기울기) -> 2차 적분(등-배 변위 Y)
    const slope = new Float32Array(24);
    const rawY = new Float32Array(24);
    const gain = 1.9; // 생물학적 굽힘 진폭 스케일 (최대 ~14 world units)
    for (let s = 1; s < 24; s++) {
      slope[s] = slope[s - 1] + (curv[s - 1] + curv[s]) * 0.5 * gain;
      rawY[s] = rawY[s - 1] + slope[s];
    }

    // 선충이 화면 중심을 벗어나 표류하지 않도록 평균 변위 및 1차 기울기(rigid-body drift) 제거
    let sumY = 0;
    let sumXY = 0;
    const meanX = 11.5;
    let sumXX = 0;
    for (let s = 0; s < 24; s++) {
      const dx = s - meanX;
      sumY += rawY[s];
      sumXY += dx * rawY[s];
      sumXX += dx * dx;
    }
    const avgY = sumY / 24;
    const tilt = sumXY / sumXX;

    let maxDisp = 0;
    for (let s = 0; s < 24; s++) {
      const d = rawY[s] - avgY - tilt * (s - meanX);
      // 과도한 극단 꺾임 방지 소프트 클램핑
      const clamped = Math.tanh(d / 16) * 16;
      this.spineDispY[s] = clamped;
      if (Math.abs(clamped) > maxDisp) maxDisp = Math.abs(clamped);
    }
    return maxDisp > 0.02;
  }

  /** 전후 좌표 x에 대한 등-배 굽힘 변위 Δy 선형 보간 */
  private sampleSpineOffsetY(x: number): number {
    const u = Math.max(0, Math.min(1, (x - this.bodyMinX) / Math.max(1, this.bodyMaxX - this.bodyMinX)));
    const f = u * 23;
    const i0 = Math.min(23, Math.floor(f));
    const i1 = Math.min(23, i0 + 1);
    const t = f - i0;
    return this.spineDispY[i0] * (1 - t) + this.spineDispY[i1] * t;
  }

  /** 근육 굽힘 변위를 노드·체형 윤곽·시냅스 라인 전체에 동기화 */
  private applyBodyDeformation(): void {
    const deformed = this.computeSpineDisplacement();
    if (!deformed && !this.wasDeformed) return;

    // 1. 모든 뉴런/근육 동적 위치 갱신
    for (let i = 0; i < this.basePositions.length; i++) {
      const bp = this.basePositions[i];
      const dy = deformed ? this.sampleSpineOffsetY(bp.x) : 0;
      this.nodePositions[i].set(bp.x, bp.y + dy, bp.z);
    }

    // 2. 체형 윤곽(Lathe) 및 중심축 버텍스 갱신
    const deformBuffer = (geo: THREE.BufferGeometry, rest: Float32Array) => {
      const attr = geo.getAttribute("position") as THREE.BufferAttribute;
      const arr = attr.array as Float32Array;
      for (let i = 0; i < arr.length; i += 3) {
        const rx = rest[i];
        const ry = rest[i + 1];
        arr[i] = rx;
        arr[i + 1] = ry + (deformed ? this.sampleSpineOffsetY(rx) : 0);
        arr[i + 2] = rest[i + 2];
      }
      attr.needsUpdate = true;
    };
    deformBuffer(this.bodyShellGeo, this.bodyShellRestPos);
    deformBuffer(this.bodyAxisGeo, this.bodyAxisRestPos);
    this.nerveRingMesh.position.y =
      this.nerveRingRestY + (deformed ? this.sampleSpineOffsetY(this.nerveRingMesh.position.x) : 0);

    // 3. 시냅스 라인 세그먼트 버텍스 갱신
    const syncLines = (lines: THREE.LineSegments, edgeIndices: number[]) => {
      if (edgeIndices.length === 0) return;
      const posAttr = lines.geometry.getAttribute("position") as THREE.BufferAttribute;
      const arr = posAttr.array as Float32Array;
      for (let k = 0; k < edgeIndices.length; k++) {
        const e = this.dataset.edges[edgeIndices[k]];
        const sp = this.nodePositions[this.simulator.indexById.get(e.source)!];
        const dp = this.nodePositions[this.simulator.indexById.get(e.target)!];
        const o = k * 6;
        arr[o] = sp.x;
        arr[o + 1] = sp.y;
        arr[o + 2] = sp.z;
        arr[o + 3] = dp.x;
        arr[o + 4] = dp.y;
        arr[o + 5] = dp.z;
      }
      posAttr.needsUpdate = true;
    };
    syncLines(this.chemicalLines, this.chemicalEdgeIndices);
    syncLines(this.electricalLines, this.electricalEdgeIndices);
    syncLines(this.nmjLines, this.nmjEdgeIndices);

    this.wasDeformed = deformed;
    if (this.pathNodeIndices.length >= 2) {
      this.syncPathGeometry();
    }
  }

  /** 탐색된 최단 시냅스 경로를 3D 씬에 강조 오버레이 */
  public setHighlightedPath(nodeIds: string[]): void {
    this.pathNodeIndices = [];
    this.pathNodeSet.clear();
    for (const id of nodeIds) {
      const idx = this.simulator.indexById.get(id);
      if (idx !== undefined) {
        this.pathNodeIndices.push(idx);
        this.pathNodeSet.add(idx);
      }
    }
    if (this.pathNodeIndices.length < 2) {
      this.pathLine.visible = false;
      this.pathMarkers.visible = false;
    } else {
      this.syncPathGeometry();
      this.pathLine.visible = true;
      this.pathMarkers.visible = true;
    }
    this.updateNodesVisual();
  }

  private syncPathGeometry(): void {
    const pts = new Float32Array(this.pathNodeIndices.length * 3);
    for (let i = 0; i < this.pathNodeIndices.length; i++) {
      const p = this.nodePositions[this.pathNodeIndices[i]];
      pts[i * 3] = p.x;
      pts[i * 3 + 1] = p.y;
      pts[i * 3 + 2] = p.z;
    }
    this.pathLineGeo.setAttribute("position", new THREE.BufferAttribute(pts, 3));
    this.pathMarkersGeo.setAttribute("position", new THREE.BufferAttribute(pts.slice(), 3));
  }

  /** 시냅스 타입별 LineSegments 버퍼 생성 */
  public buildEdgeLayers(): void {
    if (this.chemicalLines) {
      this.scene.remove(this.chemicalLines);
      this.chemicalLines.geometry.dispose();
    }
    if (this.electricalLines) {
      this.scene.remove(this.electricalLines);
      this.electricalLines.geometry.dispose();
    }
    if (this.nmjLines) {
      this.scene.remove(this.nmjLines);
      this.nmjLines.geometry.dispose();
    }

    this.chemicalEdgeIndices = [];
    this.electricalEdgeIndices = [];
    this.nmjEdgeIndices = [];

    const { minWeight, visibleRoles } = this.visibility;
    const focusMode = this.selectedNodeIdx !== null;

    for (let i = 0; i < this.dataset.edges.length; i++) {
      const e = this.dataset.edges[i];
      const srcIdx = this.simulator.indexById.get(e.source);
      const dstIdx = this.simulator.indexById.get(e.target);
      if (srcIdx === undefined || dstIdx === undefined || srcIdx === dstIdx) continue;

      const srcNode = this.dataset.nodes[srcIdx];
      const dstNode = this.dataset.nodes[dstIdx];

      const touchesSelected =
        focusMode && (srcIdx === this.selectedNodeIdx || dstIdx === this.selectedNodeIdx);

      // 선택 포커스 모드에서는 선택 뉴런의 모든 1-hop 시냅스를 가중치 필터 무관하게 표시
      if (!touchesSelected && e.weight < minWeight) continue;

      if (e.type === "nmj") {
        if (srcNode.kind === "neuron" && !visibleRoles.has(srcNode.primaryRole) && !touchesSelected) {
          continue;
        }
        this.nmjEdgeIndices.push(i);
      } else {
        const rolesOk =
          visibleRoles.has(srcNode.primaryRole) && visibleRoles.has(dstNode.primaryRole);
        if (!rolesOk && !touchesSelected) continue;

        if (e.type === "chemical") {
          this.chemicalEdgeIndices.push(i);
        } else {
          this.electricalEdgeIndices.push(i);
        }
      }
    }

    const createLineLayer = (edgeIndices: number[], opacity: number): THREE.LineSegments => {
      const positions = new Float32Array(edgeIndices.length * 6);
      const colors = new Float32Array(edgeIndices.length * 6);
      for (let k = 0; k < edgeIndices.length; k++) {
        const e = this.dataset.edges[edgeIndices[k]];
        const sIdx = this.simulator.indexById.get(e.source)!;
        const dIdx = this.simulator.indexById.get(e.target)!;
        const sp = this.nodePositions[sIdx];
        const dp = this.nodePositions[dIdx];
        const o = k * 6;
        positions[o] = sp.x;
        positions[o + 1] = sp.y;
        positions[o + 2] = sp.z;
        positions[o + 3] = dp.x;
        positions[o + 4] = dp.y;
        positions[o + 5] = dp.z;
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      const mat = new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      return new THREE.LineSegments(geo, mat);
    };

    this.chemicalLines = createLineLayer(this.chemicalEdgeIndices, 0.55);
    this.electricalLines = createLineLayer(this.electricalEdgeIndices, 0.5);
    this.nmjLines = createLineLayer(this.nmjEdgeIndices, 0.42);

    this.chemicalLines.visible = this.visibility.showChemical;
    this.electricalLines.visible = this.visibility.showElectrical;
    this.nmjLines.visible = this.visibility.showMuscles;

    this.scene.add(this.chemicalLines, this.electricalLines, this.nmjLines);
    this.updateEdgeColors();
  }

  /** 시뮬레이션 상태와 선택 포커스에 맞춰 뉴런·근육 크기 및 색상 갱신 */
  private updateNodesVisual(): void {
    const focusMode = this.selectedNodeIdx !== null;
    const { visibleRoles } = this.visibility;

    for (let i = 0; i < this.neuronIndices.length; i++) {
      const nodeIdx = this.neuronIndices[i];
      const node = this.dataset.nodes[nodeIdx];
      const pos = this.nodePositions[nodeIdx];
      const act = this.simulator.activity[nodeIdx];
      const pot = this.simulator.potential[nodeIdx];
      const isSelected = nodeIdx === this.selectedNodeIdx;
      const isNeighbor = this.selectedNeighbors.has(nodeIdx);
      const isOnPath = this.pathNodeSet.has(nodeIdx);
      const isVisible = visibleRoles.has(node.primaryRole) || isSelected || isNeighbor || isOnPath;

      if (!isVisible) {
        this.dummy.position.set(0, 0, 0);
        this.dummy.scale.setScalar(0.0001);
        this.dummy.updateMatrix();
        this.neuronMesh.setMatrixAt(i, this.dummy.matrix);
        continue;
      }

      // 기본 크기 + 시냅스 차수 비례 + 활성도 펄스 확대
      const degBoost = Math.min(0.45, (node.inDegree + node.outDegree) * 0.009);
      let scale = 0.78 + degBoost + act * 0.95;
      if (isSelected) scale *= 1.45;
      else if (isOnPath) scale *= 1.38;
      else if (focusMode && !isNeighbor) scale *= 0.65;

      this.dummy.position.copy(pos);
      this.dummy.scale.setScalar(scale);
      this.dummy.updateMatrix();
      this.neuronMesh.setMatrixAt(i, this.dummy.matrix);

      // 색상 계산
      const baseColor = ROLE_COLORS[node.primaryRole];
      this.tempColor.copy(baseColor);

      if (focusMode && !isSelected && !isNeighbor && !isOnPath && act < 0.12) {
        this.tempColor.lerp(DIM_COLOR, 0.78);
      }

      if (isOnPath) {
        this.tempColor.lerp(new THREE.Color("#fde047"), 0.55);
      }

      if (act > 0.03) {
        const hot = node.polarity === "inhibitory" ? HOT_INHIBITORY : HOT_EXCITATORY;
        this.tempColor.lerp(hot, Math.min(1, act * 0.92));
      } else if (pot < -0.08) {
        // 과분극(억제) 상태: 푸른 보라빛으로 가라앉음
        this.tempColor.lerp(new THREE.Color("#312e81"), Math.min(0.8, -pot * 1.4));
      }

      this.neuronMesh.setColorAt(i, this.tempColor);
    }

    this.neuronMesh.instanceMatrix.needsUpdate = true;
    if (this.neuronMesh.instanceColor) {
      this.neuronMesh.instanceColor.needsUpdate = true;
    }

    // 체벽 근육 갱신
    this.muscleMesh.visible = this.visibility.showMuscles;
    if (this.visibility.showMuscles) {
      for (let i = 0; i < this.muscleIndices.length; i++) {
        const nodeIdx = this.muscleIndices[i];
        const pos = this.nodePositions[nodeIdx];
        const act = this.simulator.activity[nodeIdx];

        this.dummy.position.copy(pos);
        const s = 0.85 + act * 0.75;
        this.dummy.scale.set(s, s, s);
        this.dummy.updateMatrix();
        this.muscleMesh.setMatrixAt(i, this.dummy.matrix);

        this.tempColor.set("#334155").lerp(ROLE_COLORS.muscle, 0.25 + act * 0.75);
        if (act > 0.35) {
          this.tempColor.lerp(HOT_EXCITATORY, (act - 0.35) * 0.85);
        }
        this.muscleMesh.setColorAt(i, this.tempColor);
      }
      this.muscleMesh.instanceMatrix.needsUpdate = true;
      if (this.muscleMesh.instanceColor) {
        this.muscleMesh.instanceColor.needsUpdate = true;
      }
    }

    // 선택 할로 갱신
    if (this.selectedNodeIdx !== null) {
      this.selectionHalo.visible = true;
      this.selectionHalo.position.copy(this.nodePositions[this.selectedNodeIdx]);
      this.selectionHalo.lookAt(this.camera.position);
    } else {
      this.selectionHalo.visible = false;
    }
  }

  /** 시냅스 라인 색상(활성도·극성·포커스 반영) 실시간 갱신 */
  private updateEdgeColors(): void {
    const focusMode = this.selectedNodeIdx !== null;
    const sel = this.selectedNodeIdx;

    const paintLayer = (
      lines: THREE.LineSegments,
      edgeIndices: number[],
      kind: "chemical" | "electrical" | "nmj"
    ) => {
      if (!lines.visible || edgeIndices.length === 0) return;
      const colorAttr = lines.geometry.getAttribute("color") as THREE.BufferAttribute;
      const arr = colorAttr.array as Float32Array;

      for (let k = 0; k < edgeIndices.length; k++) {
        const eIdx = edgeIndices[k];
        const e = this.dataset.edges[eIdx];
        const sIdx = this.simulator.indexById.get(e.source)!;
        const dIdx = this.simulator.indexById.get(e.target)!;
        const flow = this.simulator.edgeFlow[eIdx];

        const isOut = focusMode && sIdx === sel;
        const isIn = focusMode && dIdx === sel;
        const isIncident = isOut || isIn;

        let r = 0.08;
        let g = 0.13;
        let b = 0.22;

        const effPol = this.simulator.getEffectivePolarity(e);

        if (focusMode) {
          if (isIncident) {
            if (kind === "electrical") {
              r = HIGHLIGHT_GAP.r;
              g = HIGHLIGHT_GAP.g;
              b = HIGHLIGHT_GAP.b;
            } else if (isOut) {
              const c = effPol === "inhibitory" ? HOT_INHIBITORY : HIGHLIGHT_OUT;
              r = c.r;
              g = c.g;
              b = c.b;
            } else {
              r = HIGHLIGHT_IN.r;
              g = HIGHLIGHT_IN.g;
              b = HIGHLIGHT_IN.b;
            }
            const boost = 0.65 + flow * 0.5;
            r *= boost;
            g *= boost;
            b *= boost;
          } else {
            // 비선택 엣지는 매우 어둡게, 단 활성 전류가 흐르면 은은하게 표시
            const f = flow * 0.35;
            r = 0.02 + f * 0.8;
            g = 0.03 + f * 0.6;
            b = 0.06 + f * 0.4;
          }
        } else {
          // 전체 보기 모드
          if (kind === "electrical") {
            r = 0.06 + flow * 0.25;
            g = 0.28 + flow * 0.72;
            b = 0.34 + flow * 0.66;
          } else if (kind === "nmj") {
            r = 0.32 + flow * 0.68;
            g = 0.1 + flow * 0.45;
            b = 0.22 + flow * 0.25;
          } else if (effPol === "inhibitory") {
            r = 0.4 + flow * 0.6;
            g = 0.07 + flow * 0.18;
            b = 0.2 + flow * 0.28;
          } else {
            r = 0.12 + flow * 0.88;
            g = 0.22 + flow * 0.72;
            b = 0.42 + flow * 0.36;
          }
          // 가중치가 약하고 비활성인 엣지는 시각 노이즈 억제를 위해 어둡게 스케일
          const baseVis = Math.min(1, 0.26 + Math.log1p(e.weight) * 0.16 + flow * 1.15);
          r *= baseVis;
          g *= baseVis;
          b *= baseVis;
        }

        const o = k * 6;
        arr[o] = r;
        arr[o + 1] = g;
        arr[o + 2] = b;
        arr[o + 3] = r * 0.85;
        arr[o + 4] = g * 0.85;
        arr[o + 5] = b * 0.85;
      }

      colorAttr.needsUpdate = true;
    };

    paintLayer(this.chemicalLines, this.chemicalEdgeIndices, "chemical");
    paintLayer(this.electricalLines, this.electricalEdgeIndices, "electrical");
    paintLayer(this.nmjLines, this.nmjEdgeIndices, "nmj");
  }

  /** 활성 시냅스를 따라 흘러가는 신호 펄스 파티클 스폰 및 이동 */
  private updatePulses(dtSec: number): void {
    this.pulsePoints.visible = this.visibility.showPulses;
    if (!this.visibility.showPulses) return;

    // 1. 기존 파티클 전진
    let write = 0;
    for (let i = 0; i < this.pulses.length; i++) {
      const p = this.pulses[i];
      p.t += p.speed * dtSec;
      if (p.t < 1.0) {
        this.pulses[write++] = p;
      }
    }
    this.pulses.length = write;

    // 2. 활성 엣지에서 새 펄스 생성 (상한 maxPulses)
    const spawnBudget = Math.min(48, this.maxPulses - this.pulses.length);
    if (spawnBudget > 0 && this.simulator.running) {
      const candidateLists = [
        ...(this.visibility.showChemical ? [this.chemicalEdgeIndices] : []),
        ...(this.visibility.showElectrical ? [this.electricalEdgeIndices] : []),
        ...(this.visibility.showMuscles ? [this.nmjEdgeIndices] : []),
      ];

      let spawned = 0;
      for (const list of candidateLists) {
        if (list.length === 0 || spawned >= spawnBudget) continue;
        // 균등 랜덤 샘플링으로 매 프레임 O(1) 스폰 비용 유지
        const probes = Math.min(list.length, 160);
        for (let k = 0; k < probes && spawned < spawnBudget; k++) {
          const eIdx = list[(Math.random() * list.length) | 0];
          const flow = this.simulator.edgeFlow[eIdx];
          if (flow < 0.14 || Math.random() > flow * 0.75) continue;

          const e = this.dataset.edges[eIdx];
          const sIdx = this.simulator.indexById.get(e.source)!;
          const dIdx = this.simulator.indexById.get(e.target)!;

          // 전기 시냅스는 전위가 높은 쪽에서 낮은 쪽으로 이동
          let srcIdx = sIdx;
          let dstIdx = dIdx;
          if (e.type === "electrical" && this.simulator.potential[dIdx] > this.simulator.potential[sIdx]) {
            srcIdx = dIdx;
            dstIdx = sIdx;
          }

          this.pulses.push({
            edgeIdx: eIdx,
            t: 0,
            speed: 1.2 + flow * 1.6,
            srcPos: this.nodePositions[srcIdx],
            dstPos: this.nodePositions[dstIdx],
            isInhibitory: this.simulator.getEffectivePolarity(e) === "inhibitory",
            isElectrical: e.type === "electrical",
          });
          spawned++;
        }
      }
    }

    // 3. 버퍼 기록
    for (let i = 0; i < this.pulses.length; i++) {
      const p = this.pulses[i];
      const o = i * 3;
      this.pulsePositions[o] = p.srcPos.x + (p.dstPos.x - p.srcPos.x) * p.t;
      this.pulsePositions[o + 1] = p.srcPos.y + (p.dstPos.y - p.srcPos.y) * p.t;
      this.pulsePositions[o + 2] = p.srcPos.z + (p.dstPos.z - p.srcPos.z) * p.t;

      if (p.isElectrical) {
        this.pulseColors[o] = 0.25;
        this.pulseColors[o + 1] = 0.95;
        this.pulseColors[o + 2] = 0.92;
      } else if (p.isInhibitory) {
        this.pulseColors[o] = 1.0;
        this.pulseColors[o + 1] = 0.25;
        this.pulseColors[o + 2] = 0.45;
      } else {
        this.pulseColors[o] = 1.0;
        this.pulseColors[o + 1] = 0.92;
        this.pulseColors[o + 2] = 0.55;
      }
    }

    this.pulseGeometry.setDrawRange(0, this.pulses.length);
    (this.pulseGeometry.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
    (this.pulseGeometry.getAttribute("color") as THREE.BufferAttribute).needsUpdate = true;
  }

  /** 특정 뉴런 선택 및 1-hop 이웃 맵 구성 */
  public selectNode(nodeIdx: number | null): void {
    this.selectedNodeIdx = nodeIdx;
    this.selectedNeighbors.clear();

    if (nodeIdx !== null) {
      const nodeId = this.dataset.nodes[nodeIdx].id;
      for (const e of this.dataset.edges) {
        if (e.source === nodeId) {
          const other = this.simulator.indexById.get(e.target);
          if (other !== undefined && other !== nodeIdx) {
            this.selectedNeighbors.set(other, e.type === "electrical" ? "gap" : "out");
          }
        } else if (e.target === nodeId) {
          const other = this.simulator.indexById.get(e.source);
          if (other !== undefined && other !== nodeIdx) {
            this.selectedNeighbors.set(other, e.type === "electrical" ? "gap" : "in");
          }
        }
      }
    }

    this.buildEdgeLayers();
    this.updateNodesVisual();
    this.onSelectCallback?.(nodeIdx);
  }

  /** 카메라를 특정 뉴런으로 부드럽게 포커스 */
  public focusNode(nodeIdx: number): void {
    const target = this.nodePositions[nodeIdx].clone();
    this.cameraLerpLookAt = target;
    this.cameraLerpTargetPos = target.clone().add(new THREE.Vector3(6, 10, 32));
  }

  /** 해부학적 카메라 프리셋 이동 */
  public setCameraPreset(preset: CameraPreset): void {
    if (preset === "lateral") {
      this.cameraLerpLookAt = new THREE.Vector3(-8, 0, 0);
      this.cameraLerpTargetPos = new THREE.Vector3(-8, 22, 155);
    } else if (preset === "head") {
      this.cameraLerpLookAt = new THREE.Vector3(-58, 6, 0);
      this.cameraLerpTargetPos = new THREE.Vector3(-56, 14, 42);
    } else if (preset === "dorsal") {
      this.cameraLerpLookAt = new THREE.Vector3(-8, 0, 0);
      this.cameraLerpTargetPos = new THREE.Vector3(-8, 165, 8);
    } else if (preset === "tail") {
      this.cameraLerpLookAt = new THREE.Vector3(58, 0, 0);
      this.cameraLerpTargetPos = new THREE.Vector3(66, 12, 46);
    }
  }

  public applyVisibility(): void {
    this.bodyGroup.visible = this.visibility.showBody;
    this.muscleMesh.visible = this.visibility.showMuscles;
    this.buildEdgeLayers();
    this.updateNodesVisual();
  }

  public renderFrame(dtSec: number): void {
    // 부드러운 카메라 프리셋 보간
    if (this.cameraLerpTargetPos && this.cameraLerpLookAt) {
      const alpha = Math.min(1, dtSec * 6.5);
      this.camera.position.lerp(this.cameraLerpTargetPos, alpha);
      this.controls.target.lerp(this.cameraLerpLookAt, alpha);
      if (
        this.camera.position.distanceTo(this.cameraLerpTargetPos) < 0.35 &&
        this.controls.target.distanceTo(this.cameraLerpLookAt) < 0.35
      ) {
        this.cameraLerpTargetPos = null;
        this.cameraLerpLookAt = null;
      }
    }

    this.controls.update();
    this.applyBodyDeformation();
    this.updateNodesVisual();
    this.updateEdgeColors();
    this.updatePulses(dtSec);
    this.renderer.render(this.scene, this.camera);
  }

  private pickNeuronAt(clientX: number, clientY: number): number | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);

    const hits = this.raycaster.intersectObject(this.neuronMesh, false);
    if (hits.length > 0 && hits[0].instanceId !== undefined) {
      const nodeIdx = this.neuronIndices[hits[0].instanceId];
      const node = this.dataset.nodes[nodeIdx];
      if (
        this.visibility.visibleRoles.has(node.primaryRole) ||
        nodeIdx === this.selectedNodeIdx ||
        this.selectedNeighbors.has(nodeIdx)
      ) {
        return nodeIdx;
      }
    }
    return null;
  }

  private handlePointerMove = (e: PointerEvent): void => {
    const hit = this.pickNeuronAt(e.clientX, e.clientY);
    this.hoveredNodeIdx = hit;
    this.renderer.domElement.style.cursor = hit !== null ? "pointer" : "grab";
    this.onHoverCallback?.(hit, e.clientX, e.clientY);
  };

  private handlePointerDown = (e: PointerEvent): void => {
    // 사용자가 드래그를 시작하면 자동 카메라 이동 중단
    this.cameraLerpTargetPos = null;
    this.cameraLerpLookAt = null;
    this.pointerDownPos = { x: e.clientX, y: e.clientY };
  };

  private handlePointerUp = (e: PointerEvent): void => {
    const dx = e.clientX - this.pointerDownPos.x;
    const dy = e.clientY - this.pointerDownPos.y;
    if (Math.hypot(dx, dy) > 5) return; // 드래그 회전은 클릭 무시

    const hit = this.pickNeuronAt(e.clientX, e.clientY);
    this.selectNode(hit);
  };

  private handleDoubleClick = (e: MouseEvent): void => {
    const hit = this.pickNeuronAt(e.clientX, e.clientY);
    if (hit !== null) {
      this.selectNode(hit);
      this.onDoubleClickCallback?.(hit);
    }
  };

  private handleResize(): void {
    const w = Math.max(this.container.clientWidth, 1);
    const h = Math.max(this.container.clientHeight, 1);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  public getNodeByIndex(idx: number): ConnectomeNode {
    return this.dataset.nodes[idx];
  }

  public dispose(): void {
    this.resizeObserver.disconnect();
    this.renderer.dispose();
  }
}
