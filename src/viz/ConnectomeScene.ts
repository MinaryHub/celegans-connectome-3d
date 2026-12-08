import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import type { ConnectomeDataset, ConnectomeNode, PrimaryRole } from "../types/connectome.ts";
import type { ConnectomeSimulator } from "../sim/ConnectomeSimulator.ts";
import { TRANSLATIONS, type Locale } from "../ui/i18n.ts";

export interface VisibilityOptions {
  showChemical: boolean;
  showElectrical: boolean;
  showPulses: boolean;
  showMuscles: boolean;
  showBody: boolean;
  enableUndulation: boolean;
  curvedEdges: boolean;
  showLabels: boolean;
  minWeight: number;
  visibleRoles: Set<PrimaryRole>;
}

export type CameraPreset = "lateral" | "head" | "dorsal" | "tail";
export type VisualTheme = "darkfield" | "cyber" | "biolab";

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

interface StimulusWave {
  mesh: THREE.Mesh;
  mat: THREE.MeshBasicMaterial;
  nodeIdx: number;
  age: number;
  duration: number;
}

interface AnatomicalLabel {
  key: "anterior" | "nerveRing" | "posterior";
  title: string;
  accentHex: string;
  sprite: THREE.Sprite;
  restX: number;
  restY: number;
}

/**
 * Three.js 기반 C. elegans 302-뉴런 + 95-근육 3D 커넥톰 렌더러.
 * - InstancedMesh + MeshPhysicalMaterial + RoomEnvironment PBR 렌더링
 * - 2차 베지어 곡선 축삭(Curved Axons) + 방향성 활성 그라데이션
 * - 커스텀 셰이더 기반 GCaMP 형광 코로나, Fresnel 큐티클·인두 외피, 암시야 현미경 스테이지
 * - HalfFloat MSAA + UnrealBloomPass 선택적 HDR 발광 파이프라인
 */
export class ConnectomeScene {
  private readonly container: HTMLElement;
  private readonly dataset: ConnectomeDataset;
  private readonly simulator: ConnectomeSimulator;

  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly composer: EffectComposer;
  private readonly bloomPass: UnrealBloomPass;
  private readonly pmremGenerator: THREE.PMREMGenerator;
  private readonly envTexture: THREE.Texture;
  private readonly glowTexture: THREE.CanvasTexture;
  private readonly controls: OrbitControls;

  // 테마 제어를 위한 셰이더 유니폼 및 조명 참조
  private backdropUniforms!: {
    uTopColor: { value: THREE.Color };
    uMidColor: { value: THREE.Color };
    uBottomColor: { value: THREE.Color };
  };
  private cuticleUniforms!: {
    uRimColor: { value: THREE.Color };
    uCoreColor: { value: THREE.Color };
  };
  private stageUniforms!: {
    uGridColor: { value: THREE.Color };
    uOpacity: { value: number };
  };
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly rimLight: THREE.DirectionalLight;

  private readonly neuronIndices: number[] = [];
  private readonly muscleIndices: number[] = [];
  private readonly basePositions: THREE.Vector3[] = [];
  private readonly nodePositions: THREE.Vector3[] = [];
  private readonly neuronMesh: THREE.InstancedMesh;
  private readonly muscleMesh: THREE.InstancedMesh;
  private readonly selectionHalo: THREE.Group;
  private readonly selectionOuterRing: THREE.Mesh;
  private readonly hoverHalo: THREE.Mesh;
  private readonly bodyGroup: THREE.Group;
  private readonly labelGroup: THREE.Group;
  private readonly anatomicalLabels: AnatomicalLabel[] = [];
  private readonly stageMesh: THREE.Mesh;
  private readonly ambientDust: THREE.Points;
  private elapsedTime = 0;

  // 뉴런 발화 형광 코로나(GCaMP Aura) 레이어
  private readonly auraGeo: THREE.BufferGeometry;
  private readonly auraMat: THREE.ShaderMaterial;
  private readonly auraPositions: Float32Array;
  private readonly auraColors: Float32Array;
  private readonly auraSizes: Float32Array;
  private readonly auraPoints: THREE.Points;

  // 자극 충격파(Stimulus Shockwave) 링 풀
  private readonly waveGeo: THREE.RingGeometry;
  private readonly stimulusWaves: StimulusWave[] = [];

  // 체형 굽힘(Body Undulation) 연동용 버퍼
  private bodyMinX = -70;
  private bodyMaxX = 70;
  private readonly spineDispY = new Float32Array(24);
  private bodyShellGeo!: THREE.BufferGeometry;
  private bodyShellRestPos!: Float32Array;
  private pharynxGeo!: THREE.BufferGeometry;
  private pharynxRestPos!: Float32Array;
  private bodyAxisGeo!: THREE.BufferGeometry;
  private bodyAxisRestPos!: Float32Array;
  private dorsalCordGeo!: THREE.BufferGeometry;
  private dorsalCordRestPos!: Float32Array;
  private ventralCordGeo!: THREE.BufferGeometry;
  private ventralCordRestPos!: Float32Array;
  private nerveRingMesh!: THREE.Mesh;
  private nerveRingRestY = 5.5;
  private wasDeformed = false;

  // 최단 시냅스 경로 3D 하이라이트 오버레이
  private pathNodeIndices: number[] = [];
  private pathNodeSet = new Set<number>();
  private pathLine: THREE.Line;
  private pathLineGeo: THREE.BufferGeometry;
  private pathTubeMesh: THREE.Mesh | null = null;
  private readonly pathTubeMat: THREE.MeshBasicMaterial;
  private pathMarkers: THREE.Points;
  private pathMarkersGeo: THREE.BufferGeometry;

  private chemicalLines!: THREE.LineSegments;
  private electricalLines!: THREE.LineSegments;
  private nmjLines!: THREE.LineSegments;
  private currentEdgeSegments = 6;

  private chemicalEdgeIndices: number[] = [];
  private electricalEdgeIndices: number[] = [];
  private nmjEdgeIndices: number[] = [];

  // 신호 펄스 파티클 풀 (각 펄스당 헤드 + 2개 꼬리 스파크로 유성형 전파 표현)
  private readonly maxPulses = 900;
  private readonly pulseTrailSteps = 3;
  private readonly pulseGeometry: THREE.BufferGeometry;
  private readonly pulsePositions: Float32Array;
  private readonly pulseColors: Float32Array;
  private readonly pulsePoints: THREE.Points;
  private readonly pulses: PulseParticle[] = [];

  private readonly raycaster = new THREE.Raycaster();
  private readonly pointer = new THREE.Vector2(-99, -99);
  private pointerDownPos = { x: 0, y: 0 };
  private lastTapTime = 0;
  private lastTapNodeIdx: number | null = null;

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
    curvedEdges: true,
    showLabels: true,
    minWeight: 3,
    visibleRoles: new Set<PrimaryRole>(["sensory", "interneuron", "motor", "pharyngeal", "unknown"]),
  };

  private cameraLerpTargetPos: THREE.Vector3 | null = null;
  private cameraLerpLookAt: THREE.Vector3 | null = null;

  private readonly dummy = new THREE.Object3D();
  private readonly tempColor = new THREE.Color();
  private readonly tempCtrl = new THREE.Vector3();

  private onSelectCallback?: (nodeIdx: number | null) => void;
  private onHoverCallback?: (nodeIdx: number | null, clientX: number, clientY: number) => void;
  private onDoubleClickCallback?: (nodeIdx: number) => void;

  private resizeObserver: ResizeObserver;

  constructor(container: HTMLElement, dataset: ConnectomeDataset, simulator: ConnectomeSimulator) {
    this.container = container;
    this.dataset = dataset;
    this.simulator = simulator;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#040812");
    this.scene.fog = new THREE.FogExp2("#040812", 0.0018);

    const w = Math.max(container.clientWidth, 1);
    const h = Math.max(container.clientHeight, 1);
    this.camera = new THREE.PerspectiveCamera(45, w / h, 0.5, 1200);
    const initDistScale = w / h < 0.85 ? 1.55 : w / h < 1.15 ? 1.22 : 1.0;
    this.camera.position.set(-10, 26 * initDistScale, 155 * initDistScale);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    const dpr = Math.min(window.devicePixelRatio, 2);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.12;
    this.renderer.domElement.style.touchAction = "none";
    container.appendChild(this.renderer.domElement);

    // HDR Half-Float 멀티샘플 렌더 타겟 + UnrealBloom 포스트프로세싱
    const renderTarget = new THREE.WebGLRenderTarget(w * dpr, h * dpr, {
      type: THREE.HalfFloatType,
      samples: 4,
    });
    this.composer = new EffectComposer(this.renderer, renderTarget);
    this.composer.setPixelRatio(dpr);
    this.composer.setSize(w, h);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloomPass = new UnrealBloomPass(new THREE.Vector2(w, h), 0.55, 0.42, 0.72);
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(new OutputPass());

    // 프로시저럴 스튜디오/현미경 반사 환경맵 (뉴런 스페큘러 하이라이트 강화)
    this.pmremGenerator = new THREE.PMREMGenerator(this.renderer);
    this.envTexture = this.pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environment = this.envTexture;
    this.scene.environmentIntensity = 0.45;

    // 부드러운 원형 글로우 스프라이트 텍스처
    this.glowTexture = this.createRadialGlowTexture();

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.autoRotate = false;
    this.controls.autoRotateSpeed = 0.65;
    this.controls.minDistance = 8;
    this.controls.maxDistance = 380;
    this.controls.target.set(-10, 0, 0);

    // 다층 암시야 현미경(Dark-field Microscopy) 조명 설정
    this.hemiLight = new THREE.HemisphereLight("#bae6fd", "#090d1a", 0.55);
    const keyLight = new THREE.DirectionalLight("#e0f2fe", 1.45);
    keyLight.position.set(45, 85, 95);
    const fillLight = new THREE.DirectionalLight("#38bdf8", 0.55);
    fillLight.position.set(-85, 25, 45);
    this.rimLight = new THREE.DirectionalLight("#818cf8", 0.9);
    this.rimLight.position.set(-70, -45, -75);
    this.scene.add(this.hemiLight, keyLight, fillLight, this.rimLight);

    // 0. 심해/암시야 그라데이션 배경 돔 + 부유 미세입자 보케 + 암시야 현미경 좌표 스테이지
    this.scene.add(this.buildBackdropDome());
    this.ambientDust = this.buildAmbientDust();
    this.scene.add(this.ambientDust);
    this.stageMesh = this.buildMicroscopeStage();
    this.scene.add(this.stageMesh);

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

    // 1. 선충 해부학적 체형 가이드(반투명 Fresnel 큐티클 외피 + 인두 + 등/배 신경삭 + 해부학 라벨)
    this.labelGroup = new THREE.Group();
    this.bodyGroup = this.buildWormBodyContour();
    this.bodyGroup.add(this.labelGroup);
    this.scene.add(this.bodyGroup);

    // 2. 뉴런 302개 InstancedMesh (고해상도 구체 + Clearcoat PBR 재질)
    const neuronGeo = new THREE.SphereGeometry(0.62, 24, 18);
    const neuronMat = new THREE.MeshPhysicalMaterial({
      color: "#ffffff",
      roughness: 0.2,
      metalness: 0.08,
      clearcoat: 0.72,
      clearcoatRoughness: 0.16,
      reflectivity: 0.85,
    });
    this.neuronMesh = new THREE.InstancedMesh(neuronGeo, neuronMat, this.neuronIndices.length);
    this.neuronMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.scene.add(this.neuronMesh);

    // 2b. 발화 뉴런 형광 코로나(GCaMP Bioluminescence Aura) 커스텀 셰이더 레이어
    const nCount = this.neuronIndices.length;
    this.auraPositions = new Float32Array(nCount * 3);
    this.auraColors = new Float32Array(nCount * 3);
    this.auraSizes = new Float32Array(nCount);
    this.auraGeo = new THREE.BufferGeometry();
    this.auraGeo.setAttribute("position", new THREE.BufferAttribute(this.auraPositions, 3));
    this.auraGeo.setAttribute("aColor", new THREE.BufferAttribute(this.auraColors, 3));
    this.auraGeo.setAttribute("aSize", new THREE.BufferAttribute(this.auraSizes, 1));
    this.auraMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
      uniforms: {
        uScale: { value: 230.0 * dpr },
      },
      vertexShader: `
        attribute float aSize;
        attribute vec3 aColor;
        uniform float uScale;
        varying vec3 vColor;
        varying float vActive;
        void main() {
          vColor = aColor;
          vActive = step(0.01, aSize);
          vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
          gl_Position = projectionMatrix * mvPosition;
          gl_PointSize = clamp((aSize * uScale) / max(1.0, -mvPosition.z), 0.0, 96.0);
        }
      `,
      fragmentShader: `
        varying vec3 vColor;
        varying float vActive;
        void main() {
          if (vActive < 0.5) discard;
          vec2 c = gl_PointCoord - vec2(0.5);
          float r2 = dot(c, c);
          if (r2 > 0.25) discard;
          float core = exp(-r2 * 22.0) * 0.65;
          float halo = exp(-r2 * 7.5) * 0.42;
          float edge = smoothstep(0.25, 0.08, r2);
          float alpha = (core + halo) * edge;
          gl_FragColor = vec4(vColor * alpha, alpha);
        }
      `,
    });
    this.auraPoints = new THREE.Points(this.auraGeo, this.auraMat);
    this.auraPoints.frustumCulled = false;
    this.auraPoints.renderOrder = 4;
    this.scene.add(this.auraPoints);

    // 3. 체벽 근육 95개 InstancedMesh
    const muscleGeo = new THREE.CapsuleGeometry(0.45, 1.9, 8, 14);
    muscleGeo.rotateZ(Math.PI / 2);
    const muscleMat = new THREE.MeshPhysicalMaterial({
      color: "#ffffff",
      roughness: 0.34,
      metalness: 0.05,
      clearcoat: 0.45,
      clearcoatRoughness: 0.25,
      transparent: true,
      opacity: 0.56,
    });
    this.muscleMesh = new THREE.InstancedMesh(muscleGeo, muscleMat, this.muscleIndices.length);
    this.muscleMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.muscleMesh.visible = this.visibility.showMuscles;
    this.scene.add(this.muscleMesh);

    // 4. 선택 노드 듀얼-링 발광 레티클 + 호버 레티클 + 자극 충격파 지오메트리
    this.selectionHalo = new THREE.Group();
    const innerHaloGeo = new THREE.RingGeometry(1.06, 1.24, 48);
    const innerHaloMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0.35, 1.15, 1.55),
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.92,
      depthTest: false,
      toneMapped: false,
    });
    const innerRing = new THREE.Mesh(innerHaloGeo, innerHaloMat);

    const outerHaloGeo = new THREE.RingGeometry(1.48, 1.58, 48);
    const outerHaloMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0.25, 0.85, 1.25),
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.48,
      depthTest: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });
    this.selectionOuterRing = new THREE.Mesh(outerHaloGeo, outerHaloMat);
    this.selectionHalo.add(innerRing, this.selectionOuterRing);
    this.selectionHalo.visible = false;
    this.scene.add(this.selectionHalo);

    const hoverGeo = new THREE.RingGeometry(0.92, 1.04, 36);
    const hoverMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0.75, 1.25, 1.45),
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.72,
      depthTest: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });
    this.hoverHalo = new THREE.Mesh(hoverGeo, hoverMat);
    this.hoverHalo.visible = false;
    this.scene.add(this.hoverHalo);

    this.waveGeo = new THREE.RingGeometry(0.86, 1.05, 48);

    // 5. 시냅스 곡선 축삭 세그먼트 초기화
    this.buildEdgeLayers();

    // 6. 실시간 신호 펄스 파티클 레이어 (부드러운 원형 발광 스프라이트 + 트레일)
    const maxPulseVerts = this.maxPulses * this.pulseTrailSteps;
    this.pulsePositions = new Float32Array(maxPulseVerts * 3);
    this.pulseColors = new Float32Array(maxPulseVerts * 3);
    this.pulseGeometry = new THREE.BufferGeometry();
    this.pulseGeometry.setAttribute("position", new THREE.BufferAttribute(this.pulsePositions, 3));
    this.pulseGeometry.setAttribute("color", new THREE.BufferAttribute(this.pulseColors, 3));
    this.pulseGeometry.setDrawRange(0, 0);

    const pulseMat = new THREE.PointsMaterial({
      size: 4.4,
      map: this.glowTexture,
      vertexColors: true,
      transparent: true,
      opacity: 0.96,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      sizeAttenuation: true,
      toneMapped: false,
    });
    this.pulsePoints = new THREE.Points(this.pulseGeometry, pulseMat);
    this.scene.add(this.pulsePoints);

    // 7. 최단 경로 3D 하이라이트 오버레이 (발광 3D 튜브 + 코어 라인 + 글로우 마커)
    this.pathLineGeo = new THREE.BufferGeometry();
    const pathLineMat = new THREE.LineBasicMaterial({
      color: new THREE.Color(1.5, 1.35, 0.45),
      transparent: true,
      opacity: 0.95,
      depthTest: false,
      toneMapped: false,
    });
    this.pathLine = new THREE.Line(this.pathLineGeo, pathLineMat);
    this.pathLine.visible = false;
    this.pathLine.renderOrder = 10;

    this.pathTubeMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(1.35, 1.05, 0.25),
      transparent: true,
      opacity: 0.55,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      depthTest: false,
      toneMapped: false,
    });

    this.pathMarkersGeo = new THREE.BufferGeometry();
    const pathMarkerMat = new THREE.PointsMaterial({
      color: new THREE.Color(1.55, 1.4, 0.6),
      size: 8.2,
      map: this.glowTexture,
      transparent: true,
      opacity: 0.95,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      depthTest: false,
      sizeAttenuation: true,
      toneMapped: false,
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

  /** 부드러운 방사형 글로우 스프라이트 텍스처 생성 (사각형 GL_POINTS 제거) */
  private createRadialGlowTexture(): THREE.CanvasTexture {
    const size = 64;
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d")!;
    const half = size / 2;
    const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
    grad.addColorStop(0.0, "rgba(255, 255, 255, 1.0)");
    grad.addColorStop(0.18, "rgba(255, 255, 255, 0.92)");
    grad.addColorStop(0.45, "rgba(220, 240, 255, 0.36)");
    grad.addColorStop(0.78, "rgba(140, 200, 255, 0.08)");
    grad.addColorStop(1.0, "rgba(0, 0, 0, 0.0)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
    const tex = new THREE.CanvasTexture(canvas);
    tex.needsUpdate = true;
    return tex;
  }

  /** 심해/암시야 현미경 느낌의 깊이감 있는 방사형 그라데이션 배경 돔 */
  private buildBackdropDome(): THREE.Mesh {
    const geo = new THREE.SphereGeometry(540, 32, 24);
    this.backdropUniforms = {
      uTopColor: { value: new THREE.Color("#061022") },
      uMidColor: { value: new THREE.Color("#0b1830") },
      uBottomColor: { value: new THREE.Color("#03060d") },
    };
    const mat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      uniforms: this.backdropUniforms,
      vertexShader: `
        varying vec3 vWorldDir;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldDir = normalize(wp.xyz);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: `
        uniform vec3 uTopColor;
        uniform vec3 uMidColor;
        uniform vec3 uBottomColor;
        varying vec3 vWorldDir;
        void main() {
          float h = vWorldDir.y;
          vec3 col = h >= 0.0
            ? mix(uMidColor, uTopColor, pow(h, 0.65))
            : mix(uMidColor, uBottomColor, pow(-h, 0.65));
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.renderOrder = -10;
    return mesh;
  }

  /** 현미경 시야 깊이감을 더하는 은은한 부유 미세입자 보케 */
  private buildAmbientDust(): THREE.Points {
    const count = 220;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const palette = [
      new THREE.Color("#38bdf8"),
      new THREE.Color("#818cf8"),
      new THREE.Color("#64748b"),
    ];
    for (let i = 0; i < count; i++) {
      const r = 70 + Math.random() * 190;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      positions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      positions[i * 3 + 1] = r * Math.cos(phi) * 0.65;
      positions[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);

      const c = palette[i % palette.length];
      const dim = 0.25 + Math.random() * 0.4;
      colors[i * 3] = c.r * dim;
      colors[i * 3 + 1] = c.g * dim;
      colors[i * 3 + 2] = c.b * dim;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const mat = new THREE.PointsMaterial({
      size: 2.2,
      map: this.glowTexture,
      vertexColors: true,
      transparent: true,
      opacity: 0.35,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      sizeAttenuation: true,
    });
    return new THREE.Points(geo, mat);
  }

  /** 암시야 현미경 슬라이드 스테이지(원형 페이드 격자 + 동심원 스케일 링) */
  private buildMicroscopeStage(): THREE.Mesh {
    const geo = new THREE.PlaneGeometry(360, 220);
    geo.rotateX(-Math.PI / 2);
    this.stageUniforms = {
      uGridColor: { value: new THREE.Color("#38bdf8") },
      uOpacity: { value: 0.22 },
    };
    const mat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      uniforms: this.stageUniforms,
      vertexShader: `
        varying vec3 vWorldPos;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: `
        uniform vec3 uGridColor;
        uniform float uOpacity;
        varying vec3 vWorldPos;
        void main() {
          vec2 p = vWorldPos.xz;
          // 타원형 가장자리 부드러운 페이드 아웃
          vec2 normP = vec2(p.x / 160.0, p.y / 95.0);
          float dist = length(normP);
          float fade = smoothstep(1.0, 0.25, dist);
          if (fade <= 0.001) discard;

          // 미세 격자(5 unit) + 주 격자(20 unit)
          vec2 minorG = abs(fract(p / 5.0 - 0.5) - 0.5) / max(fwidth(p / 5.0), 0.001);
          float minorLine = 1.0 - min(min(minorG.x, minorG.y), 1.0);
          vec2 majorG = abs(fract(p / 20.0 - 0.5) - 0.5) / max(fwidth(p / 20.0), 0.001);
          float majorLine = 1.0 - min(min(majorG.x, majorG.y), 1.0);

          // 중심축 십자선 + 동심원 스케일 링
          float r = length(p);
          float ringDist = abs(fract(r / 35.0 - 0.5) - 0.5) / max(fwidth(r / 35.0), 0.001);
          float ringLine = (1.0 - min(ringDist, 1.0)) * 0.45;
          float axisLine = (1.0 - smoothstep(0.0, 0.45, abs(p.y))) * 0.55;

          float intensity = max(max(minorLine * 0.24, majorLine * 0.72), max(ringLine, axisLine));
          float alpha = intensity * fade * uOpacity;
          if (alpha < 0.004) discard;
          gl_FragColor = vec4(uGridColor, alpha);
        }
      `,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(-8, -22, 0);
    mesh.renderOrder = -2;
    return mesh;
  }

  /** 고해상도 캔버스 기반 3D 해부학 오리엔테이션 라벨 스프라이트 */
  private createLabelSprite(text: string, subText: string, accentHex: string): THREE.Sprite {
    const canvas = document.createElement("canvas");
    canvas.width = 320;
    canvas.height = 84;
    const ctx = canvas.getContext("2d")!;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // 반투명 글래스 캡슐 배경
    ctx.fillStyle = "rgba(6, 13, 28, 0.72)";
    ctx.strokeStyle = accentHex;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(10, 10, canvas.width - 20, canvas.height - 20, 14);
    ctx.fill();
    ctx.stroke();

    // 좌측 포인트 도트
    ctx.fillStyle = accentHex;
    ctx.beginPath();
    ctx.arc(32, canvas.height / 2, 5.5, 0, Math.PI * 2);
    ctx.fill();

    // 메인 영문 라벨
    ctx.font = "700 20px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "#f8fafc";
    ctx.textBaseline = "middle";
    ctx.fillText(text, 48, 33);

    // 서브 한글 라벨
    ctx.font = "500 15px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(subText, 48, 56);

    const tex = new THREE.CanvasTexture(canvas);
    tex.anisotropy = 4;
    const mat = new THREE.SpriteMaterial({
      map: tex,
      transparent: true,
      opacity: 0.84,
      depthWrite: false,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.scale.set(17, 4.46, 1);
    return sprite;
  }

  /** 선충의 실제 전후/반경 비율을 반영한 반투명 Fresnel 큐티클 외피 + 인두 + 등/배 신경삭 + 해부학 라벨 */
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

    const wormRadiusAtU = (u: number): number => {
      const taperHead = Math.pow(Math.sin(Math.min(1, u * 4.5) * (Math.PI / 2)), 0.65);
      const taperTail = Math.pow(Math.sin(Math.min(1, (1 - u) * 3.8) * (Math.PI / 2)), 0.8);
      return Math.max(0.35, 14.5 * taperHead * taperTail);
    };

    // 양 끝(입/꼬리)이 가늘어지는 고해상도 방추형 프로파일(LatheGeometry)
    const lathePts: THREE.Vector2[] = [];
    const segments = 64;
    for (let i = 0; i <= segments; i++) {
      const u = i / segments;
      const yPos = headX + u * length;
      lathePts.push(new THREE.Vector2(wormRadiusAtU(u), yPos));
    }

    const shellGeo = new THREE.LatheGeometry(lathePts, 40);
    // LatheGeometry는 Y축 중심이므로 X축(전후축)으로 회전
    shellGeo.rotateZ(-Math.PI / 2);
    shellGeo.computeVertexNormals();
    this.bodyShellGeo = shellGeo;
    this.bodyShellRestPos = new Float32Array((shellGeo.getAttribute("position") as THREE.BufferAttribute).array);

    // 1) 반투명 Fresnel 큐티클 멤브레인 (중앙은 투명하게, 실루엣 가장자리만 은은한 생체 발광 림)
    this.cuticleUniforms = {
      uRimColor: { value: new THREE.Color("#38bdf8") },
      uCoreColor: { value: new THREE.Color("#0c2444") },
    };
    const cuticleMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.FrontSide,
      blending: THREE.AdditiveBlending,
      uniforms: this.cuticleUniforms,
      vertexShader: `
        varying vec3 vNormalView;
        varying vec3 vViewPos;
        varying float vLocalX;
        void main() {
          vLocalX = position.x;
          vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
          vViewPos = -mvPosition.xyz;
          vNormalView = normalize(normalMatrix * normal);
          gl_Position = projectionMatrix * mvPosition;
        }
      `,
      fragmentShader: `
        uniform vec3 uRimColor;
        uniform vec3 uCoreColor;
        varying vec3 vNormalView;
        varying vec3 vViewPos;
        varying float vLocalX;
        void main() {
          vec3 N = normalize(vNormalView);
          vec3 V = normalize(vViewPos);
          float fresnel = pow(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), 2.5);
          // 선충 큐티클 특유의 미세 체절 고리(annuli) 텍스처
          float annuli = 0.86 + 0.14 * sin(vLocalX * 1.45);
          vec3 color = mix(uCoreColor, uRimColor, fresnel) * annuli;
          float alpha = clamp(0.02 + fresnel * 0.28, 0.0, 0.34);
          gl_FragColor = vec4(color, alpha);
        }
      `,
    });
    const cuticleMesh = new THREE.Mesh(shellGeo, cuticleMat);
    cuticleMesh.renderOrder = 2;
    group.add(cuticleMesh);

    // 2) 극세사 구조 와이어프레임 (입체 곡률 보조)
    const wireMat = new THREE.MeshBasicMaterial({
      color: "#7dd3fc",
      wireframe: true,
      transparent: true,
      opacity: 0.025,
      depthWrite: false,
    });
    const wireMesh = new THREE.Mesh(shellGeo, wireMat);
    group.add(wireMesh);

    // 3) 인두(Pharynx) 이중 구근 해부학 실루엣 (전방 corpus + 좁은 isthmus + terminal bulb)
    const phStart = minX - 2;
    const phLen = 25;
    const phPts: THREE.Vector2[] = [];
    for (let i = 0; i <= 32; i++) {
      const u = i / 32;
      const yPos = phStart + u * phLen;
      const bulb1 = 2.9 * Math.exp(-Math.pow((u - 0.32) / 0.18, 2));
      const bulb2 = 4.2 * Math.exp(-Math.pow((u - 0.82) / 0.13, 2));
      const tube = 1.6 * Math.sin(u * Math.PI);
      const r = Math.max(0.25, tube + bulb1 + bulb2);
      phPts.push(new THREE.Vector2(r, yPos));
    }
    const phGeo = new THREE.LatheGeometry(phPts, 24);
    phGeo.rotateZ(-Math.PI / 2);
    phGeo.translate(0, 4.2, 0);
    phGeo.computeVertexNormals();
    this.pharynxGeo = phGeo;
    this.pharynxRestPos = new Float32Array((phGeo.getAttribute("position") as THREE.BufferAttribute).array);

    const phMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uColor: { value: new THREE.Color("#a78bfa") },
      },
      vertexShader: `
        varying vec3 vNormalView;
        varying vec3 vViewPos;
        void main() {
          vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
          vViewPos = -mvPosition.xyz;
          vNormalView = normalize(normalMatrix * normal);
          gl_Position = projectionMatrix * mvPosition;
        }
      `,
      fragmentShader: `
        uniform vec3 uColor;
        varying vec3 vNormalView;
        varying vec3 vViewPos;
        void main() {
          float f = pow(1.0 - clamp(abs(dot(normalize(vNormalView), normalize(vViewPos))), 0.0, 1.0), 2.1);
          gl_FragColor = vec4(uColor, clamp(0.02 + f * 0.24, 0.0, 0.28));
        }
      `,
    });
    const phMesh = new THREE.Mesh(phGeo, phMat);
    phMesh.renderOrder = 2;
    group.add(phMesh);

    // 4) 전후 중심축 + 등쪽 신경삭(DNC) · 배쪽 신경삭(VNC) 가이드 트랙
    const axisPts: THREE.Vector3[] = [];
    const dorsalPts: THREE.Vector3[] = [];
    const ventralPts: THREE.Vector3[] = [];
    for (let i = 0; i <= 48; i++) {
      const u = i / 48;
      const x = headX + u * length;
      const r = wormRadiusAtU(u) * 0.86;
      axisPts.push(new THREE.Vector3(x, 0, 0));
      dorsalPts.push(new THREE.Vector3(x, r, 0));
      ventralPts.push(new THREE.Vector3(x, -r, 0));
    }

    const axisGeo = new THREE.BufferGeometry().setFromPoints(axisPts);
    this.bodyAxisGeo = axisGeo;
    this.bodyAxisRestPos = new Float32Array((axisGeo.getAttribute("position") as THREE.BufferAttribute).array);
    group.add(
      new THREE.Line(
        axisGeo,
        new THREE.LineBasicMaterial({ color: "#38bdf8", transparent: true, opacity: 0.14 })
      )
    );

    const dorsalGeo = new THREE.BufferGeometry().setFromPoints(dorsalPts);
    this.dorsalCordGeo = dorsalGeo;
    this.dorsalCordRestPos = new Float32Array((dorsalGeo.getAttribute("position") as THREE.BufferAttribute).array);
    group.add(
      new THREE.Line(
        dorsalGeo,
        new THREE.LineBasicMaterial({
          color: "#fb7185",
          transparent: true,
          opacity: 0.2,
          blending: THREE.AdditiveBlending,
        })
      )
    );

    const ventralGeo = new THREE.BufferGeometry().setFromPoints(ventralPts);
    this.ventralCordGeo = ventralGeo;
    this.ventralCordRestPos = new Float32Array((ventralGeo.getAttribute("position") as THREE.BufferAttribute).array);
    group.add(
      new THREE.Line(
        ventralGeo,
        new THREE.LineBasicMaterial({
          color: "#10b981",
          transparent: true,
          opacity: 0.24,
          blending: THREE.AdditiveBlending,
        })
      )
    );

    // 5) 신경환(Nerve Ring) 발광 토러스 (머리쪽 anterior 구간)
    const ringGeo = new THREE.TorusGeometry(10.5, 0.14, 14, 64);
    ringGeo.rotateY(Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({
      color: "#f59e0b",
      transparent: true,
      opacity: 0.3,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const ringMesh = new THREE.Mesh(ringGeo, ringMat);
    ringMesh.position.set(minX + 12, this.nerveRingRestY, 0);
    this.nerveRingMesh = ringMesh;
    group.add(ringMesh);

    // 6) 해부학적 오리엔테이션 플로팅 라벨 (머리 / 신경환 / 꼬리)
    const defaultLabels = TRANSLATIONS.en.labels3d;
    const labelSpecs: Array<{
      key: AnatomicalLabel["key"];
      text: string;
      sub: string;
      color: string;
      x: number;
      y: number;
    }> = [
      { key: "anterior", text: "ANTERIOR", sub: defaultLabels.anteriorSub, color: "#38bdf8", x: headX + 4, y: 18.5 },
      { key: "nerveRing", text: "NERVE RING", sub: defaultLabels.nerveRingSub, color: "#f59e0b", x: minX + 12, y: -17.5 },
      { key: "posterior", text: "POSTERIOR", sub: defaultLabels.posteriorSub, color: "#10b981", x: tailX - 8, y: 17.0 },
    ];
    for (const spec of labelSpecs) {
      const sprite = this.createLabelSprite(spec.text, spec.sub, spec.color);
      sprite.position.set(spec.x, spec.y, 0);
      this.labelGroup.add(sprite);
      this.anatomicalLabels.push({
        key: spec.key,
        title: spec.text,
        accentHex: spec.color,
        sprite,
        restX: spec.x,
        restY: spec.y,
      });
    }
    this.labelGroup.visible = this.visibility.showLabels;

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

  /** 시냅스 엣지의 유기적 곡선(2차 베지어) 제어점 계산 (선충 원통 단면을 따라 바깥쪽으로 자연스럽게 아치 형성) */
  private computeEdgeControlPoint(
    sp: THREE.Vector3,
    dp: THREE.Vector3,
    edgeIdx: number,
    out: THREE.Vector3
  ): THREE.Vector3 {
    const mx = (sp.x + dp.x) * 0.5;
    const my = (sp.y + dp.y) * 0.5;
    const mz = (sp.z + dp.z) * 0.5;
    const len = sp.distanceTo(dp);

    const spineY = this.wasDeformed ? this.sampleSpineOffsetY(mx) : 0;
    let ry = my - spineY;
    let rz = mz;
    const rLen = Math.hypot(ry, rz);

    // 황금각(golden angle) 기반 결정론적 분산으로 겹치는 시냅스 다발을 입체적으로 분리
    const angle = (edgeIdx * 2.3999632) % (Math.PI * 2);
    const jY = Math.cos(angle);
    const jZ = Math.sin(angle);

    if (rLen > 0.35) {
      ry = (ry / rLen) * 0.82 + jY * 0.18;
      rz = (rz / rLen) * 0.82 + jZ * 0.18;
      const nLen = Math.hypot(ry, rz) || 1;
      ry /= nLen;
      rz /= nLen;
    } else {
      ry = jY;
      rz = jZ;
    }

    const bulge = Math.min(5.2, len * 0.14 + 0.45);
    return out.set(mx, my + ry * bulge, mz + rz * bulge);
  }

  /** 단일 엣지(직선 또는 2차 베지어 곡선)의 LineSegments 정점 기록 */
  private writeEdgeGeometry(
    arr: Float32Array,
    edgeSlot: number,
    edgeIdx: number,
    sp: THREE.Vector3,
    dp: THREE.Vector3,
    segs: number
  ): void {
    const stride = segs * 6;
    const base = edgeSlot * stride;
    if (segs <= 1) {
      arr[base] = sp.x;
      arr[base + 1] = sp.y;
      arr[base + 2] = sp.z;
      arr[base + 3] = dp.x;
      arr[base + 4] = dp.y;
      arr[base + 5] = dp.z;
      return;
    }

    const ctrl = this.computeEdgeControlPoint(sp, dp, edgeIdx, this.tempCtrl);
    let px = sp.x;
    let py = sp.y;
    let pz = sp.z;
    for (let s = 1; s <= segs; s++) {
      const t = s / segs;
      const it = 1 - t;
      const w0 = it * it;
      const w1 = 2 * it * t;
      const w2 = t * t;
      const nx = w0 * sp.x + w1 * ctrl.x + w2 * dp.x;
      const ny = w0 * sp.y + w1 * ctrl.y + w2 * dp.y;
      const nz = w0 * sp.z + w1 * ctrl.z + w2 * dp.z;
      const o = base + (s - 1) * 6;
      arr[o] = px;
      arr[o + 1] = py;
      arr[o + 2] = pz;
      arr[o + 3] = nx;
      arr[o + 4] = ny;
      arr[o + 5] = nz;
      px = nx;
      py = ny;
      pz = nz;
    }
  }

  /** 근육 굽힘 변위를 노드·체형 윤곽·인두·신경삭·라벨·시냅스 곡선 전체에 동기화 */
  private applyBodyDeformation(): void {
    const deformed = this.computeSpineDisplacement();
    if (!deformed && !this.wasDeformed) return;

    this.wasDeformed = deformed;

    // 1. 모든 뉴런/근육 동적 위치 갱신
    for (let i = 0; i < this.basePositions.length; i++) {
      const bp = this.basePositions[i];
      const dy = deformed ? this.sampleSpineOffsetY(bp.x) : 0;
      this.nodePositions[i].set(bp.x, bp.y + dy, bp.z);
    }

    // 2. 체형 윤곽(Lathe), 인두, 신경삭, 중심축, 라벨 버텍스 갱신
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
    this.bodyShellGeo.computeVertexNormals();
    deformBuffer(this.pharynxGeo, this.pharynxRestPos);
    this.pharynxGeo.computeVertexNormals();
    deformBuffer(this.bodyAxisGeo, this.bodyAxisRestPos);
    deformBuffer(this.dorsalCordGeo, this.dorsalCordRestPos);
    deformBuffer(this.ventralCordGeo, this.ventralCordRestPos);
    this.nerveRingMesh.position.y =
      this.nerveRingRestY + (deformed ? this.sampleSpineOffsetY(this.nerveRingMesh.position.x) : 0);

    for (const lbl of this.anatomicalLabels) {
      lbl.sprite.position.y = lbl.restY + (deformed ? this.sampleSpineOffsetY(lbl.restX) : 0);
    }

    // 3. 시냅스 곡선 축삭 버텍스 갱신
    const segs = this.currentEdgeSegments;
    const syncLines = (lines: THREE.LineSegments, edgeIndices: number[]) => {
      if (edgeIndices.length === 0) return;
      const posAttr = lines.geometry.getAttribute("position") as THREE.BufferAttribute;
      const arr = posAttr.array as Float32Array;
      for (let k = 0; k < edgeIndices.length; k++) {
        const eIdx = edgeIndices[k];
        const e = this.dataset.edges[eIdx];
        const sp = this.nodePositions[this.simulator.indexById.get(e.source)!];
        const dp = this.nodePositions[this.simulator.indexById.get(e.target)!];
        this.writeEdgeGeometry(arr, k, eIdx, sp, dp, segs);
      }
      posAttr.needsUpdate = true;
    };
    syncLines(this.chemicalLines, this.chemicalEdgeIndices);
    syncLines(this.electricalLines, this.electricalEdgeIndices);
    syncLines(this.nmjLines, this.nmjEdgeIndices);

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
      if (this.pathTubeMesh) {
        this.pathTubeMesh.visible = false;
      }
    } else {
      this.syncPathGeometry();
      this.pathLine.visible = true;
      this.pathMarkers.visible = true;
      if (this.pathTubeMesh) {
        this.pathTubeMesh.visible = true;
      }
    }
    this.updateNodesVisual();
  }

  private syncPathGeometry(): void {
    const pts = new Float32Array(this.pathNodeIndices.length * 3);
    const vecs: THREE.Vector3[] = [];
    for (let i = 0; i < this.pathNodeIndices.length; i++) {
      const p = this.nodePositions[this.pathNodeIndices[i]];
      pts[i * 3] = p.x;
      pts[i * 3 + 1] = p.y;
      pts[i * 3 + 2] = p.z;
      vecs.push(p.clone());
    }
    this.pathLineGeo.setAttribute("position", new THREE.BufferAttribute(pts, 3));
    this.pathMarkersGeo.setAttribute("position", new THREE.BufferAttribute(pts.slice(), 3));

    if (this.pathTubeMesh) {
      this.scene.remove(this.pathTubeMesh);
      this.pathTubeMesh.geometry.dispose();
      this.pathTubeMesh = null;
    }
    if (vecs.length >= 2) {
      const curve = new THREE.CatmullRomCurve3(vecs, false, "catmullrom", 0.15);
      const tubularSegments = Math.max(16, (vecs.length - 1) * 14);
      const tubeGeo = new THREE.TubeGeometry(curve, tubularSegments, 0.24, 8, false);
      this.pathTubeMesh = new THREE.Mesh(tubeGeo, this.pathTubeMat);
      this.pathTubeMesh.renderOrder = 9;
      this.scene.add(this.pathTubeMesh);
    }
  }

  /** 시냅스 타입별 곡선(또는 직선) LineSegments 버퍼 생성 */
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
    this.currentEdgeSegments = this.visibility.curvedEdges ? 6 : 1;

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

    const segs = this.currentEdgeSegments;
    const createLineLayer = (edgeIndices: number[], opacity: number): THREE.LineSegments => {
      const floatCount = edgeIndices.length * segs * 6;
      const positions = new Float32Array(floatCount);
      const colors = new Float32Array(floatCount);
      for (let k = 0; k < edgeIndices.length; k++) {
        const eIdx = edgeIndices[k];
        const e = this.dataset.edges[eIdx];
        const sIdx = this.simulator.indexById.get(e.source)!;
        const dIdx = this.simulator.indexById.get(e.target)!;
        this.writeEdgeGeometry(positions, k, eIdx, this.nodePositions[sIdx], this.nodePositions[dIdx], segs);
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

    this.chemicalLines = createLineLayer(this.chemicalEdgeIndices, 0.56);
    this.electricalLines = createLineLayer(this.electricalEdgeIndices, 0.52);
    this.nmjLines = createLineLayer(this.nmjEdgeIndices, 0.44);

    this.chemicalLines.visible = this.visibility.showChemical;
    this.electricalLines.visible = this.visibility.showElectrical;
    this.nmjLines.visible = this.visibility.showMuscles;

    this.scene.add(this.chemicalLines, this.electricalLines, this.nmjLines);
    this.updateEdgeColors();
  }

  /** 시뮬레이션 상태와 선택 포커스에 맞춰 뉴런·형광 코로나·근육·레티클 갱신 */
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
      const isHovered = nodeIdx === this.hoveredNodeIdx;
      const isNeighbor = this.selectedNeighbors.has(nodeIdx);
      const isOnPath = this.pathNodeSet.has(nodeIdx);
      const isVisible = visibleRoles.has(node.primaryRole) || isSelected || isNeighbor || isOnPath;

      const ao = i * 3;
      this.auraPositions[ao] = pos.x;
      this.auraPositions[ao + 1] = pos.y;
      this.auraPositions[ao + 2] = pos.z;

      if (!isVisible) {
        this.dummy.position.set(0, 0, 0);
        this.dummy.scale.setScalar(0.0001);
        this.dummy.updateMatrix();
        this.neuronMesh.setMatrixAt(i, this.dummy.matrix);
        this.auraSizes[i] = 0;
        continue;
      }

      // 기본 크기 + 시냅스 차수 비례 + 활성도 펄스 확대
      const degBoost = Math.min(0.45, (node.inDegree + node.outDegree) * 0.009);
      let scale = 0.78 + degBoost + act * 0.95;
      if (isSelected) scale *= 1.45;
      else if (isOnPath) scale *= 1.38;
      else if (isHovered) scale *= 1.24;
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
        // 활성 발화 뉴런은 HDR 휘도 증폭으로 UnrealBloom 선택적 발광 유도
        const hdrBoost = 1.0 + Math.pow(act, 0.85) * 1.55;
        this.tempColor.multiplyScalar(hdrBoost);
      } else if (pot < -0.08) {
        // 과분극(억제) 상태: 푸른 보라빛으로 가라앉음
        this.tempColor.lerp(new THREE.Color("#312e81"), Math.min(0.8, -pot * 1.4));
      } else if (isOnPath) {
        this.tempColor.multiplyScalar(1.35);
      }

      this.neuronMesh.setColorAt(i, this.tempColor);

      // GCaMP 형광 발화 코로나(Aura) 크기 및 색상 갱신
      if (act > 0.08) {
        const pulse = 1.0 + Math.sin(this.elapsedTime * 7.0 + i * 0.9) * 0.08;
        this.auraSizes[i] = (2.1 + Math.pow(act, 0.75) * 6.2) * pulse;
        const glowGain = 0.42 + act * 0.85;
        this.auraColors[ao] = Math.min(1.6, this.tempColor.r * glowGain);
        this.auraColors[ao + 1] = Math.min(1.6, this.tempColor.g * glowGain);
        this.auraColors[ao + 2] = Math.min(1.6, this.tempColor.b * glowGain);
      } else if (isSelected || isOnPath) {
        this.auraSizes[i] = isSelected ? 4.4 : 3.8;
        this.auraColors[ao] = isOnPath ? 1.1 : 0.35;
        this.auraColors[ao + 1] = isOnPath ? 0.92 : 0.85;
        this.auraColors[ao + 2] = isOnPath ? 0.25 : 1.15;
      } else {
        this.auraSizes[i] = 0;
      }
    }

    this.neuronMesh.instanceMatrix.needsUpdate = true;
    if (this.neuronMesh.instanceColor) {
      this.neuronMesh.instanceColor.needsUpdate = true;
    }
    (this.auraGeo.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
    (this.auraGeo.getAttribute("aColor") as THREE.BufferAttribute).needsUpdate = true;
    (this.auraGeo.getAttribute("aSize") as THREE.BufferAttribute).needsUpdate = true;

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
        if (act > 0.3) {
          this.tempColor.lerp(HOT_EXCITATORY, (act - 0.3) * 0.85);
          this.tempColor.multiplyScalar(1.0 + (act - 0.3) * 1.1);
        }
        this.muscleMesh.setColorAt(i, this.tempColor);
      }
      this.muscleMesh.instanceMatrix.needsUpdate = true;
      if (this.muscleMesh.instanceColor) {
        this.muscleMesh.instanceColor.needsUpdate = true;
      }
    }

    // 선택 듀얼-링 레티클 할로 갱신 (부드러운 호흡 애니메이션)
    if (this.selectedNodeIdx !== null) {
      this.selectionHalo.visible = true;
      this.selectionHalo.position.copy(this.nodePositions[this.selectedNodeIdx]);
      this.selectionHalo.lookAt(this.camera.position);
      const pulse = 1.0 + Math.sin(this.elapsedTime * 4.2) * 0.14;
      this.selectionOuterRing.scale.setScalar(pulse);
    } else {
      this.selectionHalo.visible = false;
    }

    // 호버 3D 레티클 갱신
    if (this.hoveredNodeIdx !== null && this.hoveredNodeIdx !== this.selectedNodeIdx) {
      this.hoverHalo.visible = true;
      this.hoverHalo.position.copy(this.nodePositions[this.hoveredNodeIdx]);
      this.hoverHalo.lookAt(this.camera.position);
      const hp = 1.05 + Math.sin(this.elapsedTime * 6.5) * 0.08;
      this.hoverHalo.scale.setScalar(hp);
    } else {
      this.hoverHalo.visible = false;
    }
  }

  /** 시냅스 곡선 축삭 색상(활성도·극성·포커스·방향성 파동 반영) 실시간 갱신 */
  private updateEdgeColors(): void {
    const focusMode = this.selectedNodeIdx !== null;
    const sel = this.selectedNodeIdx;
    const segs = this.currentEdgeSegments;
    const stride = segs * 6;
    const wavePhase = this.elapsedTime * 2.4;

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
            const boost = 0.68 + flow * 0.62;
            r *= boost;
            g *= boost;
            b *= boost;
          } else {
            // 비선택 엣지는 매우 어둡게, 단 활성 전류가 흐르면 은은하게 표시
            const f = flow * 0.35;
            r = 0.018 + f * 0.8;
            g = 0.028 + f * 0.6;
            b = 0.055 + f * 0.4;
          }
        } else {
          // 전체 보기 모드
          if (kind === "electrical") {
            r = 0.06 + flow * 0.28;
            g = 0.3 + flow * 0.82;
            b = 0.36 + flow * 0.78;
          } else if (kind === "nmj") {
            r = 0.34 + flow * 0.78;
            g = 0.1 + flow * 0.48;
            b = 0.24 + flow * 0.28;
          } else if (effPol === "inhibitory") {
            r = 0.44 + flow * 0.78;
            g = 0.07 + flow * 0.2;
            b = 0.22 + flow * 0.32;
          } else {
            r = 0.12 + flow * 0.96;
            g = 0.24 + flow * 0.82;
            b = 0.46 + flow * 0.44;
          }
          // 가중치가 약하고 비활성인 엣지는 시각 노이즈 억제를 위해 어둡게 스케일
          const baseVis = Math.min(1.18, 0.24 + Math.log1p(e.weight) * 0.15 + flow * 1.2);
          r *= baseVis;
          g *= baseVis;
          b *= baseVis;
        }

        const base = k * stride;
        const hasWave = flow > 0.16 && segs > 1;
        for (let s = 0; s < segs; s++) {
          const t0 = s / segs;
          const t1 = (s + 1) / segs;
          // 시냅스전(source) → 시냅스후(target) 방향성 그라데이션 + 활성 전도 파동 하이라이트
          let g0 = 1.08 - t0 * 0.3;
          let g1 = 1.08 - t1 * 0.3;
          if (hasWave) {
            const w0 = 0.5 + 0.5 * Math.sin((t0 * 6.283) - wavePhase + (eIdx & 7));
            const w1 = 0.5 + 0.5 * Math.sin((t1 * 6.283) - wavePhase + (eIdx & 7));
            g0 += w0 * flow * 0.42;
            g1 += w1 * flow * 0.42;
          }
          const o = base + s * 6;
          arr[o] = r * g0;
          arr[o + 1] = g * g0;
          arr[o + 2] = b * g0;
          arr[o + 3] = r * g1;
          arr[o + 4] = g * g1;
          arr[o + 5] = b * g1;
        }
      }

      colorAttr.needsUpdate = true;
    };

    paintLayer(this.chemicalLines, this.chemicalEdgeIndices, "chemical");
    paintLayer(this.electricalLines, this.electricalEdgeIndices, "electrical");
    paintLayer(this.nmjLines, this.nmjEdgeIndices, "nmj");
  }

  /** 활성 곡선 시냅스를 따라 흘러가는 신호 펄스 파티클 스폰 및 이동 */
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

    // 3. 버퍼 기록 (곡선 축삭을 정확히 따라가는 유성형 3단 트레일 + HDR 발광)
    const steps = this.pulseTrailSteps;
    const curved = this.visibility.curvedEdges;
    let vertIdx = 0;
    for (let i = 0; i < this.pulses.length; i++) {
      const p = this.pulses[i];
      const sp = p.srcPos;
      const dp = p.dstPos;
      const ctrl = curved ? this.computeEdgeControlPoint(sp, dp, p.edgeIdx, this.tempCtrl) : null;

      let br: number;
      let bg: number;
      let bb: number;
      if (p.isElectrical) {
        br = 0.35;
        bg = 1.45;
        bb = 1.42;
      } else if (p.isInhibitory) {
        br = 1.55;
        bg = 0.28;
        bb = 0.58;
      } else {
        br = 1.5;
        bg = 1.32;
        bb = 0.65;
      }

      for (let s = 0; s < steps; s++) {
        const ts = Math.max(0, p.t - s * 0.045);
        const env = Math.sin(ts * Math.PI);
        const falloff = s === 0 ? 1.0 : s === 1 ? 0.52 : 0.24;
        const gain = env * falloff;

        const o = vertIdx * 3;
        if (ctrl) {
          const it = 1 - ts;
          const w0 = it * it;
          const w1 = 2 * it * ts;
          const w2 = ts * ts;
          this.pulsePositions[o] = w0 * sp.x + w1 * ctrl.x + w2 * dp.x;
          this.pulsePositions[o + 1] = w0 * sp.y + w1 * ctrl.y + w2 * dp.y;
          this.pulsePositions[o + 2] = w0 * sp.z + w1 * ctrl.z + w2 * dp.z;
        } else {
          this.pulsePositions[o] = sp.x + (dp.x - sp.x) * ts;
          this.pulsePositions[o + 1] = sp.y + (dp.y - sp.y) * ts;
          this.pulsePositions[o + 2] = sp.z + (dp.z - sp.z) * ts;
        }

        this.pulseColors[o] = br * gain;
        this.pulseColors[o + 1] = bg * gain;
        this.pulseColors[o + 2] = bb * gain;
        vertIdx++;
      }
    }

    this.pulseGeometry.setDrawRange(0, vertIdx);
    (this.pulseGeometry.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
    (this.pulseGeometry.getAttribute("color") as THREE.BufferAttribute).needsUpdate = true;
  }

  /** 자극 주입 시 해당 뉴런 위치에서 확장되는 3D 광파 충격파 링 생성 */
  public triggerStimulusWave(nodeIds: string[]): void {
    const maxWaves = 28;
    for (const id of nodeIds) {
      const idx = this.simulator.indexById.get(id);
      if (idx === undefined) continue;
      if (this.stimulusWaves.length >= maxWaves) {
        const oldest = this.stimulusWaves.shift()!;
        this.scene.remove(oldest.mesh);
        oldest.mat.dispose();
      }
      const node = this.dataset.nodes[idx];
      const baseCol = ROLE_COLORS[node.primaryRole].clone().multiplyScalar(1.45);
      const mat = new THREE.MeshBasicMaterial({
        color: baseCol,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.92,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        depthTest: false,
        toneMapped: false,
      });
      const mesh = new THREE.Mesh(this.waveGeo, mat);
      mesh.position.copy(this.nodePositions[idx]);
      mesh.renderOrder = 8;
      this.scene.add(mesh);
      this.stimulusWaves.push({ mesh, mat, nodeIdx: idx, age: 0, duration: 0.95 });
    }
  }

  /** 확장 충격파 링 애니메이션 갱신 */
  private updateStimulusWaves(dtSec: number): void {
    let write = 0;
    for (let i = 0; i < this.stimulusWaves.length; i++) {
      const w = this.stimulusWaves[i];
      w.age += dtSec;
      if (w.age >= w.duration) {
        this.scene.remove(w.mesh);
        w.mat.dispose();
        continue;
      }
      const u = w.age / w.duration;
      const easeOut = 1 - Math.pow(1 - u, 3);
      w.mesh.position.copy(this.nodePositions[w.nodeIdx]);
      w.mesh.lookAt(this.camera.position);
      w.mesh.scale.setScalar(0.9 + easeOut * 5.8);
      w.mat.opacity = (1 - u) * (1 - u) * 0.92;
      this.stimulusWaves[write++] = w;
    }
    this.stimulusWaves.length = write;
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

  /** 세로형 모바일 화면에서는 전체 선충이 잘리지 않도록 카메라 거리를 자동 보정 */
  private getPortraitDistanceScale(): number {
    const aspect = this.camera.aspect;
    if (aspect < 0.85) return 1.55;
    if (aspect < 1.15) return 1.22;
    return 1.0;
  }

  /** 해부학적 카메라 프리셋 이동 */
  public setCameraPreset(preset: CameraPreset): void {
    const scale = this.getPortraitDistanceScale();
    if (preset === "lateral") {
      this.cameraLerpLookAt = new THREE.Vector3(-8, 0, 0);
      this.cameraLerpTargetPos = new THREE.Vector3(-8, 22 * scale, 155 * scale);
    } else if (preset === "head") {
      this.cameraLerpLookAt = new THREE.Vector3(-58, 6, 0);
      this.cameraLerpTargetPos = new THREE.Vector3(-56, 14, 42 * Math.min(1.25, scale));
    } else if (preset === "dorsal") {
      this.cameraLerpLookAt = new THREE.Vector3(-8, 0, 0);
      this.cameraLerpTargetPos = new THREE.Vector3(-8, 165 * scale, 8);
    } else if (preset === "tail") {
      this.cameraLerpLookAt = new THREE.Vector3(58, 0, 0);
      this.cameraLerpTargetPos = new THREE.Vector3(66, 12, 46 * Math.min(1.25, scale));
    }
  }

  /** 3D 해부학 오리엔테이션 라벨 언어 전환 */
  public setLocale(locale: Locale): void {
    const subMap = TRANSLATIONS[locale].labels3d;
    for (const lbl of this.anatomicalLabels) {
      const sub =
        lbl.key === "anterior"
          ? subMap.anteriorSub
          : lbl.key === "nerveRing"
            ? subMap.nerveRingSub
            : subMap.posteriorSub;
      const fresh = this.createLabelSprite(lbl.title, sub, lbl.accentHex);
      const oldMat = lbl.sprite.material as THREE.SpriteMaterial;
      const newMat = fresh.material as THREE.SpriteMaterial;
      oldMat.map?.dispose();
      oldMat.map = newMat.map;
      oldMat.needsUpdate = true;
      newMat.dispose();
    }
  }

  /** 자동 궤도 회전(Showcase Orbit) 토글 */
  public setAutoRotate(enabled: boolean): void {
    this.controls.autoRotate = enabled;
  }

  /** UnrealBloom 발광 강도 조절 */
  public setBloomStrength(strength: number): void {
    this.bloomPass.strength = Math.max(0, Math.min(1.6, strength));
  }

  /** 렌더링 비주얼 테마 전환 (암시야 형광 / 사이버 네온 / 바이오 랩) */
  public setVisualTheme(theme: VisualTheme): number {
    if (theme === "cyber") {
      this.scene.background = new THREE.Color("#050311");
      (this.scene.fog as THREE.FogExp2).color.set("#050311");
      this.backdropUniforms.uTopColor.value.set("#11072b");
      this.backdropUniforms.uMidColor.value.set("#1a0b38");
      this.backdropUniforms.uBottomColor.value.set("#04020b");
      this.cuticleUniforms.uRimColor.value.set("#c084fc");
      this.cuticleUniforms.uCoreColor.value.set("#1e0b36");
      this.stageUniforms.uGridColor.value.set("#a855f7");
      this.stageUniforms.uOpacity.value = 0.25;
      this.hemiLight.color.set("#e9d5ff");
      this.rimLight.color.set("#f43f5e");
      this.bloomPass.strength = 0.78;
      this.renderer.toneMappingExposure = 1.18;
      return 0.78;
    }
    if (theme === "biolab") {
      this.scene.background = new THREE.Color("#0b1526");
      (this.scene.fog as THREE.FogExp2).color.set("#0b1526");
      this.backdropUniforms.uTopColor.value.set("#162844");
      this.backdropUniforms.uMidColor.value.set("#1c3252");
      this.backdropUniforms.uBottomColor.value.set("#0a1322");
      this.cuticleUniforms.uRimColor.value.set("#7dd3fc");
      this.cuticleUniforms.uCoreColor.value.set("#122b4a");
      this.stageUniforms.uGridColor.value.set("#94a3b8");
      this.stageUniforms.uOpacity.value = 0.26;
      this.hemiLight.color.set("#e0f2fe");
      this.rimLight.color.set("#38bdf8");
      this.bloomPass.strength = 0.3;
      this.renderer.toneMappingExposure = 1.08;
      return 0.3;
    }
    // darkfield (기본값)
    this.scene.background = new THREE.Color("#040812");
    (this.scene.fog as THREE.FogExp2).color.set("#040812");
    this.backdropUniforms.uTopColor.value.set("#061022");
    this.backdropUniforms.uMidColor.value.set("#0b1830");
    this.backdropUniforms.uBottomColor.value.set("#03060d");
    this.cuticleUniforms.uRimColor.value.set("#38bdf8");
    this.cuticleUniforms.uCoreColor.value.set("#0c2444");
    this.stageUniforms.uGridColor.value.set("#38bdf8");
    this.stageUniforms.uOpacity.value = 0.22;
    this.hemiLight.color.set("#bae6fd");
    this.rimLight.color.set("#818cf8");
    this.bloomPass.strength = 0.55;
    this.renderer.toneMappingExposure = 1.12;
    return 0.55;
  }

  public applyVisibility(): void {
    this.bodyGroup.visible = this.visibility.showBody;
    this.labelGroup.visible = this.visibility.showLabels;
    this.stageMesh.visible = this.visibility.showBody;
    this.muscleMesh.visible = this.visibility.showMuscles;
    this.buildEdgeLayers();
    this.updateNodesVisual();
  }

  public renderFrame(dtSec: number): void {
    this.elapsedTime += dtSec;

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

    // 미세입자 보케 아주 느린 부유 회전
    this.ambientDust.rotation.y = this.elapsedTime * 0.014;
    this.ambientDust.rotation.x = Math.sin(this.elapsedTime * 0.06) * 0.03;

    this.controls.update();
    this.applyBodyDeformation();
    this.updateNodesVisual();
    this.updateEdgeColors();
    this.updatePulses(dtSec);
    this.updateStimulusWaves(dtSec);
    this.composer.render();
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
    if (e.pointerType === "touch") return;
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
    const threshold = e.pointerType === "touch" ? 12 : 5;
    if (Math.hypot(dx, dy) > threshold) return; // 드래그 회전은 클릭 무시

    const hit = this.pickNeuronAt(e.clientX, e.clientY);
    this.selectNode(hit);

    // 모바일 터치 더블탭으로 뉴런 자극 지원
    if (e.pointerType === "touch" && hit !== null) {
      const now = performance.now();
      if (this.lastTapNodeIdx === hit && now - this.lastTapTime < 340) {
        this.onDoubleClickCallback?.(hit);
        this.lastTapTime = 0;
        this.lastTapNodeIdx = null;
      } else {
        this.lastTapTime = now;
        this.lastTapNodeIdx = hit;
      }
    }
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
    const dpr = Math.min(window.devicePixelRatio, 2);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(w, h);
    this.composer.setPixelRatio(dpr);
    this.composer.setSize(w, h);
    this.bloomPass.setSize(w, h);
    this.auraMat.uniforms.uScale.value = 230.0 * dpr;
  }

  public getNodeByIndex(idx: number): ConnectomeNode {
    return this.dataset.nodes[idx];
  }

  public dispose(): void {
    this.resizeObserver.disconnect();
    if (this.pathTubeMesh) {
      this.pathTubeMesh.geometry.dispose();
    }
    for (const w of this.stimulusWaves) {
      this.scene.remove(w.mesh);
      w.mat.dispose();
    }
    this.waveGeo.dispose();
    this.auraGeo.dispose();
    this.auraMat.dispose();
    this.pathTubeMat.dispose();
    this.glowTexture.dispose();
    this.envTexture.dispose();
    this.pmremGenerator.dispose();
    this.composer.dispose();
    this.renderer.dispose();
  }
}
