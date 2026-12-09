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
  freeRoam: boolean;
  followWorm: boolean;
  curvedEdges: boolean;
  showLabels: boolean;
  minWeight: number;
  visibleRoles: Set<PrimaryRole>;
}

export type CameraPreset = "lateral" | "head" | "dorsal" | "tail";
export type VisualTheme = "darkfield" | "cyber" | "biolab";
export type LocomotionState = "forward" | "reversal" | "omega" | "foraging" | "stationary";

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
  srcIdx: number;
  dstIdx: number;
  t: number;
  speed: number;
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
 * - 체내 해부학 좌표 기반 2차 베지어 축삭 라우팅 (굽힘 시 외피 밖 돌출 완전 방지)
 * - 커스텀 셰이더 기반 GCaMP 형광 코로나, Fresnel 큐티클·인두 외피, 밀폐형 바이오 챔버 서식지
 * - 지령 뉴런(AVB/PVC/AVA/AVD) 연동 3D 자유 유영(전진·후진 회피·오메가 회전) 및 생체 발광 항적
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
    uWormPos: { value: THREE.Vector3 };
  };
  private chamberWallUniforms!: {
    uColor: { value: THREE.Color };
    uOpacity: { value: number };
  };
  private chamberRimMats: THREE.MeshBasicMaterial[] = [];
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly rimLight: THREE.DirectionalLight;
  private readonly wormLight: THREE.PointLight;

  // 제한된 3D 원통형 바이오 챔버(서식지) 상수
  private readonly chamberRadius = 175;
  private readonly chamberFloorY = -28;
  private readonly chamberTopY = 56;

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
  private readonly habitatGroup: THREE.Group;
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

  // 3D 등-배/좌-우 유연 척추(49 샘플) & 자유 유영 운동학 버퍼
  private bodyMinX = -70;
  private bodyMaxX = 70;
  private readonly spineSamples = 49;
  private readonly spinePos: THREE.Vector3[] = [];
  private readonly spineT: THREE.Vector3[] = [];
  private readonly spineN: THREE.Vector3[] = [];
  private readonly spineB: THREE.Vector3[] = [];
  private readonly localSpinePos: THREE.Vector3[] = [];
  private readonly localSpineT: THREE.Vector3[] = [];
  private readonly localSpineN: THREE.Vector3[] = [];
  private readonly localSpineB: THREE.Vector3[] = [];

  // 지령 뉴런 인덱스 그룹 (커넥톰 발화 -> 실제 유영 행동 연동)
  private readonly fwdNeuronIndices: number[] = [];
  private readonly revNeuronIndices: number[] = [];
  private readonly leftSteerIndices: number[] = [];
  private readonly rightSteerIndices: number[] = [];
  private readonly chemoNeuronIndices: number[] = [];

  // 3D 자유 유영 상태 머신
  private readonly wormPos = new THREE.Vector3(0, 8, 0);
  private readonly prevWormPos = new THREE.Vector3(0, 8, 0);
  private wormYaw = 0;
  private wormPitch = 0;
  private wormRoll = 0;
  private readonly wormQuat = new THREE.Quaternion();
  private readonly wormEuler = new THREE.Euler(0, 0, 0, "YXZ");
  private wavePhase = 0;
  private smoothedTurnRate = 0;
  private smoothedPitchRate = 0;
  private currentSpeed = 0;
  private behaviorTimer = 0;
  private reversalCooldown = 0;
  private omegaDirection = 1;
  private wanderSeed = Math.random() * 100;
  public locomotionState: LocomotionState = "forward";

  // 생체 발광 유영 항적(Wake Trail)
  private readonly trailMaxPoints = 160;
  private readonly trailHistory: THREE.Vector3[] = [];
  private readonly trailGeo: THREE.BufferGeometry;
  private readonly trailPosAttr: THREE.BufferAttribute;
  private readonly trailColAttr: THREE.BufferAttribute;
  private readonly swimTrailLine: THREE.Line;
  private trailSampleAccum = 0;

  private bodyShellGeo!: THREE.BufferGeometry;
  private bodyShellRestPos!: Float32Array;
  private pharynxGeo!: THREE.BufferGeometry;
  private pharynxRestPos!: Float32Array;
  private pharynxStartX = -80;
  private pharynxLen = 20;
  private bodyAxisGeo!: THREE.BufferGeometry;
  private bodyAxisRestPos!: Float32Array;
  private dorsalCordGeo!: THREE.BufferGeometry;
  private dorsalCordRestPos!: Float32Array;
  private ventralCordGeo!: THREE.BufferGeometry;
  private ventralCordRestPos!: Float32Array;
  private nerveRingMesh!: THREE.Mesh;
  private nerveRingRestX = -68;
  private nerveRingRestY = 0;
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
  private chemicalRestPos!: Float32Array;
  private electricalRestPos!: Float32Array;
  private nmjRestPos!: Float32Array;
  private currentEdgeSegments = 10;

  private chemicalEdgeIndices: number[] = [];
  private electricalEdgeIndices: number[] = [];
  private nmjEdgeIndices: number[] = [];
  private readonly pharyngealEdgeMask: Uint8Array;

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
    freeRoam: true,
    followWorm: true,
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
  private readonly tempVecA = new THREE.Vector3();
  private readonly tempVecB = new THREE.Vector3();
  private readonly tempVecC = new THREE.Vector3();
  private readonly tempVecD = new THREE.Vector3();
  private readonly tempMat4 = new THREE.Matrix4();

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
    this.scene.fog = new THREE.FogExp2("#040812", 0.00048);

    const w = Math.max(container.clientWidth, 1);
    const h = Math.max(container.clientHeight, 1);
    this.camera = new THREE.PerspectiveCamera(45, w / h, 0.5, 1600);
    const initDistScale = w / h < 0.85 ? 1.55 : w / h < 1.15 ? 1.22 : 1.0;
    this.camera.position.set(-10, 38 * initDistScale, 172 * initDistScale);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    const dpr = Math.min(window.devicePixelRatio, 2);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.14;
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
    this.scene.environmentIntensity = 0.55;

    // 부드러운 원형 글로우 스프라이트 텍스처
    this.glowTexture = this.createRadialGlowTexture();

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.autoRotate = false;
    this.controls.autoRotateSpeed = 0.65;
    this.controls.minDistance = 8;
    this.controls.maxDistance = 560;
    this.controls.target.set(0, 8, 0);

    // 척추 샘플 벡터 사전 할당
    for (let s = 0; s < this.spineSamples; s++) {
      this.spinePos.push(new THREE.Vector3());
      this.spineT.push(new THREE.Vector3(1, 0, 0));
      this.spineN.push(new THREE.Vector3(0, 1, 0));
      this.spineB.push(new THREE.Vector3(0, 0, 1));
      this.localSpinePos.push(new THREE.Vector3());
      this.localSpineT.push(new THREE.Vector3(1, 0, 0));
      this.localSpineN.push(new THREE.Vector3(0, 1, 0));
      this.localSpineB.push(new THREE.Vector3(0, 0, 1));
    }

    // 유영 지령 뉴런 인덱스 매핑
    const collectIdx = (ids: string[], dest: number[]) => {
      for (const id of ids) {
        const idx = simulator.indexById.get(id);
        if (idx !== undefined) dest.push(idx);
      }
    };
    collectIdx(["AVBL", "AVBR", "PVCL", "PVCR", "DB1", "VB2", "DB2", "VB3"], this.fwdNeuronIndices);
    collectIdx(["AVAL", "AVAR", "AVDL", "AVDR", "AVEL", "AVER", "DA1", "VA1"], this.revNeuronIndices);
    collectIdx(["AIYL", "AIBL", "AIZL", "SMDDL", "SMDVL", "RMDVL", "RMDDL", "ASEL", "AWCL"], this.leftSteerIndices);
    collectIdx(["AIYR", "AIBR", "AIZR", "SMDDR", "SMDVR", "RMDVR", "RMDDR", "ASER", "AWCR"], this.rightSteerIndices);
    collectIdx(["ASEL", "ASER", "AWCL", "AWCR", "AIYL", "AIYR", "AIBL", "AIBR"], this.chemoNeuronIndices);

    // 생체 발광 유영 항적 라인 초기화
    const trailPositions = new Float32Array(this.trailMaxPoints * 3);
    const trailColors = new Float32Array(this.trailMaxPoints * 3);
    this.trailPosAttr = new THREE.BufferAttribute(trailPositions, 3);
    this.trailColAttr = new THREE.BufferAttribute(trailColors, 3);
    this.trailGeo = new THREE.BufferGeometry();
    this.trailGeo.setAttribute("position", this.trailPosAttr);
    this.trailGeo.setAttribute("color", this.trailColAttr);
    this.trailGeo.setDrawRange(0, 0);
    const trailMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.72,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    });
    this.swimTrailLine = new THREE.Line(this.trailGeo, trailMat);
    this.swimTrailLine.frustumCulled = false;
    this.scene.add(this.swimTrailLine);

    // 균일 전방위 바이오 챔버 조명 + 선충 추적 스포트라이트 (어느 구역에서도 어두워지지 않도록 보장)
    this.hemiLight = new THREE.HemisphereLight("#cbe8ff", "#111b33", 0.82);
    const keyLight = new THREE.DirectionalLight("#e0f2fe", 1.35);
    keyLight.position.set(95, 140, 110);
    const fillLight = new THREE.DirectionalLight("#7dd3fc", 0.75);
    fillLight.position.set(-110, 80, 95);
    this.rimLight = new THREE.DirectionalLight("#818cf8", 0.95);
    this.rimLight.position.set(-85, 45, -120);
    this.wormLight = new THREE.PointLight("#e0f2fe", 2.1, 280, 1.0);
    this.wormLight.position.set(0, 44, 0);
    this.scene.add(this.hemiLight, keyLight, fillLight, this.rimLight, this.wormLight);

    // 0. 심해/암시야 그라데이션 배경 돔 + 챔버 내부 미세입자 보케 + 밀폐형 3D 원통 바이오 챔버
    this.scene.add(this.buildBackdropDome());
    this.ambientDust = this.buildAmbientDust();
    this.scene.add(this.ambientDust);
    this.habitatGroup = this.buildBioChamberHabitat();
    this.scene.add(this.habitatGroup);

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

    // 5. 인두 내부 시냅스 마스크 사전 계산 + 시냅스 곡선 축삭 세그먼트 초기화
    this.pharyngealEdgeMask = new Uint8Array(dataset.edges.length);
    for (let i = 0; i < dataset.edges.length; i++) {
      const e = dataset.edges[i];
      const sIdx = simulator.indexById.get(e.source);
      const dIdx = simulator.indexById.get(e.target);
      if (
        sIdx !== undefined &&
        dIdx !== undefined &&
        dataset.nodes[sIdx].system === "pharyngeal" &&
        dataset.nodes[dIdx].system === "pharyngeal"
      ) {
        this.pharyngealEdgeMask[i] = 1;
      }
    }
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
    const geo = new THREE.SphereGeometry(780, 32, 24);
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

  /** 챔버 내부 유체 부유 미세입자 보케 (제한된 원통 공간 내부에 분포) */
  private buildAmbientDust(): THREE.Points {
    const count = 260;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const palette = [
      new THREE.Color("#38bdf8"),
      new THREE.Color("#818cf8"),
      new THREE.Color("#94a3b8"),
    ];
    const maxR = this.chamberRadius - 10;
    const minY = this.chamberFloorY + 4;
    const maxY = this.chamberTopY - 4;
    for (let i = 0; i < count; i++) {
      const r = Math.sqrt(Math.random()) * maxR;
      const theta = Math.random() * Math.PI * 2;
      positions[i * 3] = r * Math.cos(theta);
      positions[i * 3 + 1] = minY + Math.random() * (maxY - minY);
      positions[i * 3 + 2] = r * Math.sin(theta);

      const c = palette[i % palette.length];
      const dim = 0.25 + Math.random() * 0.42;
      colors[i * 3] = c.r * dim;
      colors[i * 3 + 1] = c.g * dim;
      colors[i * 3 + 2] = c.b * dim;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const mat = new THREE.PointsMaterial({
      size: 2.0,
      map: this.glowTexture,
      vertexColors: true,
      transparent: true,
      opacity: 0.36,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      sizeAttenuation: true,
    });
    return new THREE.Points(geo, mat);
  }

  /** 밀폐형 3D 광학 페트리 디시 / 바이오 챔버 서식지 (바닥 격자+집광 풀 + 반투명 Fresnel 유리벽 + 상/하 림) */
  private buildBioChamberHabitat(): THREE.Group {
    const group = new THREE.Group();
    const R = this.chamberRadius;
    const floorY = this.chamberFloorY;
    const topY = this.chamberTopY;
    const height = topY - floorY;
    const midY = (floorY + topY) * 0.5;

    // 1. 광학 바닥 디시 플레이트 (미세 격자 + 동심원 + 선충 아래 은은한 발광 집광 풀)
    const floorGeo = new THREE.CircleGeometry(R, 96);
    floorGeo.rotateX(-Math.PI / 2);
    this.stageUniforms = {
      uGridColor: { value: new THREE.Color("#38bdf8") },
      uOpacity: { value: 0.28 },
      uWormPos: { value: new THREE.Vector3(0, 8, 0) },
    };
    const floorMat = new THREE.ShaderMaterial({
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
        uniform vec3 uWormPos;
        varying vec3 vWorldPos;
        void main() {
          vec2 p = vWorldPos.xz;
          float r = length(p);
          float normR = r / ${R.toFixed(1)};
          if (normR > 1.0) discard;

          // 미세 격자(10 unit) + 주 격자(35 unit)
          vec2 minorG = abs(fract(p / 10.0 - 0.5) - 0.5) / max(fwidth(p / 10.0), 0.001);
          float minorLine = 1.0 - min(min(minorG.x, minorG.y), 1.0);
          vec2 majorG = abs(fract(p / 35.0 - 0.5) - 0.5) / max(fwidth(p / 35.0), 0.001);
          float majorLine = 1.0 - min(min(majorG.x, majorG.y), 1.0);

          // 동심원 스케일 링 + 외곽 챔버 테두리 링
          float ringDist = abs(fract(r / 43.75 - 0.5) - 0.5) / max(fwidth(r / 43.75), 0.001);
          float ringLine = (1.0 - min(ringDist, 1.0)) * 0.45;
          float outerRim = smoothstep(0.955, 1.0, normR) * 0.9;

          // 선충 바로 아래로 따라다니는 은은한 생체 발광 집광 풀
          float dWorm = length(p - uWormPos.xz);
          float wormGlow = exp(-(dWorm * dWorm) / 3800.0) * 0.42;

          // 은은한 디시 베이스 틴트
          float baseTint = 0.08 * (1.0 - normR * 0.45);
          float grid = max(max(minorLine * 0.18, majorLine * 0.58), ringLine);
          float alpha = (baseTint + grid * uOpacity + outerRim * 0.34 + wormGlow * 0.36);
          gl_FragColor = vec4(uGridColor, clamp(alpha, 0.0, 0.55));
        }
      `,
    });
    const floorMesh = new THREE.Mesh(floorGeo, floorMat);
    floorMesh.position.set(0, floorY, 0);
    floorMesh.renderOrder = -3;
    group.add(floorMesh);

    // 2. 반투명 원통형 Fresnel 유리 챔버 벽 (정면에서는 투명하게, 가장자리 실루엣과 상하 메니스커스만 은은하게 발광)
    const wallGeo = new THREE.CylinderGeometry(R, R, height, 80, 1, true);
    this.chamberWallUniforms = {
      uColor: { value: new THREE.Color("#38bdf8") },
      uOpacity: { value: 0.2 },
    };
    const wallMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      uniforms: this.chamberWallUniforms,
      vertexShader: `
        varying vec3 vNormalView;
        varying vec3 vViewPos;
        varying float vNormY;
        void main() {
          vNormY = (position.y + ${(height * 0.5).toFixed(1)}) / ${height.toFixed(1)};
          vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
          vViewPos = -mvPosition.xyz;
          vNormalView = normalize(normalMatrix * normal);
          gl_Position = projectionMatrix * mvPosition;
        }
      `,
      fragmentShader: `
        uniform vec3 uColor;
        uniform float uOpacity;
        varying vec3 vNormalView;
        varying vec3 vViewPos;
        varying float vNormY;
        void main() {
          vec3 N = normalize(vNormalView);
          vec3 V = normalize(vViewPos);
          float fresnel = pow(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), 2.2);
          float topEdge = smoothstep(0.84, 1.0, vNormY) * 0.45;
          float botEdge = smoothstep(0.16, 0.0, vNormY) * 0.55;
          float alpha = (fresnel * 0.65 + topEdge + botEdge + 0.03) * uOpacity;
          gl_FragColor = vec4(uColor, clamp(alpha, 0.0, 0.28));
        }
      `,
    });
    const wallMesh = new THREE.Mesh(wallGeo, wallMat);
    wallMesh.position.set(0, midY, 0);
    wallMesh.renderOrder = -2;
    group.add(wallMesh);

    // 3. 상단 수면 메니스커스 링 & 하단 베이스 림 링
    this.chamberRimMats = [];
    const createRim = (y: number, tubeR: number, opacity: number) => {
      const rimGeo = new THREE.TorusGeometry(R, tubeR, 10, 96);
      rimGeo.rotateX(Math.PI / 2);
      const rimMat = new THREE.MeshBasicMaterial({
        color: "#38bdf8",
        transparent: true,
        opacity,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      this.chamberRimMats.push(rimMat);
      const rim = new THREE.Mesh(rimGeo, rimMat);
      rim.position.set(0, y, 0);
      return rim;
    };
    group.add(createRim(floorY, 0.55, 0.45));
    group.add(createRim(topY, 0.4, 0.26));

    // 4. 4방위 수직 깊이 눈금 가이드 라인 (공간 입체감 보조)
    const pillarPts: THREE.Vector3[] = [];
    for (let k = 0; k < 8; k++) {
      const ang = (k / 8) * Math.PI * 2;
      const x = Math.cos(ang) * R;
      const z = Math.sin(ang) * R;
      pillarPts.push(new THREE.Vector3(x, floorY, z), new THREE.Vector3(x, topY, z));
    }
    const pillarGeo = new THREE.BufferGeometry().setFromPoints(pillarPts);
    const pillarMat = new THREE.LineBasicMaterial({
      color: "#38bdf8",
      transparent: true,
      opacity: 0.14,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    group.add(new THREE.LineSegments(pillarGeo, pillarMat));

    return group;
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

  /** 선충 몸통 정규화 전후 위치 u ∈ [0, 1]에서의 외피 반경 (체형 쉘과 체내 신경 라우팅이 동일 기준 공유) */
  private wormRadiusAtU(u: number): number {
    const cu = Math.max(0, Math.min(1, u));
    const taperHead = Math.pow(Math.sin(Math.min(1, cu * 4.5) * (Math.PI / 2)), 0.65);
    const taperTail = Math.pow(Math.sin(Math.min(1, (1 - cu) * 3.8) * (Math.PI / 2)), 0.8);
    return Math.max(0.35, 10.5 * taperHead * taperTail);
  }

  /** 인두 전후 위치 rx에서의 이중 구근(전방 corpus/metacorpus + 좁은 isthmus + 후방 terminal bulb) 반경 */
  private pharynxRadiusAtX(rx: number): number {
    const u = Math.max(0, Math.min(1, (rx - this.pharynxStartX) / Math.max(1e-4, this.pharynxLen)));
    const bulb1 = 2.1 * Math.exp(-Math.pow((u - 0.28) / 0.19, 2));
    const bulb2 = 2.2 * Math.exp(-Math.pow((u - 0.78) / 0.15, 2));
    const tube = 1.05 * Math.pow(Math.sin(u * Math.PI), 0.55);
    return Math.max(0.25, tube + bulb1 + bulb2);
  }

  /** 선충의 실제 전후/반경 비율을 반영한 반투명 Fresnel 큐티클 외피 + 인두 + 등/배 신경삭 + 해부학 라벨 */
  private buildWormBodyContour(): THREE.Group {
    const group = new THREE.Group();

    // 실제 뉴런 및 인두 뉴런 좌표 X 범위(전후축) 계산
    let minX = Infinity;
    let maxX = -Infinity;
    let phMinX = Infinity;
    let phMaxX = -Infinity;
    for (const idx of this.neuronIndices) {
      const p = this.nodePositions[idx];
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (this.dataset.nodes[idx].system === "pharyngeal") {
        if (p.x < phMinX) phMinX = p.x;
        if (p.x > phMaxX) phMaxX = p.x;
      }
    }

    const headX = minX - 8;
    const tailX = maxX + 10;
    this.bodyMinX = headX;
    this.bodyMaxX = tailX;
    const length = tailX - headX;

    // 양 끝(입/꼬리)이 가늘어지는 고해상도 방추형 프로파일(LatheGeometry)
    const lathePts: THREE.Vector2[] = [];
    const segments = 64;
    for (let i = 0; i <= segments; i++) {
      const u = i / segments;
      const yPos = headX + u * length;
      lathePts.push(new THREE.Vector2(this.wormRadiusAtU(u), yPos));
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

    // 3) 인두(Pharynx) 이중 구근 해부학 실루엣 — 실제 20개 인두 뉴런의 전후 구간에 중심축(Y=0, Z=0) 정합
    const phStart = Number.isFinite(phMinX) ? phMinX - 3.2 : minX - 3.2;
    const phEnd = Number.isFinite(phMaxX) ? phMaxX + 3.4 : phStart + 21;
    const phLen = Math.max(12, phEnd - phStart);
    this.pharynxStartX = phStart;
    this.pharynxLen = phLen;
    const phPts: THREE.Vector2[] = [];
    for (let i = 0; i <= 40; i++) {
      const u = i / 40;
      const yPos = phStart + u * phLen;
      phPts.push(new THREE.Vector2(this.pharynxRadiusAtX(yPos), yPos));
    }
    const phGeo = new THREE.LatheGeometry(phPts, 28);
    phGeo.rotateZ(-Math.PI / 2);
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
      const r = this.wormRadiusAtU(u) * 0.86;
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

    // 5) 신경환(Nerve Ring) 발광 토러스 — 인두 협부(isthmus) 외곽을 감싸며 큐티클 내부에 수납
    const ringGeo = new THREE.TorusGeometry(4.6, 0.12, 14, 64);
    ringGeo.rotateY(Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({
      color: "#f59e0b",
      transparent: true,
      opacity: 0.32,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const ringMesh = new THREE.Mesh(ringGeo, ringMat);
    this.nerveRingRestX = phStart + phLen * 0.54;
    this.nerveRingRestY = 0;
    ringMesh.position.set(this.nerveRingRestX, this.nerveRingRestY, 0);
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
      { key: "anterior", text: "ANTERIOR", sub: defaultLabels.anteriorSub, color: "#38bdf8", x: headX + 4, y: 14.5 },
      { key: "nerveRing", text: "NERVE RING", sub: defaultLabels.nerveRingSub, color: "#f59e0b", x: this.nerveRingRestX, y: -14.0 },
      { key: "posterior", text: "POSTERIOR", sub: defaultLabels.posteriorSub, color: "#10b981", x: tailX - 8, y: 13.5 },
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

    // 초기 척추 프레임(직선 휴식 상태) 초기화
    this.resetSpineToRest();

    return group;
  }

  /** 척추 49개 샘플을 휴식 직선 자세로 초기화 */
  private resetSpineToRest(): void {
    const n = this.spineSamples;
    const len = this.bodyMaxX - this.bodyMinX;
    for (let s = 0; s < n; s++) {
      const x = this.bodyMinX + (s / (n - 1)) * len;
      this.spinePos[s].set(x, 0, 0);
      this.spineT[s].set(1, 0, 0);
      this.spineN[s].set(0, 1, 0);
      this.spineB[s].set(0, 0, 1);
    }
  }

  /** 지령 뉴런 그룹의 평균 활성도 조회 */
  private meanGroupActivity(indices: number[]): number {
    if (indices.length === 0) return 0;
    let sum = 0;
    for (let i = 0; i < indices.length; i++) {
      sum += this.simulator.activity[indices[i]];
    }
    return sum / indices.length;
  }

  /** 시뮬레이터의 24-체절 근육 곡률을 u ∈ [0, 1]에서 선형 보간 */
  private sampleSimCurvature(u: number): number {
    const f = Math.max(0, Math.min(1, u)) * 23;
    const i0 = Math.min(23, Math.floor(f));
    const i1 = Math.min(23, i0 + 1);
    const t = f - i0;
    return this.simulator.segmentCurvature[i0] * (1 - t) + this.simulator.segmentCurvature[i1] * t;
  }

  /** 로컬 휴식 좌표 (rx, ry, rz)를 살아 움직이는 3D 척추 프레임의 월드 좌표로 매핑 */
  private mapRestToWorld(rx: number, ry: number, rz: number, out: THREE.Vector3): THREE.Vector3 {
    const len = Math.max(1, this.bodyMaxX - this.bodyMinX);
    const u = Math.max(0, Math.min(1, (rx - this.bodyMinX) / len));
    const f = u * (this.spineSamples - 1);
    const i0 = Math.min(this.spineSamples - 1, Math.floor(f));
    const i1 = Math.min(this.spineSamples - 1, i0 + 1);
    const t = f - i0;

    const p0 = this.spinePos[i0];
    const p1 = this.spinePos[i1];
    const n0 = this.spineN[i0];
    const n1 = this.spineN[i1];
    const b0 = this.spineB[i0];
    const b1 = this.spineB[i1];

    const px = p0.x + (p1.x - p0.x) * t;
    const py = p0.y + (p1.y - p0.y) * t;
    const pz = p0.z + (p1.z - p0.z) * t;

    const nx = n0.x + (n1.x - n0.x) * t;
    const ny = n0.y + (n1.y - n0.y) * t;
    const nz = n0.z + (n1.z - n0.z) * t;

    const bx = b0.x + (b1.x - b0.x) * t;
    const by = b0.y + (b1.y - b0.y) * t;
    const bz = b0.z + (b1.z - b0.z) * t;

    return out.set(
      px + ry * nx + rz * bx,
      py + ry * ny + rz * by,
      pz + ry * nz + rz * bz
    );
  }

  /** 전후 좌표 x에 대한 국소 척추 직교 기저 (T, N, B) 및 중심점 샘플링 */
  private sampleSpineBasis(
    rx: number,
    outPos: THREE.Vector3,
    outT: THREE.Vector3,
    outN: THREE.Vector3,
    outB: THREE.Vector3
  ): void {
    const len = Math.max(1, this.bodyMaxX - this.bodyMinX);
    const u = Math.max(0, Math.min(1, (rx - this.bodyMinX) / len));
    const f = u * (this.spineSamples - 1);
    const i0 = Math.min(this.spineSamples - 1, Math.floor(f));
    const i1 = Math.min(this.spineSamples - 1, i0 + 1);
    const t = f - i0;

    outPos.lerpVectors(this.spinePos[i0], this.spinePos[i1], t);
    outT.lerpVectors(this.spineT[i0], this.spineT[i1], t).normalize();
    outN.lerpVectors(this.spineN[i0], this.spineN[i1], t).normalize();
    outB.lerpVectors(this.spineB[i0], this.spineB[i1], t).normalize();
  }

  /**
   * 커넥톰 지령 뉴런(AVB/PVC/AVA/AVD/AIY/AIB) 발화와 CPG 사인파를 결합해
   * 실제 살아있는 예쁜 꼬마선충의 3D 자유 유영(전진·후진 회피·오메가 회전·탐색) 및 척추 굴곡을 갱신
   */
  private updateLivingLocomotion(dtSec: number): boolean {
    const undulate = this.visibility.enableUndulation;
    const roam = this.visibility.freeRoam;

    if (!undulate && !roam) {
      this.locomotionState = "stationary";
      // 원점 직선 자세로 부드럽게 복귀
      const settle = Math.min(1, dtSec * 5.0);
      this.prevWormPos.copy(this.wormPos);
      this.wormPos.lerp(this.tempVecA.set(0, 0, 0), settle);
      this.wormYaw *= 1 - settle;
      this.wormPitch *= 1 - settle;
      this.wormRoll *= 1 - settle;
      this.wormEuler.set(this.wormRoll, this.wormYaw, -this.wormPitch, "YXZ");
      this.wormQuat.setFromEuler(this.wormEuler);
      this.swimTrailLine.visible = false;

      if (this.wormPos.lengthSq() < 0.01 && Math.abs(this.wormYaw) < 0.005) {
        this.wormPos.set(0, 0, 0);
        this.wormYaw = 0;
        this.wormPitch = 0;
        this.wormRoll = 0;
        this.wormQuat.identity();
        this.wormLight.position.set(0, 36, 0);
        this.stageUniforms.uWormPos.value.set(0, 0, 0);
        this.resetSpineToRest();
        return false;
      }
      this.wormLight.position.set(this.wormPos.x, this.wormPos.y + 36, this.wormPos.z);
      this.stageUniforms.uWormPos.value.copy(this.wormPos);
      this.resetSpineToRest();
      for (let s = 0; s < this.spineSamples; s++) {
        this.spinePos[s].applyQuaternion(this.wormQuat).add(this.wormPos);
        this.spineT[s].applyQuaternion(this.wormQuat);
        this.spineN[s].applyQuaternion(this.wormQuat);
        this.spineB[s].applyQuaternion(this.wormQuat);
      }
      return true;
    }

    const simActive = this.simulator.running;
    const stepDt = simActive ? dtSec : 0;

    // 1. 커넥톰 지령 뉴런 및 체벽 근육 에너지 판독
    const fwdDrive = this.meanGroupActivity(this.fwdNeuronIndices);
    const revDrive = this.meanGroupActivity(this.revNeuronIndices);
    const leftAct = this.meanGroupActivity(this.leftSteerIndices);
    const rightAct = this.meanGroupActivity(this.rightSteerIndices);
    const chemoAct = this.meanGroupActivity(this.chemoNeuronIndices);

    let muscleEnergy = 0;
    for (let s = 0; s < 24; s++) {
      muscleEnergy += this.simulator.dorsalMuscleWave[s] + this.simulator.ventralMuscleWave[s];
    }
    muscleEnergy /= 48;

    // 2. 행동 상태 머신 (Forward / Reversal / Omega Turn / Foraging)
    this.behaviorTimer += stepDt;
    if (this.reversalCooldown > 0) this.reversalCooldown = Math.max(0, this.reversalCooldown - stepDt);

    if (simActive) {
      if (this.locomotionState === "reversal") {
        // 1.35초 후진 회피 후 오메가 회전(Omega Turn)으로 방향 전환
        if (this.behaviorTimer > 1.35 || (this.behaviorTimer > 0.65 && revDrive < 0.1)) {
          this.locomotionState = "omega";
          this.behaviorTimer = 0;
          this.omegaDirection = rightAct >= leftAct ? (Math.random() < 0.7 ? 1 : -1) : -1;
        }
      } else if (this.locomotionState === "omega") {
        // 1.55초 오메가 턴 수행 후 새로운 방향으로 전진 도피
        if (this.behaviorTimer > 1.55) {
          this.locomotionState = "forward";
          this.behaviorTimer = 0;
          this.reversalCooldown = 3.2;
        }
      } else {
        // 전방 촉각/유해 자극으로 AVA/AVD 후진 지령이 우세하면 즉각 후진 회피 점화
        if (this.reversalCooldown <= 0 && revDrive > fwdDrive + 0.12 && revDrive > 0.16) {
          this.locomotionState = "reversal";
          this.behaviorTimer = 0;
        } else if (chemoAct > 0.18 && fwdDrive < 0.25) {
          this.locomotionState = "foraging";
        } else {
          this.locomotionState = "forward";
        }
      }
    }

    // 3. 진행 방향, 유영 속도, CPG 파동 주파수 및 조향률 계산
    const t = this.elapsedTime + this.wanderSeed;
    const wanderYaw =
      0.34 * Math.sin(t * 0.29) + 0.22 * Math.sin(t * 0.67 + 1.4) + (rightAct - leftAct) * 1.1;
    const wanderPitch = 0.2 * Math.sin(t * 0.41 + 0.7) + 0.11 * Math.cos(t * 0.83);

    let waveDir = 1.0; // +1: 머리->꼬리 (전진), -1: 꼬리->머리 (후진)
    let waveFreq = 0.78 + fwdDrive * 0.45 + muscleEnergy * 0.35; // Hz
    let waveAmp = 0.44 + Math.min(0.24, fwdDrive * 0.22 + muscleEnergy * 0.2);
    let targetSpeed = 18.0 + fwdDrive * 20.0 + muscleEnergy * 12.0;
    let targetTurnRate = wanderYaw;
    let targetPitchRate = wanderPitch;

    if (this.locomotionState === "reversal") {
      waveDir = -1.0;
      waveFreq = 1.05 + revDrive * 0.4;
      waveAmp = 0.56;
      targetSpeed = -(15.5 + revDrive * 14.0);
      targetTurnRate = wanderYaw * 0.35;
      targetPitchRate = -0.1 * this.wormPitch;
    } else if (this.locomotionState === "omega") {
      waveDir = 1.0;
      waveFreq = 0.92;
      waveAmp = 0.62;
      targetSpeed = 10.5;
      targetTurnRate = this.omegaDirection * 1.45;
      targetPitchRate = 0.14 * Math.sin(t * 0.9);
    } else if (this.locomotionState === "foraging") {
      waveDir = 1.0;
      waveFreq = 0.66 + chemoAct * 0.3;
      waveAmp = 0.48;
      targetSpeed = 13.5 + chemoAct * 9.0;
      targetTurnRate = wanderYaw * 1.45;
      targetPitchRate = wanderPitch * 1.25;
    }

    // 4. 밀폐형 원통 바이오 챔버 내부 제한 유영 (머리·꼬리 포함 전신이 절대 유리벽 밖으로 나가지 않도록 제어)
    this.prevWormPos.copy(this.wormPos);
    if (roam) {
      const halfBody = (this.bodyMaxX - this.bodyMinX) * 0.5; // ~70
      const maxCenterR = Math.max(45, this.chamberRadius - halfBody - 6); // ~99 (전신 175 이내 보장)
      const softStartR = maxCenterR * 0.58; // 부드러운 선회 시작 반경

      // 실제 머리 끝과 중심의 수평 거리를 함께 고려해 벽 접근 시 자연스럽게 내측 선회
      const headPt = this.spinePos[0];
      const headR = Math.hypot(headPt.x, headPt.z);
      const centerR = Math.hypot(this.wormPos.x, this.wormPos.z);
      const effR = Math.max(centerR, headR - halfBody * 0.88);

      if (effR > softStartR) {
        // 전방 벡터 fwd=(-cos(yaw), sin(yaw))의 +yaw 접선은 (+sin(yaw), +cos(yaw)) = (fwdZ, -fwdX)
        const fwdX = -Math.cos(this.wormYaw);
        const fwdZ = Math.sin(this.wormYaw);
        const toX = -this.wormPos.x;
        const toZ = -this.wormPos.z;
        const diff = Math.atan2(fwdZ * toX - fwdX * toZ, fwdX * toX + fwdZ * toZ);
        const tBound = Math.min(1.6, (effR - softStartR) / Math.max(12, maxCenterR - softStartR));
        const steerSign = targetSpeed >= 0 ? 1 : -0.35;
        targetTurnRate =
          targetTurnRate * Math.max(0.1, 1 - tBound * 0.72) +
          Math.sign(diff || 1) * Math.min(2.1, Math.abs(diff) * 1.8) * (0.65 + tBound) * steerSign;
      }

      // 챔버 수직 고도 소프트 경계 (바닥 -28, 수면 +56 -> 중심 안전 범위 y ∈ [-10, +38])
      const minY = this.chamberFloorY + 18;
      const maxY = this.chamberTopY - 18;
      if (this.wormPos.y < minY + 5) {
        targetPitchRate += (minY + 5 - this.wormPos.y) * 0.22;
      } else if (this.wormPos.y > maxY - 5) {
        targetPitchRate -= (this.wormPos.y - (maxY - 5)) * 0.22;
      }

      const smoothAlpha = Math.min(1, stepDt * 3.4);
      this.smoothedTurnRate += (targetTurnRate - this.smoothedTurnRate) * smoothAlpha;
      this.smoothedPitchRate += (targetPitchRate - this.smoothedPitchRate) * smoothAlpha;
      this.currentSpeed += (targetSpeed - this.currentSpeed) * Math.min(1, stepDt * 4.0);

      // 오일러 각 갱신 (자연스러운 3D 유영 + 선회 시 미세한 바디 뱅킹 롤)
      this.wormYaw += this.smoothedTurnRate * stepDt;
      this.wormPitch = Math.max(
        -0.38,
        Math.min(0.38, this.wormPitch + this.smoothedPitchRate * stepDt - this.wormPitch * 0.5 * stepDt)
      );
      const targetRoll = Math.max(-0.34, Math.min(0.34, -this.smoothedTurnRate * 0.22));
      this.wormRoll += (targetRoll - this.wormRoll) * Math.min(1, stepDt * 3.5);

      this.wormEuler.set(this.wormRoll, this.wormYaw, -this.wormPitch, "YXZ");
      this.wormQuat.setFromEuler(this.wormEuler);

      // 전방 추진 벡터 (-1, 0, 0)를 현재 3D 방향으로 회전시켜 공간 이동
      const fwd = this.tempVecA.set(-1, 0, 0).applyQuaternion(this.wormQuat);
      this.wormPos.addScaledVector(fwd, this.currentSpeed * stepDt);

      // 하드 챔버 경계 투영 (어떠한 경우에도 유리벽·바닥·천장을 절대 이탈하지 않음)
      const nextR = Math.hypot(this.wormPos.x, this.wormPos.z);
      if (nextR > maxCenterR) {
        const pull = maxCenterR / nextR;
        this.wormPos.x *= pull;
        this.wormPos.z *= pull;
      }
      this.wormPos.y = Math.max(minY, Math.min(maxY, this.wormPos.y));
    } else {
      // 자유 유영 OFF(제자리 관찰 모드): 원점 정자세로 부드럽게 수렴시키며 제자리 유영 파동만 유지
      const ease = Math.min(1, dtSec * 4.5);
      this.wormPos.lerp(this.tempVecA.set(0, 8, 0), ease);
      this.wormYaw *= 1 - ease;
      this.wormPitch *= 1 - ease;
      this.wormRoll *= 1 - ease;
      this.smoothedTurnRate *= 1 - ease;
      this.wormEuler.set(this.wormRoll, this.wormYaw, -this.wormPitch, "YXZ");
      this.wormQuat.setFromEuler(this.wormEuler);
    }

    // 선충 추적 조명 & 바닥 집광 풀 동기화 (챔버 내 어디로 이동해도 선명한 조명 유지)
    this.wormLight.position.set(this.wormPos.x, this.wormPos.y + 36, this.wormPos.z);
    this.stageUniforms.uWormPos.value.copy(this.wormPos);

    // 5. 진행 파동 위상 적분
    if (undulate && simActive) {
      this.wavePhase += waveDir * waveFreq * Math.PI * 2 * stepDt;
    }

    // 6. 49-샘플 호길이 보존 3D 유연 척추 적분 (S자 추진 파동 + 시뮬레이터 근육 곡률 + 선회/오메가 굽힘 + 머리 탐색 스윕)
    const n = this.spineSamples;
    const mid = (n - 1) >> 1;
    const bodyLen = this.bodyMaxX - this.bodyMinX;
    const ds = bodyLen / (n - 1);
    const kWave = Math.PI * 2 * 1.18; // 몸통 전체에 ~1.18 파장 (실제 C. elegans 수영 S-곡선 비율)
    const turnBendGain = this.locomotionState === "omega" ? 1.55 : 0.72;

    const evalLocalCurvatures = (sIdx: number): { dDV: number; dLR: number } => {
      const u = sIdx / (n - 1); // 0=머리, 1=꼬리
      // 머리~꼬리 진폭 포락선 (머리가 민첩하게 선도하고 꼬리가 부드럽게 채찍질)
      const env = 0.82 + 0.34 * Math.sin(u * Math.PI) + 0.14 * Math.exp(-u * 4.0);
      const cpgDV = undulate ? Math.sin(u * kWave - this.wavePhase) * waveAmp * env : 0;
      const neuralDV = undulate ? this.sampleSimCurvature(u) * 0.95 : 0;

      // 선회/오메가 턴 시 앞몸통이 안쪽으로 크게 휘고, 머리 끝은 미세하게 좌우 탐색(head-casting)
      const headWeight = 1.15 - u * 0.65;
      const steerLR = roam ? this.smoothedTurnRate * 0.52 * turnBendGain * headWeight : 0;
      const headCastLR =
        undulate ? Math.exp(-u * 4.5) * Math.sin(this.elapsedTime * 2.3 + 0.5) * 0.24 : 0;

      // 호길이 스텝당 회전 각도 (라디안)
      const radPerUnit = 2.65 / (n - 1);
      return {
        dDV: (cpgDV + neuralDV) * radPerUnit,
        dLR: (steerLR + headCastLR) * radPerUnit,
      };
    };

    const rotateFrame = (
      T: THREE.Vector3,
      N: THREE.Vector3,
      B: THREE.Vector3,
      dDV: number,
      dLR: number
    ) => {
      // 등-배 굽힘: B축 주위로 (T, N) 회전
      if (dDV !== 0) {
        const c = Math.cos(dDV);
        const s = Math.sin(dDV);
        const tx = T.x * c + N.x * s;
        const ty = T.y * c + N.y * s;
        const tz = T.z * c + N.z * s;
        const nx = -T.x * s + N.x * c;
        const ny = -T.y * s + N.y * c;
        const nz = -T.z * s + N.z * c;
        T.set(tx, ty, tz);
        N.set(nx, ny, nz);
      }
      // 좌-우 선회 굽힘: N축 주위로 (T, B) 회전
      if (dLR !== 0) {
        const c = Math.cos(dLR);
        const s = Math.sin(dLR);
        const tx = T.x * c + B.x * s;
        const ty = T.y * c + B.y * s;
        const tz = T.z * c + B.z * s;
        const bx = -T.x * s + B.x * c;
        const by = -T.y * s + B.y * c;
        const bz = -T.z * s + B.z * c;
        T.set(tx, ty, tz);
        B.set(bx, by, bz);
      }
      // 정규직교 재보정 (수치 오차 누적 방지)
      T.normalize();
      B.crossVectors(T, N).normalize();
      N.crossVectors(B, T).normalize();
    };

    // 중앙(mid)에서 양방향 적분
    this.localSpinePos[mid].set(0, 0, 0);
    this.localSpineT[mid].set(1, 0, 0);
    this.localSpineN[mid].set(0, 1, 0);
    this.localSpineB[mid].set(0, 0, 1);

    // 중앙 -> 꼬리 (+X 방향)
    for (let s = mid + 1; s < n; s++) {
      const T = this.localSpineT[s].copy(this.localSpineT[s - 1]);
      const N = this.localSpineN[s].copy(this.localSpineN[s - 1]);
      const B = this.localSpineB[s].copy(this.localSpineB[s - 1]);
      const { dDV, dLR } = evalLocalCurvatures(s);
      rotateFrame(T, N, B, dDV, dLR);
      this.localSpinePos[s].copy(this.localSpinePos[s - 1]).addScaledVector(T, ds);
    }

    // 중앙 -> 머리 (-X 방향)
    for (let s = mid - 1; s >= 0; s--) {
      const T = this.localSpineT[s].copy(this.localSpineT[s + 1]);
      const N = this.localSpineN[s].copy(this.localSpineN[s + 1]);
      const B = this.localSpineB[s].copy(this.localSpineB[s + 1]);
      const { dDV, dLR } = evalLocalCurvatures(s);
      rotateFrame(T, N, B, -dDV, -dLR);
      this.localSpinePos[s].copy(this.localSpinePos[s + 1]).addScaledVector(T, -ds);
    }

    // 로컬 중심점 편차를 제거해 질량 중심이 wormPos와 일치하도록 정렬 후 월드 좌표로 변환
    const centroid = this.tempVecB.set(0, 0, 0);
    for (let s = 0; s < n; s++) {
      centroid.add(this.localSpinePos[s]);
    }
    centroid.multiplyScalar(1 / n);

    for (let s = 0; s < n; s++) {
      this.spinePos[s]
        .copy(this.localSpinePos[s])
        .sub(centroid)
        .applyQuaternion(this.wormQuat)
        .add(this.wormPos);
      this.spineT[s].copy(this.localSpineT[s]).applyQuaternion(this.wormQuat).normalize();
      this.spineN[s].copy(this.localSpineN[s]).applyQuaternion(this.wormQuat).normalize();
      this.spineB[s].copy(this.localSpineB[s]).applyQuaternion(this.wormQuat).normalize();
    }

    // 7. 카메라 추적(Follow Worm) — 사용자의 궤도 회전/줌을 유지한 채 선충의 이동량만 부드럽게 반영
    if (roam && this.visibility.followWorm && !this.cameraLerpTargetPos) {
      const delta = this.tempVecC.subVectors(this.wormPos, this.prevWormPos);
      this.controls.target.add(delta);
      this.camera.position.add(delta);
    }

    // 8. 생체 발광 유영 항적(Wake Trail) 갱신
    this.updateSwimTrail(stepDt, roam);

    return true;
  }

  /** 선충 꼬리 뒤로 은은하게 남는 생체 발광 유영 항적 기록 */
  private updateSwimTrail(dtSec: number, active: boolean): void {
    this.swimTrailLine.visible = active && this.visibility.showBody;
    if (!active) {
      if (this.trailHistory.length > 0) {
        this.trailHistory.length = 0;
        this.trailGeo.setDrawRange(0, 0);
      }
      return;
    }

    this.trailSampleAccum += dtSec;
    if (this.trailSampleAccum >= 0.045) {
      this.trailSampleAccum = 0;
      const tailPt = this.spinePos[this.spineSamples - 1].clone();
      this.trailHistory.push(tailPt);
      if (this.trailHistory.length > this.trailMaxPoints) {
        this.trailHistory.shift();
      }
    }

    const count = this.trailHistory.length;
    if (count < 2) {
      this.trailGeo.setDrawRange(0, 0);
      return;
    }

    const posArr = this.trailPosAttr.array as Float32Array;
    const colArr = this.trailColAttr.array as Float32Array;

    // 상태별 항적 색감 (전진: 시안, 후진: 로즈, 오메가: 앰버 골드, 탐색: 바이올렛)
    let cr = 0.22;
    let cg = 0.85;
    let cb = 1.15;
    if (this.locomotionState === "reversal") {
      cr = 1.15;
      cg = 0.28;
      cb = 0.48;
    } else if (this.locomotionState === "omega") {
      cr = 1.15;
      cg = 0.78;
      cb = 0.2;
    } else if (this.locomotionState === "foraging") {
      cr = 0.68;
      cg = 0.52;
      cb = 1.15;
    }

    for (let i = 0; i < count; i++) {
      const p = this.trailHistory[i];
      const u = i / (count - 1); // 0=가장 오래됨, 1=꼬리 직후
      const fade = u * u * 0.75;
      const o = i * 3;
      posArr[o] = p.x;
      posArr[o + 1] = p.y;
      posArr[o + 2] = p.z;
      colArr[o] = cr * fade;
      colArr[o + 1] = cg * fade;
      colArr[o + 2] = cb * fade;
    }

    this.trailGeo.setDrawRange(0, count);
    this.trailPosAttr.needsUpdate = true;
    this.trailColAttr.needsUpdate = true;
  }

  /**
   * 휴지 해부학 공간(rest space)에서 시냅스 축삭 위의 점 t ∈ [0, 1]을 샘플링.
   * 모든 내부 정점(0 < t < 1)은 해당 전후 위치 u의 큐티클 반경(wormRadiusAtU * 0.84) 안쪽으로
   * 엄격히 클램핑되어, 선충이 S자·오메가 턴으로 크게 휘어도 연결선이 절대 몸 밖을 뚫고 나오지 않음.
   * (bpS ↔ bpD, t ↔ 1 - t 대칭을 유지해 전기 시냅스 양방향 펄스도 정확히 같은 곡선을 따라감)
   */
  private sampleRestEdgePoint(
    bpS: THREE.Vector3,
    bpD: THREE.Vector3,
    edgeIdx: number,
    t: number,
    curved: boolean,
    out: THREE.Vector3
  ): THREE.Vector3 {
    if (t <= 0) return out.copy(bpS);
    if (t >= 1) return out.copy(bpD);

    let rx: number;
    let ry: number;
    let rz: number;

    if (curved) {
      const mx = (bpS.x + bpD.x) * 0.5;
      const my = (bpS.y + bpD.y) * 0.5;
      const mz = (bpS.z + bpD.z) * 0.5;
      const dist = bpS.distanceTo(bpD);

      // 황금각(golden angle) 기반 결정론적 단면 분산으로 겹치는 축삭 다발을 체내에서 입체적으로 분리
      const angle = (edgeIdx * 2.3999632) % (Math.PI * 2);
      const jY = Math.cos(angle);
      const jZ = Math.sin(angle);
      const rLen = Math.hypot(my, mz);

      let dirY: number;
      let dirZ: number;
      if (rLen > 0.35) {
        dirY = (my / rLen) * 0.55 + jY * 0.45;
        dirZ = (mz / rLen) * 0.55 + jZ * 0.45;
        const nLen = Math.hypot(dirY, dirZ) || 1;
        dirY /= nLen;
        dirZ /= nLen;
      } else {
        dirY = jY;
        dirZ = jZ;
      }

      const bulge = Math.min(2.6, dist * 0.08);
      const cx = mx;
      const cy = my + dirY * bulge;
      const cz = mz + dirZ * bulge;

      const it = 1 - t;
      const w0 = it * it;
      const w1 = 2 * it * t;
      const w2 = t * t;
      rx = w0 * bpS.x + w1 * cx + w2 * bpD.x;
      ry = w0 * bpS.y + w1 * cy + w2 * bpD.y;
      rz = w0 * bpS.z + w1 * cz + w2 * bpD.z;
    } else {
      rx = bpS.x + (bpD.x - bpS.x) * t;
      ry = bpS.y + (bpD.y - bpS.y) * t;
      rz = bpS.z + (bpD.z - bpS.z) * t;
    }

    // 전후 위치 u에서의 큐티클 내벽(84%) 안쪽으로 엄격히 수납 (+ 인두 내부 시냅스는 인두 벽 86% 내로 라우팅)
    const bodyLen = Math.max(1e-4, this.bodyMaxX - this.bodyMinX);
    const u = (rx - this.bodyMinX) / bodyLen;
    let maxR = this.wormRadiusAtU(u) * 0.84;
    if (this.pharyngealEdgeMask[edgeIdx] === 1) {
      maxR = Math.min(maxR, this.pharynxRadiusAtX(rx) * 0.86);
    }
    const r = Math.hypot(ry, rz);
    if (r > maxR && r > 1e-5) {
      const scale = maxR / r;
      ry *= scale;
      rz *= scale;
    }

    return out.set(rx, ry, rz);
  }

  /** 단일 엣지의 휴지 해부학 공간 폴리라인 샘플 (segs + 1개 정점)을 사전 계산해 캐시 */
  private writeRestEdgeSamples(
    restArr: Float32Array,
    edgeSlot: number,
    edgeIdx: number,
    bpS: THREE.Vector3,
    bpD: THREE.Vector3,
    segs: number,
    curved: boolean
  ): void {
    const ptsPerEdge = segs + 1;
    const base = edgeSlot * ptsPerEdge * 3;
    const tmp = this.tempCtrl;
    for (let s = 0; s <= segs; s++) {
      const t = s / segs;
      this.sampleRestEdgePoint(bpS, bpD, edgeIdx, t, curved, tmp);
      const o = base + s * 3;
      restArr[o] = tmp.x;
      restArr[o + 1] = tmp.y;
      restArr[o + 2] = tmp.z;
    }
  }

  /** 캐시된 휴지 공간 폴리라인을 현재 3D 굴곡 척추(mapRestToWorld)로 사상해 LineSegments 버퍼 갱신 */
  private syncEdgeLayer(
    lines: THREE.LineSegments,
    restPts: Float32Array,
    edgeCount: number,
    segs: number,
    deformed: boolean
  ): void {
    if (edgeCount === 0) return;
    const posAttr = lines.geometry.getAttribute("position") as THREE.BufferAttribute;
    const arr = posAttr.array as Float32Array;
    const ptsPerEdge = segs + 1;
    const tmp = this.tempVecA;

    for (let k = 0; k < edgeCount; k++) {
      const rBase = k * ptsPerEdge * 3;
      const wBase = k * segs * 6;

      let px = restPts[rBase];
      let py = restPts[rBase + 1];
      let pz = restPts[rBase + 2];
      if (deformed) {
        this.mapRestToWorld(px, py, pz, tmp);
        px = tmp.x;
        py = tmp.y;
        pz = tmp.z;
      }

      for (let s = 1; s <= segs; s++) {
        const ro = rBase + s * 3;
        let nx = restPts[ro];
        let ny = restPts[ro + 1];
        let nz = restPts[ro + 2];
        if (deformed) {
          this.mapRestToWorld(nx, ny, nz, tmp);
          nx = tmp.x;
          ny = tmp.y;
          nz = tmp.z;
        }
        const wo = wBase + (s - 1) * 6;
        arr[wo] = px;
        arr[wo + 1] = py;
        arr[wo + 2] = pz;
        arr[wo + 3] = nx;
        arr[wo + 4] = ny;
        arr[wo + 5] = nz;
        px = nx;
        py = ny;
        pz = nz;
      }
    }
    posAttr.needsUpdate = true;
  }

  /** 살아있는 3D 유영 및 굴곡 변위를 노드·체형 윤곽·인두·신경삭·신경환·라벨·체내 시냅스 곡선 전체에 동기화 */
  private applyBodyDeformation(dtSec: number): void {
    const deformed = this.updateLivingLocomotion(dtSec);
    if (!deformed && !this.wasDeformed) return;

    this.wasDeformed = deformed;

    // 1. 모든 302 뉴런 + 95 체벽 근육 월드 좌표 갱신
    for (let i = 0; i < this.basePositions.length; i++) {
      const bp = this.basePositions[i];
      if (deformed) {
        this.mapRestToWorld(bp.x, bp.y, bp.z, this.nodePositions[i]);
      } else {
        this.nodePositions[i].copy(bp);
      }
    }

    // 2. 체형 윤곽(Lathe), 인두, 신경삭, 중심축 버텍스 갱신
    const deformBuffer = (geo: THREE.BufferGeometry, rest: Float32Array) => {
      const attr = geo.getAttribute("position") as THREE.BufferAttribute;
      const arr = attr.array as Float32Array;
      const tmp = this.tempVecA;
      for (let i = 0; i < arr.length; i += 3) {
        if (deformed) {
          this.mapRestToWorld(rest[i], rest[i + 1], rest[i + 2], tmp);
          arr[i] = tmp.x;
          arr[i + 1] = tmp.y;
          arr[i + 2] = tmp.z;
        } else {
          arr[i] = rest[i];
          arr[i + 1] = rest[i + 1];
          arr[i + 2] = rest[i + 2];
        }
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

    // 신경환(Nerve Ring) 위치 + 3D 척추 접선 방향 동기화
    if (deformed) {
      this.mapRestToWorld(this.nerveRingRestX, this.nerveRingRestY, 0, this.nerveRingMesh.position);
      this.sampleSpineBasis(this.nerveRingRestX, this.tempVecA, this.tempVecB, this.tempVecC, this.tempVecD);
      this.tempMat4.makeBasis(this.tempVecB, this.tempVecC, this.tempVecD);
      this.nerveRingMesh.quaternion.setFromRotationMatrix(this.tempMat4);
    } else {
      this.nerveRingMesh.position.set(this.nerveRingRestX, this.nerveRingRestY, 0);
      this.nerveRingMesh.quaternion.identity();
    }

    // 3D 해부학 오리엔테이션 라벨 동기화
    for (const lbl of this.anatomicalLabels) {
      if (deformed) {
        this.mapRestToWorld(lbl.restX, lbl.restY, 0, lbl.sprite.position);
      } else {
        lbl.sprite.position.set(lbl.restX, lbl.restY, 0);
      }
    }

    // 3. 체내 라우팅된 시냅스 축삭 버텍스를 3D 굴곡 척추로 고속 사상 (O(V), 외피 이탈 0%)
    const segs = this.currentEdgeSegments;
    this.syncEdgeLayer(this.chemicalLines, this.chemicalRestPos, this.chemicalEdgeIndices.length, segs, deformed);
    this.syncEdgeLayer(this.electricalLines, this.electricalRestPos, this.electricalEdgeIndices.length, segs, deformed);
    this.syncEdgeLayer(this.nmjLines, this.nmjRestPos, this.nmjEdgeIndices.length, segs, deformed);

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
    const n = this.pathNodeIndices.length;
    const markerPts = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const p = this.nodePositions[this.pathNodeIndices[i]];
      markerPts[i * 3] = p.x;
      markerPts[i * 3 + 1] = p.y;
      markerPts[i * 3 + 2] = p.z;
    }
    this.pathMarkersGeo.setAttribute("position", new THREE.BufferAttribute(markerPts, 3));

    // 각 최단경로 구간도 휴지 해부학 공간에서 체내 클램핑 세분화 후 3D 척추로 사상
    const subSteps = 8;
    const vecs: THREE.Vector3[] = [];
    const bodyLen = Math.max(1e-4, this.bodyMaxX - this.bodyMinX);
    for (let i = 0; i < n - 1; i++) {
      const bpS = this.basePositions[this.pathNodeIndices[i]];
      const bpD = this.basePositions[this.pathNodeIndices[i + 1]];
      const startStep = i === 0 ? 0 : 1;
      for (let s = startStep; s <= subSteps; s++) {
        const t = s / subSteps;
        let rx = bpS.x + (bpD.x - bpS.x) * t;
        let ry = bpS.y + (bpD.y - bpS.y) * t;
        let rz = bpS.z + (bpD.z - bpS.z) * t;
        if (s > 0 && s < subSteps) {
          const u = (rx - this.bodyMinX) / bodyLen;
          const maxR = this.wormRadiusAtU(u) * 0.84;
          const r = Math.hypot(ry, rz);
          if (r > maxR && r > 1e-5) {
            const scale = maxR / r;
            ry *= scale;
            rz *= scale;
          }
        }
        const wp = new THREE.Vector3(rx, ry, rz);
        if (this.wasDeformed) {
          this.mapRestToWorld(rx, ry, rz, wp);
        }
        vecs.push(wp);
      }
    }

    const linePts = new Float32Array(vecs.length * 3);
    for (let i = 0; i < vecs.length; i++) {
      linePts[i * 3] = vecs[i].x;
      linePts[i * 3 + 1] = vecs[i].y;
      linePts[i * 3 + 2] = vecs[i].z;
    }
    this.pathLineGeo.setAttribute("position", new THREE.BufferAttribute(linePts, 3));

    if (this.pathTubeMesh) {
      this.scene.remove(this.pathTubeMesh);
      this.pathTubeMesh.geometry.dispose();
      this.pathTubeMesh = null;
    }
    if (vecs.length >= 2) {
      const curve = new THREE.CatmullRomCurve3(vecs, false, "catmullrom", 0.15);
      const tubularSegments = Math.max(24, (vecs.length - 1) * 2);
      const tubeGeo = new THREE.TubeGeometry(curve, tubularSegments, 0.24, 8, false);
      this.pathTubeMesh = new THREE.Mesh(tubeGeo, this.pathTubeMat);
      this.pathTubeMesh.renderOrder = 9;
      this.scene.add(this.pathTubeMesh);
    }
  }

  /** 시냅스 타입별 체내 라우팅 LineSegments 버퍼 및 휴지 공간 폴리라인 캐시 생성 */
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
    // 직선/곡선 모드 모두 체내 척추 굴곡을 정밀 추적하도록 10분할 폴리라인 유지
    this.currentEdgeSegments = 10;

    const { minWeight, visibleRoles, curvedEdges } = this.visibility;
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
    const createLineLayer = (
      edgeIndices: number[],
      opacity: number
    ): { lines: THREE.LineSegments; restPts: Float32Array } => {
      const restPts = new Float32Array(edgeIndices.length * (segs + 1) * 3);
      for (let k = 0; k < edgeIndices.length; k++) {
        const eIdx = edgeIndices[k];
        const e = this.dataset.edges[eIdx];
        const sIdx = this.simulator.indexById.get(e.source)!;
        const dIdx = this.simulator.indexById.get(e.target)!;
        this.writeRestEdgeSamples(
          restPts,
          k,
          eIdx,
          this.basePositions[sIdx],
          this.basePositions[dIdx],
          segs,
          curvedEdges
        );
      }

      const floatCount = edgeIndices.length * segs * 6;
      const positions = new Float32Array(floatCount);
      const colors = new Float32Array(floatCount);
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
      const lines = new THREE.LineSegments(geo, mat);
      this.syncEdgeLayer(lines, restPts, edgeIndices.length, segs, this.wasDeformed);
      return { lines, restPts };
    };

    const chem = createLineLayer(this.chemicalEdgeIndices, 0.56);
    this.chemicalLines = chem.lines;
    this.chemicalRestPos = chem.restPts;

    const elec = createLineLayer(this.electricalEdgeIndices, 0.52);
    this.electricalLines = elec.lines;
    this.electricalRestPos = elec.restPts;

    const nmj = createLineLayer(this.nmjEdgeIndices, 0.44);
    this.nmjLines = nmj.lines;
    this.nmjRestPos = nmj.restPts;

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
      this.dummy.quaternion.identity();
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

    // 체벽 근육 갱신 (국소 척추 접선 방향에 맞춰 근육 캡슐 자연스럽게 회전)
    this.muscleMesh.visible = this.visibility.showMuscles;
    if (this.visibility.showMuscles) {
      for (let i = 0; i < this.muscleIndices.length; i++) {
        const nodeIdx = this.muscleIndices[i];
        const pos = this.nodePositions[nodeIdx];
        const bp = this.basePositions[nodeIdx];
        const act = this.simulator.activity[nodeIdx];

        this.dummy.position.copy(pos);
        if (this.wasDeformed) {
          this.sampleSpineBasis(bp.x, this.tempVecA, this.tempVecB, this.tempVecC, this.tempVecD);
          this.tempMat4.makeBasis(this.tempVecB, this.tempVecC, this.tempVecD);
          this.dummy.quaternion.setFromRotationMatrix(this.tempMat4);
        } else {
          this.dummy.quaternion.identity();
        }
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
            srcIdx,
            dstIdx,
            isInhibitory: this.simulator.getEffectivePolarity(e) === "inhibitory",
            isElectrical: e.type === "electrical",
          });
          spawned++;
        }
      }
    }

    // 3. 버퍼 기록 (체내 굴곡 축삭을 정확히 따라가는 유성형 3단 트레일 + HDR 발광)
    const steps = this.pulseTrailSteps;
    const curved = this.visibility.curvedEdges;
    let vertIdx = 0;
    for (let i = 0; i < this.pulses.length; i++) {
      const p = this.pulses[i];
      const bpS = this.basePositions[p.srcIdx];
      const bpD = this.basePositions[p.dstIdx];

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

        const restPt = this.sampleRestEdgePoint(bpS, bpD, p.edgeIdx, ts, curved, this.tempCtrl);
        const worldPt = this.wasDeformed
          ? this.mapRestToWorld(restPt.x, restPt.y, restPt.z, this.tempVecA)
          : restPt;

        const o = vertIdx * 3;
        this.pulsePositions[o] = worldPt.x;
        this.pulsePositions[o + 1] = worldPt.y;
        this.pulsePositions[o + 2] = worldPt.z;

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

  /** 해부학적 카메라 프리셋 이동 (자유 유영 중인 선충의 실시간 위치·방향 기준으로 포커스) */
  public setCameraPreset(preset: CameraPreset): void {
    const scale = this.getPortraitDistanceScale();
    const q = this.wormQuat;
    const center = this.wormPos;

    if (preset === "lateral") {
      this.cameraLerpLookAt = center.clone();
      const offset = new THREE.Vector3(0, 26 * scale, 160 * scale).applyQuaternion(q);
      this.cameraLerpTargetPos = center.clone().add(offset);
    } else if (preset === "head") {
      const headPt = this.spinePos[4].clone();
      this.cameraLerpLookAt = headPt;
      const offset = new THREE.Vector3(-8, 12, 42 * Math.min(1.25, scale)).applyQuaternion(q);
      this.cameraLerpTargetPos = headPt.clone().add(offset);
    } else if (preset === "dorsal") {
      this.cameraLerpLookAt = center.clone();
      const offset = new THREE.Vector3(0, 172 * scale, 12).applyQuaternion(q);
      this.cameraLerpTargetPos = center.clone().add(offset);
    } else if (preset === "tail") {
      const tailPt = this.spinePos[this.spineSamples - 5].clone();
      this.cameraLerpLookAt = tailPt;
      const offset = new THREE.Vector3(10, 12, 46 * Math.min(1.25, scale)).applyQuaternion(q);
      this.cameraLerpTargetPos = tailPt.clone().add(offset);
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
      this.chamberWallUniforms.uColor.value.set("#a855f7");
      for (const m of this.chamberRimMats) m.color.set("#c084fc");
      this.wormLight.color.set("#f5d0fe");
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
      this.chamberWallUniforms.uColor.value.set("#94a3b8");
      for (const m of this.chamberRimMats) m.color.set("#bae6fd");
      this.wormLight.color.set("#f0f9ff");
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
    this.chamberWallUniforms.uColor.value.set("#38bdf8");
    for (const m of this.chamberRimMats) m.color.set("#38bdf8");
    this.wormLight.color.set("#e0f2fe");
    this.hemiLight.color.set("#bae6fd");
    this.rimLight.color.set("#818cf8");
    this.bloomPass.strength = 0.55;
    this.renderer.toneMappingExposure = 1.12;
    return 0.55;
  }

  public applyVisibility(): void {
    this.bodyGroup.visible = this.visibility.showBody;
    this.labelGroup.visible = this.visibility.showLabels;
    this.habitatGroup.visible = this.visibility.showBody;
    this.swimTrailLine.visible = this.visibility.freeRoam && this.visibility.showBody;
    this.muscleMesh.visible = this.visibility.showMuscles;
    this.buildEdgeLayers();
    this.updateNodesVisual();
  }

  public renderFrame(dtSec: number): void {
    this.elapsedTime += dtSec;

    // 1. 살아있는 3D 유영 + 척추 굴곡 + 카메라 추적 먼저 갱신
    this.applyBodyDeformation(dtSec);

    // 2. 부드러운 카메라 프리셋 보간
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
    for (const m of this.chamberRimMats) {
      m.dispose();
    }
    this.trailGeo.dispose();
    (this.swimTrailLine.material as THREE.Material).dispose();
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
