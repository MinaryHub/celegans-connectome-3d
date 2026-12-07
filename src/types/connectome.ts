export type NodeKind = "neuron" | "muscle";

export type PrimaryRole =
  | "sensory"
  | "interneuron"
  | "motor"
  | "pharyngeal"
  | "unknown"
  | "muscle";

export type NodePolarity = "excitatory" | "inhibitory" | "target";

export type EdgeType = "chemical" | "electrical" | "nmj";

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface ConnectomeNode {
  id: string;
  kind: NodeKind;
  primaryRole: PrimaryRole;
  roles: string[];
  system: "somatic" | "pharyngeal" | "muscular";
  neurotransmitters: string[];
  receptors: string[];
  polarity: NodePolarity;
  position: Vec3;
  rawPosition: Vec3;
  inDegree: number;
  outDegree: number;
  gapDegree: number;
  nmjDegree: number;
}

export interface ConnectomeEdge {
  source: string;
  target: string;
  type: EdgeType;
  weight: number;
  polarity: "excitatory" | "inhibitory" | "bidirectional";
  simplePolarity: "excitatory" | "inhibitory" | "bidirectional";
  polarityBasis: string;
}

export interface CircuitPreset {
  id: string;
  name: string;
  description: string;
  stimulate: string[];
}

export interface ConnectomeMeta {
  species: string;
  sex: string;
  sources: string[];
  coordinateUnits: string;
  axisMapping: string;
  polarityAssumption: string;
  counts: {
    neurons: number;
    muscles: number;
    chemicalSynapses: number;
    gapJunctions: number;
    nmjSynapses: number;
    totalEdges: number;
    receptorMatchedSynapses: number;
    receptorInhibitorySynapses: number;
    totalChemicalInhibitory: number;
    skippedNonSomaticOrganRows: number;
    maxEdgeWeight: number;
    neuronRoles: Record<string, number>;
  };
}

export interface ConnectomeDataset {
  meta: ConnectomeMeta;
  nodes: ConnectomeNode[];
  edges: ConnectomeEdge[];
  circuits: CircuitPreset[];
}

export interface SimParams {
  chemicalGain: number;
  gapGain: number;
  inhibitionScale: number;
  decayRate: number;
  sustainedStimulus: boolean;
  useReceptorPolarity: boolean;
}
