from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from proteinlab.backend.models import AlgorithmFamily, EntrySource, RunStatus
from proteinlab.engine.contracts import (
    ArtifactKind,
    ExecutionBudget,
    Identifier,
    Metric,
    Objective,
    Parameters,
    Representation,
    RunProgress,
    RunSnapshot,
    Seed,
    Version,
    digest,
    normalize_sequence,
)
from proteinlab.engine.ramachandran import Category, ContourRegion

Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
DraftSequence = Annotated[str, StringConstraints(max_length=16_384)]


def normalize_draft_sequence(sequence: str) -> str:
    """Drafts can be empty while the user enters or clears their sequence."""
    return normalize_sequence(sequence) if sequence.strip() else ""


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EntryCreate(RequestModel):
    title: Title
    sequence: DraftSequence

    @field_validator("sequence")
    @classmethod
    def check_sequence(cls, value: str) -> str:
        normalize_draft_sequence(value)
        return value


class EntryPatch(RequestModel):
    title: Title | None = None
    sequence: DraftSequence | None = None

    @model_validator(mode="after")
    def check_update(self):
        changes = self.model_dump(exclude_unset=True)
        if not changes or any(value is None for value in changes.values()):
            raise ValueError("Supply at least one non-null entry field")
        if self.sequence is not None:
            normalize_draft_sequence(self.sequence)
        return self


class EntryView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    source: EntrySource
    title: str
    original_sequence: str
    sequence: str
    sequence_hash: str
    sequence_length: int
    provenance: Parameters | None
    created_at: datetime
    updated_at: datetime


class AlgorithmVersionView(BaseModel):
    version: Version
    enabled: bool
    available: bool
    specification: Parameters


class AlgorithmView(BaseModel):
    id: Identifier
    name: str
    family: AlgorithmFamily
    available: bool
    versions: list[AlgorithmVersionView]


class RequestedRun(RequestModel):
    algorithm_id: Identifier
    implementation_version: Version | None = None
    parameters: Parameters = Field(default_factory=dict)
    seed: Seed | None = None
    budget: ExecutionBudget | None = None
    representation: Representation | None = None

    @field_validator("parameters")
    @classmethod
    def finite_parameters(cls, value: Parameters) -> Parameters:
        digest(value)
        return value


class SubmitRun(RequestedRun):
    entry_id: UUID
    new_entry: EntryCreate | None = None


class ArtifactView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    run_id: UUID
    kind: ArtifactKind
    format: str
    schema_version: Version
    sha256: str
    size_bytes: int


class ResultView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    representation: Representation
    objective: Objective | None
    metrics: dict[Identifier, Metric]
    created_at: datetime
    artifacts: list[ArtifactView]


class RunView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    entry_id: UUID
    snapshot: RunSnapshot
    requested: RequestedRun
    fingerprint: str
    status: RunStatus
    cancel_requested: bool
    progress: RunProgress | None
    failure_code: str | None
    termination: str | None
    evaluations: int | None
    elapsed_ms: int | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    result: ResultView | None


class SubmissionView(BaseModel):
    run: RunView
    disposition: Literal["created", "shared", "reused"]


class ChemistryAtomView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    name: str
    element: str
    formal_charge: int
    aromatic: bool
    leaving: bool
    stereo: str
    xyz_angstrom: list[float] = Field(min_length=3, max_length=3)


class ChemistryBondView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    atom_1: str
    atom_2: str
    order: str
    aromatic: bool


class ResidueChemistryView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    code: str
    component_id: str
    name: str
    component_type: str
    component_formula: str
    component_charge: int
    component_mass_da: float
    neutral_free_formula: str
    neutral_free_mass_da: float
    repeat_formula: str
    repeat_mass_da: float
    hydropathy: float
    aromatic: bool
    modified_date: str
    ideal_coordinate_source: str
    atoms: list[ChemistryAtomView]
    bonds: list[ChemistryBondView]


class ChemistryCatalogueView(BaseModel):
    chemistry_version: str
    coordinate_unit: Literal["angstrom"] = "angstrom"
    mass_unit: Literal["Da"] = "Da"
    hydropathy_scale: str
    protonation_policy: str
    unavailable_properties: list[str]
    residues: list[ResidueChemistryView]


class PreviewRequest(RequestModel):
    sequence: str = Field(max_length=16384)


class RamachandranView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    category: Category
    contour: float
    region: ContourRegion


class PreviewResidueView(BaseModel):
    index: int
    number: int
    chain_id: str
    code: str
    component_id: str
    phi_deg: float | None
    psi_deg: float | None
    omega_deg: float | None = Field(description="Incoming peptide-bond omega in degrees")
    ramachandran: RamachandranView | None


class GeometryReportView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    bond_count: int
    angle_count: int
    peptide_plane_count: int
    carbonyl_orientation_errors: int
    chiral_centers_checked: int
    opposite_chirality: int
    max_bond_length_error_angstrom: float
    max_bond_angle_error_deg: float
    max_peptide_plane_error_angstrom: float
    valid: bool = Field(
        description="Numerical agreement with fixed builder geometry and Cβ proxies"
    )


class PreviewView(BaseModel):
    sequence: str
    kind: Literal["initial"]
    representation: Literal["backbone"]
    format: Literal["pdb"]
    pdb: str
    residues: list[PreviewResidueView]
    chemistry_version: str
    geometry_version: str
    ramachandran_version: str
    validation: GeometryReportView


class RunAtomView(BaseModel):
    name: str
    element: Literal["N", "C", "O", "S"]
    xyz_angstrom: list[float] = Field(min_length=3, max_length=3)


class RunResidueView(PreviewResidueView):
    atoms: list[RunAtomView]
    exposure_angstrom2: float | None
    hydropathy: float | None


class BackboneContactView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    first_index: int
    second_index: int
    distance_angstrom: float


class BackboneHydrogenBondView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    donor_index: int
    acceptor_index: int
    oxygen_nitrogen_angstrom: float
    oxygen_hydrogen_angstrom: float
    energy_kcal_mol: float


class AnnealingTracePointView(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    stage: Identifier
    step: int = Field(ge=0)
    evaluations: int = Field(ge=0)
    elapsed_ms: int = Field(ge=0)
    temperature: float | None
    current_objective: float
    best_objective: float
    accepted: int = Field(ge=0)
    invalid: int = Field(ge=0)


class GeneticTracePointView(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    stage: Literal["initialization", "generation"]
    generation: int = Field(ge=0)
    evaluations: int = Field(ge=1)
    elapsed_ms: int = Field(ge=0)
    population_size: int = Field(ge=1)
    best_objective: float
    mean_objective: float
    worst_objective: float
    objective_variance: float | None = Field(
        description="Population variance in squared score units"
    )
    diversity_deg: float = Field(
        ge=0, description="Mean pairwise RMS wrapped movable torsion difference"
    )
    offspring: int = Field(ge=0)
    invalid: int = Field(ge=0)
    duplicate_genotypes: int = Field(ge=0)


class ReplicaExchangeTracePointView(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    stage: Literal["initialization", "replica_exchange"]
    sweeps: int = Field(ge=0)
    evaluations: int = Field(ge=1)
    elapsed_ms: int = Field(ge=0)
    best_objective: float
    slot_objectives: list[float]
    slot_walker_ids: list[int]
    local_attempts: list[int]
    local_accepted: list[int]
    local_invalid: list[int]
    exchange_attempts: list[int]
    exchange_accepted: list[int]
    invalid: int = Field(ge=0)


class ReplicaTraversalView(BaseModel):
    walker_id: int = Field(ge=0)
    visited_slots: list[int]
    cold_to_hot: int = Field(ge=0)
    cold_hot_cold: int = Field(ge=0)


StructureStage = Literal["initial", "ga", "remc", "backbone", "reconstructed", "refined"]
HybridSearchStage = Literal["ga", "remc", "sa", "atomic_packing"]


class HybridStageView(BaseModel):
    stage: HybridSearchStage
    allocated_evaluations: int
    evaluations: int
    elapsed_ms: int
    seed: Seed | None
    score_version: str
    initial_objective: Objective | None
    best_objective: Objective | None
    input_model_sha256: str | None
    output_model_sha256: str | None
    termination: str


class HybridTracePointView(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    stage: HybridSearchStage
    stage_step: int
    stage_evaluations: int
    evaluations: int
    elapsed_ms: int
    current_objective: float | None
    best_objective: float | None
    score_version: str
    objective_units: str


class HybridModelView(BaseModel):
    stage: StructureStage
    representation: Literal["backbone", "heavy_atom"]
    pdb: ArtifactView
    mmcif: ArtifactView | None


class AtomicBondView(BaseModel):
    first: int = Field(ge=0)
    second: int = Field(ge=0)
    order: str
    aromatic: bool


class AtomicRotamerView(BaseModel):
    residue_index: int = Field(ge=0)
    name: str
    probability: float
    chi_degrees: list[float]
    center_degrees: list[float]
    deviation_degrees: list[float]
    periodic_residual_degrees: list[float]
    proline_ring_angles_degrees: list[float] | None


class AtomicSiteView(BaseModel):
    residue_index: int
    name: str
    element: str


class AtomicIntersectionView(BaseModel):
    first: AtomicSiteView
    second: AtomicSiteView
    distance_angstrom: float
    covalent_sum_angstrom: float
    penetration_angstrom: float


class AtomicStericAuditView(BaseModel):
    version: str
    pairs_checked: int = Field(ge=0)
    hard_intersection_count: int = Field(ge=0)
    hard_steric_valid: bool
    worst: AtomicIntersectionView | None


class AtomicGeometryAuditView(BaseModel):
    version: str
    atom_count: int
    bond_count: int
    held_backbone_atoms: int
    template_bonds_checked: int
    max_template_bond_error_angstrom: float
    template_angles_checked: int
    max_template_angle_error_degrees: float
    alpha_centers_checked: int
    opposite_alpha_chirality: int
    beta_centers_checked: int
    opposite_beta_chirality: int
    aromatic_rings_checked: int
    max_aromatic_planarity_angstrom: float
    max_aromatic_planarity_change_angstrom: float
    proline_rings_checked: int
    max_proline_closure_error_angstrom: float
    rotamer_observations: list[AtomicRotamerView]
    hard_sterics: AtomicStericAuditView | None = None


class HybridAtomicModelView(BaseModel):
    objective: Objective
    atom_count: int
    overlap_pairs: int
    max_overlap_angstrom: float
    audit: AtomicGeometryAuditView


class HybridAtomicView(BaseModel):
    geometry_version: str
    packing_version: str
    rotamer_version: str
    invalid: int
    closure_rejections: int
    bonds: list[AtomicBondView]
    reconstructed: HybridAtomicModelView
    refined: HybridAtomicModelView


class HybridAnalysisView(BaseModel):
    initial_objective: Objective
    best_objective: Objective
    stages: list[HybridStageView]
    pending_stages: list[HybridSearchStage]
    trace: list[HybridTracePointView]
    models: list[HybridModelView]
    atomic: HybridAtomicView | None
    atomic_unavailable_reason: str | None


class AnalysisSourceView(BaseModel):
    method_version: str
    structure_artifact_id: UUID
    structure_sha256: str
    analysis_sha256: str
    analysis_coordinate_format: Literal["mmcif", "pdb"]
    coordinate_units: Literal["angstrom"] = "angstrom"
    chemistry_version: str
    geometry_version: str
    ramachandran_version: str | None
    hydropathy_scale: str | None
    contact_atom: Literal["CA"] = "CA"
    contact_cutoff_angstrom: float
    min_sequence_separation: int
    score_parameters_sha256: str | None
    unavailable: dict[str, str]


class RunAnalysisView(BaseModel):
    run_id: UUID
    sequence: str
    representation: Literal["backbone", "heavy_atom"]
    model_stage: StructureStage = "backbone"
    format: Literal["pdb"]
    pdb: str
    residues: list[RunResidueView]
    validation: GeometryReportView | None
    trace: list[AnnealingTracePointView] | None
    genetic_trace: list[GeneticTracePointView] | None = None
    replica_exchange_trace: list[ReplicaExchangeTracePointView] | None = None
    replica_temperatures: list[float] | None = Field(
        default=None, description="Fixed ascending slot temperatures in objective units"
    )
    replica_traversals: list[ReplicaTraversalView] | None = None
    hybrid: HybridAnalysisView | None = None
    atomic_bonds: list[AtomicBondView] | None = None
    radius_of_gyration_angstrom: float
    contacts: list[BackboneContactView]
    hydrogen_bonds: list[BackboneHydrogenBondView] | None
    source: AnalysisSourceView


class ErrorDetail(BaseModel):
    code: str
    details: list[str] = Field(default_factory=list)


class Envelope[T](BaseModel):
    success: bool
    message: str
    data: T | None
    error: ErrorDetail | None

    @model_validator(mode="after")
    def validate_outcome(self):
        if self.success != (self.error is None) or (not self.success and self.data is not None):
            raise ValueError("A response must contain either success data or an error")
        return self


class ApiProblem(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        self.status = status
        self.code = code
        self.message = message
