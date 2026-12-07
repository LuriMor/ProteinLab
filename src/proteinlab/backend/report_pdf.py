"""Generate a read-only report from verified saved output and typed analysis."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC
from functools import cache
from io import BytesIO
from json import dumps
from math import isfinite
from pathlib import Path
from xml.sax.saxutils import escape

import reportlab
from reportlab.graphics.shapes import Circle, Drawing, Line, PolyLine, Rect, String
from reportlab.lib.colors import Color, HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from proteinlab.backend.schemas import RunAnalysisView, RunReferenceView, RunView
from proteinlab.engine.casp.solver import CASP_IDS
from proteinlab.engine.contracts import Objective
from proteinlab.engine.native_output import NATIVE_ENGINE_IDS, NATIVE_EVALUATIONS
from proteinlab.engine.reference_structure import MAX_REFERENCE_RESIDUES

INK = HexColor("#162638")
MUTED = HexColor("#42556B")
ACCENT = HexColor("#146B85")
GRID = HexColor("#DAE5EC")
LIGHT = HexColor("#F2F7FA")
PALETTE = (ACCENT, HexColor("#B8532B"), HexColor("#6558A5"), HexColor("#547853"))
PAGE_MARGIN = 45
WIDTH = A4[0] - 2 * PAGE_MARGIN - 12
STAGES = {
    "initial": "Initial backbone",
    "ga": "GA stage",
    "remc": "REMC stage",
    "backbone": "Optimized backbone",
    "reconstructed": "Reconstructed heavy atoms",
    "refined": "Refined heavy atoms",
    "sa": "Simulated annealing",
    "atomic_packing": "Heavy-atom packing",
}
ALGORITHMS = {
    "sa": "Simulated annealing",
    "ga": "Genetic algorithm",
    "remc": "Replica exchange Monte Carlo",
    "hybrid": "Hybrid folding and atomic refinement",
    "casp-classical": "ProteinLab-CASP Classical",
    "casp-hybrid": "ProteinLab-CASP Hybrid",
}
REFERENCE_REASONS = {
    "sequence_limit": f"This sequence exceeds the {MAX_REFERENCE_RESIDUES}-residue reference limit.",
    "classical_run_pending": "The classical run is pending.",
    "classical_run_unavailable": "The classical output is unavailable.",
    "provider_unavailable": "The reference provider reported a retrieval failure.",
    "provider_invalid_result": "The provider output failed identity or structure checks.",
    "artifact_unavailable": "A saved reference source artifact could not be verified.",
    "comparison_unavailable": "Agreement could not be computed for the selected saved stage.",
}
Point = tuple[float, float]
Series = tuple[str, Sequence[Point]]


@cache
def fonts() -> None:
    bundled = Path(reportlab.__file__).parent / "fonts"
    pdfmetrics.registerFont(TTFont("Report Sans", bundled / "Vera.ttf"))
    pdfmetrics.registerFont(TTFont("Report Bold", bundled / "VeraBd.ttf"))


def text_value(value: object) -> str:
    if value is None:
        return "Unavailable"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return format(value, ".6g")
    if isinstance(value, (dict, list)):
        return dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def label(value: str) -> str:
    return value.replace("_", " ").capitalize()


class Report:
    def __init__(self) -> None:
        fonts()
        self.story = []
        self.body = ParagraphStyle(
            "Body", fontName="Report Sans", fontSize=9, leading=13, textColor=INK, splitLongWords=1
        )
        self.caption = ParagraphStyle(
            "Caption", parent=self.body, fontSize=8, leading=11, textColor=MUTED
        )
        self.heading = ParagraphStyle(
            "Heading",
            parent=self.body,
            fontName="Report Bold",
            fontSize=13,
            leading=16,
            textColor=ACCENT,
            spaceBefore=16,
            spaceAfter=6,
            keepWithNext=True,
        )
        self.title = ParagraphStyle(
            "Title", parent=self.heading, fontSize=24, leading=29, textColor=INK, spaceBefore=8
        )
        self.cell = ParagraphStyle("Cell", parent=self.body, fontSize=8, leading=11)
        self.table_heading = ParagraphStyle(
            "Table Header", parent=self.cell, fontName="Report Bold"
        )

    def paragraph(self, value: str, *, style: ParagraphStyle | None = None) -> None:
        self.story.append(Paragraph(escape(value), style or self.body))

    def section(self, title: str) -> None:
        self.paragraph(title, style=self.heading)

    def table(self, headers: Sequence[str], rows: Sequence[Sequence[object]], widths=None) -> None:
        title = [Paragraph(escape(header), self.table_heading) for header in headers]
        data = [[Paragraph(escape(text_value(value)), self.cell) for value in row] for row in rows]
        self.story.append(
            Table(
                [title, *data],
                colWidths=widths or [WIDTH / len(headers)] * len(headers),
                repeatRows=1,
                hAlign="LEFT",
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), GRID),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, LIGHT]),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LINEBELOW", (0, -1), (-1, -1), 0.5, GRID),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ]
                ),
            ),
        )
        self.story.append(Spacer(1, 6))

    def details(self, rows: Sequence[tuple[object, object]]) -> None:
        self.table(("Field", "Saved value"), rows, (158, WIDTH - 158))

    def figure(self, drawing: Drawing, caption: str) -> None:
        self.story.append(
            KeepTogether([drawing, Paragraph(escape(caption), self.caption), Spacer(1, 8)])
        )

    def build(self, title: str, run: RunView) -> bytes:
        output = BytesIO()
        document = SimpleDocTemplate(
            output,
            pagesize=A4,
            leftMargin=PAGE_MARGIN,
            rightMargin=PAGE_MARGIN,
            topMargin=64,
            bottomMargin=48,
            title=title,
            author="ProteinLab",
            subject=f"Saved run {run.id}",
        )

        def page(canvas, doc) -> None:
            page_width, page_height = A4
            canvas.setFont("Report Bold", 9)
            canvas.setFillColor(ACCENT)
            canvas.drawString(PAGE_MARGIN, page_height - 36, "PROTEINLAB / PREDICTION REPORT")
            canvas.setStrokeColor(GRID)
            canvas.line(PAGE_MARGIN, page_height - 45, page_width - PAGE_MARGIN, page_height - 45)
            canvas.setFont("Report Sans", 8)
            canvas.setFillColor(MUTED)
            canvas.drawString(PAGE_MARGIN, 28, f"Run {run.id}")
            canvas.drawRightString(page_width - PAGE_MARGIN, 28, str(doc.page))

        document.build(self.story, onFirstPage=page, onLaterPages=page)
        return output.getvalue()


def axis_text(x: float, y: float, value: str, *, anchor: str = "start") -> String:
    return String(
        x, y, value, fontName="Report Sans", fontSize=7, fillColor=MUTED, textAnchor=anchor
    )


def plot(series: Sequence[Series], x_label: str, y_label: str) -> Drawing:
    height = 175
    left, right, bottom, top = 50, WIDTH - 15, 34, height - 34
    drawing = Drawing(WIDTH, height)
    data = [
        (name, [(x, y) for x, y in points if isfinite(x) and isfinite(y)])
        for name, points in series
    ]
    curves = [(name, points) for name, points in data if points]
    if not curves:
        drawing.add(axis_text(left, bottom + 20, "No recorded samples are available."))
        drawing.height = bottom + 35
        return drawing
    x_values, y_values = zip(*(point for _, points in curves for point in points), strict=True)
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    if x_min == x_max:
        x_min, x_max = x_min - 0.5, x_max + 0.5
    pad = (y_max - y_min or abs(y_max) or 1) * 0.06
    y_min, y_max = y_min - pad, y_max + pad
    for i in range(5):
        fraction = i / 4
        y = bottom + (top - bottom) * fraction
        x = left + (right - left) * fraction
        drawing.add(Line(left, y, right, y, strokeColor=GRID, strokeWidth=0.6))
        drawing.add(
            axis_text(left - 6, y - 2.5, f"{y_min + (y_max - y_min) * fraction:.4g}", anchor="end")
        )
        drawing.add(
            axis_text(x, bottom - 11, f"{x_min + (x_max - x_min) * fraction:.4g}", anchor="middle")
        )

    drawing.add(axis_text(left, top + 9, y_label))
    drawing.add(axis_text((left + right) / 2, 7, x_label, anchor="middle"))
    for index, (name, points) in enumerate(curves):
        color = PALETTE[index % len(PALETTE)]
        coordinates = [
            (
                left + (x - x_min) / (x_max - x_min) * (right - left),
                bottom + (y - y_min) / (y_max - y_min) * (top - bottom),
            )
            for x, y in points
        ]
        if len(coordinates) > 1:
            drawing.add(PolyLine(coordinates, strokeColor=color, strokeWidth=1.1))
        else:
            drawing.add(Circle(*coordinates[0], 2, strokeColor=None, fillColor=color))
        legend_x = left + index * (right - left) / len(curves)
        drawing.add(Line(legend_x, height - 7, legend_x + 9, height - 7, strokeColor=color))
        drawing.add(axis_text(legend_x + 13, height - 10, name))
    return drawing


def coordinate_figures(report: Report, analysis: RunAnalysisView) -> None:
    carbons = [
        next(atom.xyz_angstrom for atom in site.atoms if atom.name == "CA")
        for site in analysis.residues
    ]
    drawing = Drawing(WIDTH, 135)
    span = (
        max(
            max(point[axis] for point in carbons) - min(point[axis] for point in carbons)
            for axis in range(3)
        )
        or 1
    )
    side = 112
    for index, axis in enumerate((1, 2)):
        center_x = WIDTH * (index * 0.5 + 0.25)
        panel_left = center_x - side / 2
        drawing.add(Rect(panel_left, 15, side, side, fillColor=LIGHT, strokeColor=GRID))
        minimum_x = min(point[0] for point in carbons)
        minimum_y = min(point[axis] for point in carbons)
        coords = [
            (
                panel_left + 8 + 96 * (point[0] - minimum_x) / span,
                23 + 96 * (point[axis] - minimum_y) / span,
            )
            for point in carbons
        ]
        if len(coords) > 1:
            drawing.add(PolyLine(coords, strokeColor=ACCENT, strokeWidth=1))
        for x, y in coords:
            drawing.add(Circle(x, y, 1.25, fillColor=ACCENT, strokeColor=None))
        drawing.add(axis_text(center_x, 3, ("X / Y", "X / Z")[index], anchor="middle"))
    report.figure(
        drawing,
        f"C-alpha coordinate projections from the verified saved PDB. Both panels share a {span:.2f} Å data span.",
    )


def contact_figure(report: Report, analysis: RunAnalysisView) -> None:
    size = 145
    x0, y0 = (WIDTH - size) / 2, 20
    n = len(analysis.residues)
    drawing = Drawing(WIDTH, size + 26)
    drawing.add(Rect(x0, y0, size, size, fillColor=LIGHT, strokeColor=GRID))
    cell = size / n
    for pair in analysis.contacts:
        for i, j in ((pair.first_index, pair.second_index), (pair.second_index, pair.first_index)):
            drawing.add(
                Rect(x0 + i * cell, y0 + j * cell, cell, cell, fillColor=ACCENT, strokeColor=None)
            )
    drawing.add(axis_text(x0, 7, "1"))
    drawing.add(axis_text(x0 + size, 7, str(n), anchor="end"))
    source = analysis.source
    report.figure(
        drawing,
        f"C-alpha contact map. {len(analysis.contacts)} unique pairs within {source.contact_cutoff_angstrom:g} Å with minimum sequence separation {source.min_sequence_separation}.",
    )


def inputs(report: Report, run: RunView) -> None:
    snapshot = run.snapshot
    request = run.requested
    native = snapshot.algorithm_id in NATIVE_ENGINE_IDS
    evaluation_metric = run.result.metrics.get(NATIVE_EVALUATIONS) if native else None
    if native:
        requested_wall_limit = request.budget.max_wall_ms if request.budget else "Catalogue default"
        budget_rows = [("Requested wall limit (ms)", requested_wall_limit)]
    else:
        requested_budget = request.budget.model_dump() if request.budget else "Catalogue default"
        budget_rows = [
            ("Requested budget", requested_budget),
            ("Resolved maximum evaluations", snapshot.budget.max_evaluations),
        ]
    report.section("Inputs and execution")
    report.paragraph(f"Sequence  {snapshot.sequence}", style=report.caption)
    report.story.append(Spacer(1, 5))
    report.details(
        [
            ("Requested implementation", request.implementation_version or "Catalogue default"),
            ("Resolved implementation", snapshot.implementation_version),
            ("Parameter schema", snapshot.parameter_schema_version),
            ("Default policy", snapshot.default_policy_version),
            ("Requested seed", request.seed if request.seed is not None else "Automatic"),
            ("Resolved seed", snapshot.seed),
            ("Requested representation", request.representation or "Catalogue default"),
            ("Resolved representation", snapshot.representation.value),
            *budget_rows,
            ("Resolved wall limit (ms)", snapshot.budget.max_wall_ms),
            ("Used evaluations", evaluation_metric.value if evaluation_metric else run.evaluations),
            ("Measured wall time (ms)", run.elapsed_ms),
            ("Termination", run.termination),
            (
                "Finished (UTC)",
                run.finished_at.astimezone(UTC).isoformat() if run.finished_at else None,
            ),
        ]
    )
    parameters = sorted(snapshot.parameters.keys() | request.parameters.keys())
    if parameters:
        report.table(
            ("Parameter", "Requested", "Resolved"),
            [
                (
                    name,
                    request.parameters.get(name, "Default policy"),
                    snapshot.parameters.get(name),
                )
                for name in parameters
            ],
            (WIDTH * 0.41, WIDTH * 0.27, WIDTH * 0.32),
        )


def objective_table(report: Report, objective: Objective) -> None:
    report.table(
        ("Term", "Raw value", "Raw units", f"Weighted ({objective.units})"),
        [
            (label(term), objective.raw_components.get(term), objective.raw_units.get(term), value)
            for term, value in objective.weighted_components.items()
        ],
        (WIDTH * 0.30, WIDTH * 0.17, WIDTH * 0.22, WIDTH * 0.31),
    )


def trace_curves(points, names: Sequence[tuple[str, str]]) -> list[Series]:
    return [
        (
            name,
            [
                (point.evaluations, score)
                for point in points
                if (score := getattr(point, field)) is not None
            ],
        )
        for name, field in names
    ]


def optimizer(report: Report, run: RunView, analysis: RunAnalysisView) -> None:
    report.section("Optimization results")
    objective = run.result.objective
    if objective is not None:
        if run.snapshot.algorithm_id in NATIVE_ENGINE_IDS:
            report.details([("Native score", f"{text_value(objective.total)} {objective.units}")])
        if objective.weighted_components:
            objective_table(report, objective)
    else:
        report.paragraph("The saved result has no objective decomposition.")
    selection = run.result.metrics.get("archive_selection")
    if selection is not None and isinstance(selection.value, dict):
        stress = selection.value.get("selected_stress_angstrom")
        if isinstance(stress, (int, float)):
            report.details(
                [("Learned-distance selection", f"{text_value(stress)} Å weighted Cβ error")]
            )
    units = objective.units if objective else "Recorded objective"
    trace_label = "Recorded samples by objective evaluation. Lines join observed samples."
    if analysis.trace:
        report.figure(
            plot(
                trace_curves(
                    analysis.trace, (("Best", "best_objective"), ("Current", "current_objective"))
                ),
                "Evaluations",
                units,
            ),
            trace_label,
        )
        report.figure(
            plot(
                trace_curves(analysis.trace, (("Temperature", "temperature"),)),
                "Evaluations",
                units,
            ),
            "Simulated annealing temperature in objective units.",
        )
    if analysis.genetic_trace:
        report.figure(
            plot(
                trace_curves(
                    analysis.genetic_trace,
                    (
                        ("Best", "best_objective"),
                        ("Mean", "mean_objective"),
                        ("Worst", "worst_objective"),
                    ),
                ),
                "Evaluations",
                units,
            ),
            trace_label,
        )
        report.figure(
            plot(
                trace_curves(analysis.genetic_trace, (("Diversity", "diversity_deg"),)),
                "Evaluations",
                "Degrees",
            ),
            "Population mean pairwise RMS wrapped movable torsion difference.",
        )
    if analysis.replica_exchange_trace:
        final = analysis.replica_exchange_trace[-1]
        points = analysis.replica_exchange_trace
        report.figure(
            plot(
                [
                    ("Best", [(point.evaluations, point.best_objective) for point in points]),
                    (
                        "Cold slot",
                        [(point.evaluations, point.slot_objectives[0]) for point in points],
                    ),
                ],
                "Evaluations",
                units,
            ),
            trace_label,
        )
        report.details(
            [
                ("Temperature ladder (objective units)", analysis.replica_temperatures),
                ("Completed sweeps", final.sweeps),
                ("Neighbor exchange accepts", final.exchange_accepted),
                ("Neighbor exchange attempts", final.exchange_attempts),
                ("Local accepts by slot", final.local_accepted),
                ("Local attempts by slot", final.local_attempts),
            ]
        )
        if analysis.replica_traversals:
            report.table(
                ("Walker", "Visited temperature slots (0-based)", "Cold to hot", "Round trips"),
                [
                    (
                        walker.walker_id,
                        walker.visited_slots,
                        walker.cold_to_hot,
                        walker.cold_hot_cold,
                    )
                    for walker in analysis.replica_traversals
                ],
            )
    if analysis.hybrid:
        pipeline = analysis.hybrid
        report.table(
            ("Stage", "Evaluations used / allocated", "Time (ms)", "Termination"),
            [
                (
                    STAGES[stage.stage],
                    f"{stage.evaluations} / {stage.allocated_evaluations}",
                    stage.elapsed_ms,
                    stage.termination,
                )
                for stage in pipeline.stages
            ],
        )
        by_units = defaultdict(list)
        for point in pipeline.trace:
            by_units[point.objective_units].append(point)
        for domain, points in by_units.items():
            report.figure(
                plot(
                    trace_curves(
                        points,
                        (("Best within stage", "best_objective"), ("Current", "current_objective")),
                    ),
                    "Pipeline evaluations",
                    domain,
                ),
                "Recorded stage objectives. Coarse folding and atomic packing use separate scales.",
            )
        if pipeline.pending_stages:
            report.paragraph(
                "Stages without execution: " + ", ".join(pipeline.pending_stages) + "."
            )
        if pipeline.atomic_unavailable_reason:
            report.paragraph(
                "Atomic refinement limitation: " + pipeline.atomic_unavailable_reason + "."
            )
    if not (
        analysis.trace
        or analysis.genetic_trace
        or analysis.replica_exchange_trace
        or analysis.hybrid
    ):
        report.paragraph("A verified optimizer trace is unavailable for this saved result.")
    if run.result.metrics:
        report.table(
            ("Metric", "Saved observation", "Units", "Method version"),
            [
                (
                    label(name),
                    metric.value if metric.value is not None else metric.unavailable_reason,
                    metric.units,
                    metric.method_version,
                )
                for name, metric in run.result.metrics.items()
            ],
            (WIDTH * 0.26, WIDTH * 0.36, WIDTH * 0.13, WIDTH * 0.25),
        )


def validity(report: Report, analysis: RunAnalysisView) -> None:
    report.section("Structure and modeled validity")
    source = analysis.source
    validation = analysis.validation
    rows = [
        ("Selected stage", STAGES[analysis.model_stage]),
        (
            "Representation",
            "Heavy atoms, implicit hydrogen"
            if analysis.representation == "heavy_atom"
            else "Backbone",
        ),
        ("Modeled atoms", sum(len(site.atoms) for site in analysis.residues)),
        ("C-alpha radius of gyration (Å)", analysis.radius_of_gyration_angstrom),
        ("Verified analysis coordinate precision source", source.analysis_coordinate_format),
        (
            "Identified backbone hydrogen-bond proxies",
            len(analysis.hydrogen_bonds) if analysis.hydrogen_bonds is not None else None,
        ),
    ]
    if validation:
        rows.extend(
            [
                ("Fixed-backbone geometry check", "Pass" if validation.valid else "Fail"),
                ("Bonds / angles checked", f"{validation.bond_count} / {validation.angle_count}"),
                (
                    "Peptide planes / carbonyl orientation errors",
                    f"{validation.peptide_plane_count} / {validation.carbonyl_orientation_errors}",
                ),
                (
                    "Expected alpha centers / opposite chirality",
                    f"{validation.chiral_centers_checked} / {validation.opposite_chirality}",
                ),
                ("Maximum bond-length deviation (Å)", validation.max_bond_length_error_angstrom),
                ("Maximum bond-angle deviation (degrees)", validation.max_bond_angle_error_deg),
                (
                    "Maximum peptide-plane deviation (Å)",
                    validation.max_peptide_plane_error_angstrom,
                ),
            ]
        )
    else:
        rows.append(("Fixed-backbone geometry check", None))
    report.details(rows)
    coordinate_figures(report, analysis)
    contact_figure(report, analysis)

    atomic = analysis.hybrid.atomic if analysis.hybrid else None
    if analysis.model_stage in ("reconstructed", "refined") and atomic is not None:
        model = getattr(atomic, analysis.model_stage)
        audit = model.audit
        overlap = audit.hard_sterics
        report.details(
            [
                (
                    "Saved packing score",
                    f"{text_value(model.objective.total)} {model.objective.units}",
                ),
                ("Soft overlap pairs", model.overlap_pairs),
                ("Largest soft overlap (Å)", model.max_overlap_angstrom),
                ("Hard intersections", overlap.hard_intersection_count if overlap else None),
                ("Hard intersection eligible pairs", overlap.pairs_checked if overlap else None),
                ("Held backbone atoms", audit.held_backbone_atoms),
                (
                    "Opposite alpha / beta chirality",
                    f"{audit.opposite_alpha_chirality} / {audit.opposite_beta_chirality}",
                ),
                ("Proline rings checked", audit.proline_rings_checked),
                ("Largest proline closure variation (Å)", audit.max_proline_closure_error_angstrom),
            ]
        )
        if audit.rotamer_observations:
            report.table(
                ("Residue", "Rotamer", "Observed Chi (degrees)", "Center Chi (degrees)"),
                [
                    (
                        site.residue_index + 1,
                        site.name,
                        ", ".join(text_value(value) for value in site.chi_degrees),
                        ", ".join(text_value(value) for value in site.center_degrees),
                    )
                    for site in audit.rotamer_observations
                ],
            )
    report.section("Per-residue observations")
    eligible = [site.ramachandran for site in analysis.residues if site.ramachandran is not None]
    if eligible:
        regions = defaultdict(int)
        for observation in eligible:
            regions[observation.region] += 1
        report.paragraph(
            f"Ramachandran assignments for {len(eligible)} of {len(analysis.residues)} residues. "
            + ", ".join(f"{name}: {count}" for name, count in sorted(regions.items()))
            + "."
        )
    report.table(
        (
            "Residue",
            "Phi (°)",
            "Psi (°)",
            "Incoming omega (°)",
            "Rama region",
            "Exposure (Å²)",
            "Hydropathy",
        ),
        [
            (
                f"{site.chain_id}:{site.number} {site.code}",
                site.phi_deg,
                site.psi_deg,
                site.omega_deg,
                site.ramachandran.region if site.ramachandran else None,
                site.exposure_angstrom2,
                site.hydropathy,
            )
            for site in analysis.residues
        ],
        (62, 65, 65, 77, 69, 78, WIDTH - 416),
    )
    if source.hydropathy_scale:
        report.paragraph(f"Hydropathy scale {source.hydropathy_scale}.", style=report.caption)


def reference_agreement(report: Report, reference: RunReferenceView | None) -> None:
    report.section("Independent predicted reference")
    if reference is None or reference.reference is None:
        status = reference.status if reference else "not_requested"
        reason = REFERENCE_REASONS.get(reference.reason) if reference else None
        report.paragraph(reason or f"Saved reference status: {label(status).lower()}.")
        return
    model = reference.reference
    report.details(
        [
            ("Provider and producer", f"{model.provider} / {model.model}"),
            ("Model ID", model.model_id),
            ("Software release", model.model_version),
            ("Provider record revision", model.record_version),
            ("Retrieved (UTC)", model.retrieved_at.astimezone(UTC).isoformat()),
            ("Original source", model.source_url),
            ("Retrieval policy", model.policy_version),
            ("Reference identity", model.identity),
            ("Reference structure SHA-256", model.structure_sha256),
            ("pLDDT source", model.confidence_source),
            (
                "PAE matrix (Å)",
                f"{len(model.pae_angstrom)} × {len(model.pae_angstrom[0])} provider values"
                if model.pae_angstrom
                else "Unavailable from this saved producer output",
            ),
        ]
    )
    if comparison := reference.comparison:
        corr = comparison.correspondence
        contacts = comparison.contacts_ca
        local = comparison.lddt_ca
        tm, fit = comparison.tm_score, comparison.superposition
        report.details(
            [
                ("Agreement method", comparison.method_version),
                (
                    "Classical stage and coordinates",
                    f"{STAGES[comparison.stage]} / {comparison.model_coordinate_format}",
                ),
                ("Classical metric coordinates SHA-256", comparison.model_structure_sha256),
                ("Matched C-alpha atoms", len(corr.ca_pairs)),
                (
                    "Classical / reference coverage",
                    f"{corr.model_coverage:.1%} / {corr.reference_coverage:.1%}",
                ),
                (
                    "Aligned sequence identity",
                    f"{corr.sequence_identity:.1%}" if corr.sequence_identity is not None else None,
                ),
                ("Superposed C-alpha RMSD (Å)", fit.rmsd_angstrom if fit else None),
                (
                    "Reference-normalized TM-score",
                    tm.score if tm else comparison.tm_score_unavailable,
                ),
                (
                    "TM-score tool",
                    f"US-align {tm.tool_version}, {tm.source_commit}" if tm else None,
                ),
                ("Reference-directed lDDT-C-alpha", local.score),
                (
                    "lDDT pair denominator / observed",
                    f"{local.eligible_pairs} / {local.observed_model_pairs}",
                ),
                (
                    "lDDT cutoff / thresholds (Å)",
                    f"{local.inclusion_radius_angstrom:g} / {local.thresholds_angstrom}",
                ),
                ("Contact eligible pairs", contacts.eligible_pairs),
                (
                    "Contact precision / recall / F1",
                    " / ".join(
                        text_value(value)
                        for value in (contacts.precision, contacts.recall, contacts.f1)
                    ),
                ),
                (
                    "Contact TP / FP / FN",
                    f"{contacts.true_positives} / {contacts.false_positives} / {contacts.false_negatives}",
                ),
                (
                    "Contact cutoff / minimum separation",
                    f"{contacts.cutoff_angstrom:g} Å / {contacts.minimum_sequence_separation}",
                ),
            ]
        )
        report.table(
            (
                "Classical residue (1-based)",
                "Reference residue (author)",
                "C-alpha lDDT",
                "Reference pLDDT",
            ),
            [
                (
                    i + 1,
                    f"{model.residues[j].number}{model.residues[j].insertion_code}",
                    local.scores_by_reference_residue[j],
                    model.ca_plddt[j] if model.ca_plddt else None,
                )
                for i, j in corr.ca_pairs
            ],
        )
    else:
        report.paragraph(REFERENCE_REASONS["comparison_unavailable"])

    if model.ca_plddt:
        report.figure(
            plot(
                [("Provider pLDDT", list(enumerate(model.ca_plddt, 1)))],
                "Reference sequence position",
                "pLDDT (0–100)",
            ),
            "Confidence values describe the external prediction.",
        )
    if model.pae_angstrom:
        pae = model.pae_angstrom
        size, height = 130, 159
        left, bottom = (WIDTH - size) / 2, 20
        cell = size / len(pae)
        upper = max(max(row) for row in pae)
        drawing = Drawing(WIDTH, height)
        for i, row in enumerate(pae):
            for j, value in enumerate(row):
                fraction = value / upper if upper else 0
                color = Color(
                    0.96 - 0.66 * fraction, 0.98 - 0.64 * fraction, 0.99 - 0.36 * fraction
                )
                drawing.add(
                    Rect(
                        left + j * cell,
                        bottom + (len(pae) - i - 1) * cell,
                        cell,
                        cell,
                        fillColor=color,
                        strokeColor=None,
                    )
                )
        drawing.add(axis_text(left, 6, "1"))
        drawing.add(axis_text(left + size, 6, str(len(pae)), anchor="end"))
        report.figure(
            drawing,
            f"Producer predicted aligned error (Å). Row 1 is at the top, column 1 at the left. "
            f"Scale from pale (0 Å) to dark ({upper:g} Å, maximum saved value).",
        )
    report.table(
        ("Original source data", "SHA-256"),
        [(artifact.filename, artifact.sha256) for artifact in model.artifacts],
        (156, WIDTH - 156),
    )


def provenance(report: Report, run: RunView, analysis: RunAnalysisView) -> None:
    report.section("Provenance and limitations")
    source = analysis.source
    science = run.snapshot.science
    report.details(
        [
            ("Run configuration fingerprint", run.fingerprint),
            ("Geometry and coordinate analysis", f"{science.geometry} / {source.method_version}"),
            ("Chemical data", science.chemistry),
            ("Coarse objective model", science.score),
            ("Selected structure SHA-256", source.structure_sha256),
            ("Geometry analysis input SHA-256", source.analysis_sha256),
            *sorted(science.datasets.items()),
        ]
    )
    report.table(
        ("Artifact", "Specification", "SHA-256"),
        [
            (f"{item.kind.value} / {item.format}", item.schema_version, item.sha256)
            for item in run.result.artifacts
        ],
        (110, 123, WIDTH - 233),
    )
    if source.unavailable:
        report.details(
            [(label(name), reason) for name, reason in sorted(source.unavailable.items())]
        )
    report.paragraph(
        "The reduced backbone objective and heavy-atom packing score measure internal optimization in different units. "
        "Modeled geometry and steric checks have the stated representation limits. "
        "Agreement with another prediction does not establish experimental accuracy."
    )


def build_report_pdf(
    title: str, run: RunView, analysis: RunAnalysisView, reference: RunReferenceView | None = None
) -> bytes:
    """Render a specific completed run without mutating it or querying any provider."""
    if (
        run.result is None
        or run.id != analysis.run_id
        or run.snapshot.sequence != analysis.sequence
        or (reference is not None and reference.run_id != run.id)
        or (
            reference is not None
            and reference.comparison is not None
            and reference.comparison.stage != analysis.model_stage
        )
    ):
        raise ValueError("Report inputs must refer to one completed run and selected structure")
    report = Report()
    report.paragraph(title, style=report.title)
    report.paragraph(
        f"{ALGORITHMS.get(run.snapshot.algorithm_id, run.snapshot.algorithm_id)} · "
        f"{len(run.snapshot.sequence)} residues · {STAGES[analysis.model_stage]}",
        style=report.caption,
    )
    if run.result.objective is not None:
        objective = run.result.objective
        model_label = "Selected" if run.snapshot.algorithm_id in CASP_IDS else "Best saved"
        report.paragraph(
            f"{model_label} backbone objective {text_value(objective.total)} {objective.units}."
        )
    guidance = run.result.metrics.get("guidance")
    if (
        run.snapshot.algorithm_id in CASP_IDS
        and guidance is not None
        and isinstance(guidance.value, dict)
    ):
        mode = guidance.value.get("mode")
        description = {
            "ai_target_guided_reconstruction": "AI target-guided reconstruction",
            "ai_pair_geometry": "Learned distances and orientations",
        }.get(mode if isinstance(mode, str) else "")
        if description:
            report.paragraph(
                f"{description}. Guidance source {guidance.value.get('model') or 'saved AI prediction'}."
            )
    inputs(report, run)
    optimizer(report, run, analysis)
    validity(report, analysis)
    reference_agreement(report, reference)
    provenance(report, run, analysis)
    return report.build(title, run)
