# ProteinLab: project workflow

ProteinLab is a local workspace for building amino-acid sequences, exploring predicted 3D structures and comparing folding methods. Its scientific models are research tools, not validated predictions of biological function or experimental structures.

## From sequence to saved structure

1. Start the local services with `.venv/bin/python scripts/dev.py start` and open [ProteinLab](http://127.0.0.1:5174). Select **Launch Workspace**.
2. Create a project, type a sequence or paste one FASTA record. Use the amino-acid palette to insert residues and the sequence controls to reorder or remove them. Examples provide ready-made sequences.
3. The molecular viewer shows an initial, unoptimized structure as the sequence is edited. Select residues in the sequence or molecule to inspect them. Project titles and sequence drafts save automatically; **Saved** reopens them.
4. Choose an available folding algorithm and, if needed, adjust its advanced settings and budget. Start the fold. The worker saves its inputs, progress and result; the original sequence and settings remain attached to that run even if the draft is edited later.
5. Open a saved result to rotate, zoom and inspect the structure in Mol*. Change the representation or coloring and select residues. The results panels show the recorded optimization, chemistry and comparison measurements. Download available PDB, mmCIF or PDF files; native engines also offer their original PDB.
6. An independent AI reference is requested alongside folding: an exact AlphaFold Database match when available, otherwise ESMFold. It can appear before the fold finishes. Display either or both structures and inspect their agreement. Availability depends on the provider and the run.

## Folding methods and their results

| Method | How it works | Saved result and useful measurements |
| --- | --- | --- |
| Simulated annealing (SA) | Changes backbone angles and gradually reduces the search temperature. | Best-scored backbone, objective and temperature traces, and acceptance information. |
| Genetic algorithm (GA) | Evolves a population using selection, crossover and mutation. | Best-scored backbone, population objectives and torsion diversity over generations. |
| Replica exchange Monte Carlo (REMC) | Searches at several temperatures and attempts exchanges between neighboring replicas. | Best-scored backbone, objective traces, exchange attempts and replica trajectories. |
| ProteinLab hybrid | Runs GA, REMC and SA stages, then reconstructs and refines heavy atoms. | Separate stage structures and traces, plus heavy-atom packing and geometry measurements. |
| ProteinLab-CASP Classical | Assembles experimental torsion fragments across several temperature slots and selects a backbone using energy and structural consensus. | Selected structure, minimum sampled score, sampling statistics and eligible heavy-atom refinement. |
| ProteinLab-CASP Hybrid | Runs the same search with optional sparse distances from an exact-sequence AI prediction. | The same results, with the guidance source or fallback recorded in the run. |
| Rosetta | Native fragment-based Monte Carlo search and refinement. | Selected native structure and original PDB, with available native run measurements. |
| RosettaCM | HH-suite searches a small local template library; Rosetta assembles and refines a model from suitable matches. | Template-based structure and original PDB; a search without an acceptable template can produce no model. |
| QUARK | Native fragment-based replica exchange, clustering and refinement. | Selected native structure and original PDB, with available native run measurements. |

Availability depends on installed, verified engines and data. ProteinLab-CASP supports a CPU fallback and optional CUDA scoring. Each engine defines its own objective scale. [ProteinLab-CASP methods and setup](PROTEINLAB_CASP.md)

## Energy, graphs and comparison

- ProteinLab's backbone objective combines **steric clashes, Miyazawa–Jernigan contacts, screened electrostatics, torsion preferences, backbone hydrogen bonds and solvation**. The Chemistry tab shows available raw and weighted contributions. Hybrid heavy-atom packing has a separate objective.
- Optimizer graphs show the recorded score over the search; SA adds temperature, GA adds population and diversity, REMC adds its temperature ladder, exchanges and replica paths, and hybrid separates its stages. Native engines show the measurements they actually provide.
- Chemistry includes a Ramachandran plot of backbone angles and a residue contact map, with available geometry and compactness measurements. The comparison panel shows available aligned RMSD, TM-score, Cα lDDT and contact agreement, plus per-residue lDDT and reference pLDDT profiles.
- Lower ProteinLab score means a better value for its approximate objective, not proven physical free energy or a correct native fold. AI pLDDT is the reference model's confidence; agreement with an AI prediction is not experimental accuracy.

## Project journey and current work

- The project grew from amino-acid chemistry and 3D backbone construction into scoring, independent search algorithms, saved results, atomic reconstruction, AI comparison and PDF reporting.
- Original Rosetta, RosettaCM and QUARK engines were integrated into the same saved-run and viewer workflow. Retrospective CASP benchmarking is in progress; results and limitations are recorded in [CASP benchmark](CASP_BENCHMARK.md).
- ProteinLab-CASP adds a new Classical search and a Hybrid configuration with explicit AI target guidance. The [retrospective CASP evaluation](PROTEINLAB_CASP_BENCHMARK.md) reports experimental agreement separately from comparison with provider predictions.
