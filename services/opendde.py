import json
import logging
import os
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import modal
from pydantic import Field, model_validator

from common.models import ServiceModel
from common.utils import format_run_log, mark_job_complete, mark_job_failed, persist_job_output
from config import (
    OPENDDE_GPU,
    OPENDDE_MAX_CONTAINERS,
    OPENDDE_SCALEDOWN_WINDOW,
    OPENDDE_TIMEOUT,
)
from constants import (
    OPENDDE_COLABFOLD_MSA_URL,
    OPENDDE_CUDA_IMAGE,
    OPENDDE_DEFAULT_MODEL,
    OPENDDE_DESIGN_CHECKPOINT,
    OPENDDE_GUIDANCE_MIN_STEPS,
    OPENDDE_JOB_NAME,
    OPENDDE_MAX_CONSTRAINT_DISTANCE,
    OPENDDE_MSA_SERVER_ENV,
    OPENDDE_ROOT_ENV,
    OPENDDE_SPEC,
    PYDANTIC_SPEC,
    PYTHON_3_12,
    SERVICE_SOURCES,
    VOLUME_OPENDDE_CACHE,
    VOLUME_ROOT,
)
from core import app, volume

logger = logging.getLogger(__name__)


opendde_image = (
    modal.Image.from_registry(OPENDDE_CUDA_IMAGE, add_python=PYTHON_3_12)
    .apt_install("gcc", "libc6-dev", "libgl1", "libglib2.0-0", "libgomp1", "libxrender1")
    .pip_install(OPENDDE_SPEC, PYDANTIC_SPEC)
    .env(
        {
            "LAYERNORM_TYPE": "torch",
            OPENDDE_ROOT_ENV: VOLUME_OPENDDE_CACHE,
        }
    )
    .add_local_python_source(*SERVICE_SOURCES)
)


CHAIN_ID_EXAMPLE = "A"
LIGAND_ID_EXAMPLE = "B"
ID_DESC = "Chain id, or a list of ids for identical copies of this entity."
CHAIN_ID_DESC = "Chain id. Must match an `id` declared in `sequences`."
ENTITY_DESC = "Chain id of the entity to select. Must match an `id` declared in `sequences`."


class Modification(ServiceModel):
    position: int = Field(ge=1, description="Residue index (1-based) of the modified residue.", examples=[1])
    ccd: str = Field(description="CCD code of the modified residue.", examples=["SEP"])


class Protein(ServiceModel):
    id: str | list[str] = Field(description=ID_DESC, examples=[CHAIN_ID_EXAMPLE])
    sequence: str = Field(
        description="Amino-acid sequence in one-letter codes. Use X to mask a position for backbone design.",
        examples=["MKTAYIAKQR"],
    )
    modifications: list[Modification] | None = Field(default=None, description="Modified residues in the chain.")


class Nucleic(ServiceModel):  # dna or rna
    id: str | list[str] = Field(description=ID_DESC, examples=[CHAIN_ID_EXAMPLE])
    sequence: str = Field(
        description="Nucleotide sequence. Use N to mask a position for backbone design.", examples=["ATCG"]
    )
    modifications: list[Modification] | None = Field(default=None, description="Modified residues in the chain.")


class Ligand(ServiceModel):
    """One non-polymer molecule. Give exactly one of `smiles` or `ccd`."""

    id: str | list[str] = Field(description=ID_DESC, examples=[LIGAND_ID_EXAMPLE])
    smiles: str | None = Field(
        default=None,
        description="Ligand as a SMILES string (exclusive with ccd).",
        examples=["N[C@@H](Cc1ccc(O)cc1)C(=O)O"],
    )
    ccd: str | None = Field(
        default=None,
        description="Ligand as a CCD code, or underscore-joined codes for a glycan, e.g. NAG_BMA (exclusive with smiles).",
        examples=["ATP"],
    )

    @model_validator(mode="after")
    def require_smiles_or_ccd(self):
        if bool(self.smiles) == bool(self.ccd):
            raise ValueError("ligand requires exactly one of 'smiles' or 'ccd'")
        return self


class Ion(ServiceModel):
    id: str | list[str] = Field(description=ID_DESC, examples=[LIGAND_ID_EXAMPLE])
    ccd: str = Field(description="Ion as a CCD code.", examples=["MG"])


class Sequence(ServiceModel):
    """One chain or molecule in the complex. Set exactly one entity type."""

    protein: Protein | None = Field(default=None, description="A protein chain, as an amino-acid sequence.")
    dna: Nucleic | None = Field(default=None, description="A DNA chain, as a nucleotide sequence.")
    rna: Nucleic | None = Field(default=None, description="An RNA chain, as a nucleotide sequence.")
    ligand: Ligand | None = Field(default=None, description="A non-polymer molecule, as SMILES or a CCD code.")
    ion: Ion | None = Field(default=None, description="An ion, as a CCD code.")

    @model_validator(mode="after")
    def validate_one_entity_type(self):
        if sum(getattr(self, k) is not None for k in ("protein", "dna", "rna", "ligand", "ion")) != 1:
            raise ValueError("each sequence must set exactly one of protein/dna/rna/ligand/ion")
        return self

    def entity(self) -> tuple[str, Protein | Nucleic | Ligand | Ion]:
        """Return the entity's type name and the model set on this sequence."""
        for entity_type in ("protein", "dna", "rna", "ligand", "ion"):
            entity = getattr(self, entity_type)
            if entity is not None:
                return entity_type, entity
        raise ValueError("sequence has no entity set")  # unreachable, guarded by validate_one_entity_type


class Atom(ServiceModel):
    chain_id: str = Field(description=CHAIN_ID_DESC, examples=[CHAIN_ID_EXAMPLE])
    residue: int = Field(ge=1, description="Residue index, 1-based (1 for ligands).", examples=[1])
    atom_name: str = Field(description="Atom name, as in the component's CIF.", examples=["CA"])


class Bond(ServiceModel):
    """A covalent bond between a polymer and a ligand, or between two ligands."""

    atom1: Atom = Field(description="First atom in the bond.")
    atom2: Atom = Field(description="Second atom in the bond.")


class Selection(ServiceModel):
    """A set of residues in one chain, or the whole chain when `positions` is omitted."""

    chain_id: str = Field(description=ENTITY_DESC, examples=[CHAIN_ID_EXAMPLE])
    positions: list[int] | None = Field(
        default=None,
        description="Residue indices (1-based) to select. Omit to select the entire chain.",
        examples=[[69, 72]],
    )


class SiteConstraint(ServiceModel):
    """Asks that each residue in `site` sits near its closest residue in `source`.

    Use this to aim a binder at an epitope without naming any residue on the binder.
    """

    source: list[Selection] = Field(description="The chains or residues doing the binding, e.g. a binder chain.")
    site: list[Selection] = Field(description="The residues to be bound, e.g. an epitope on the target.")
    max_distance: float = Field(
        default=8.0,
        gt=0,
        le=OPENDDE_MAX_CONSTRAINT_DISTANCE,
        description="Maximum distance in Angstroms. Values of 6 to 12 match the range the model was trained on.",
    )


class PairConstraint(ServiceModel):
    """Asks that every residue in `left` sits within a distance window of every residue in `right`."""

    left: list[Selection] = Field(description="The first set of chains or residues.")
    right: list[Selection] = Field(description="The second set of chains or residues.")
    min_distance: float = Field(default=0.0, ge=0, description="Minimum distance in Angstroms.")
    max_distance: float = Field(
        default=8.0,
        gt=0,
        le=OPENDDE_MAX_CONSTRAINT_DISTANCE,
        description="Maximum distance in Angstroms. Values of 6 to 12 match the range the model was trained on.",
    )


class DistanceConstraint(ServiceModel):
    """Distance conditioning fed through the model's trained constraint embedder.

    Only opendde_v2 has the embedder, so these are rejected for opendde_v1. They need
    no sampler changes, which makes them the cheaper of the two constraint mechanisms.
    """

    site: list[SiteConstraint] | None = Field(default=None, description="Bind a chain to a set of target residues.")
    pair: list[PairConstraint] | None = Field(
        default=None, description="Hold two sets of residues within a distance window."
    )

    @model_validator(mode="after")
    def require_a_constraint(self):
        if not self.site and not self.pair:
            raise ValueError("distance_constraint needs at least one 'site' or 'pair' entry")
        return self


class GuidanceContact(ServiceModel):
    """A distance window between two atoms, applied while the sampler denoises."""

    atom1: Atom = Field(description="First atom in the contact.")
    atom2: Atom = Field(description="Second atom in the contact.")
    min_distance: float = Field(default=3.5, ge=0, description="Minimum distance in Angstroms.")
    max_distance: float = Field(default=8.0, gt=0, description="Maximum distance in Angstroms.")


class EpitopeResidue(ServiceModel):
    chain_id: str = Field(description=CHAIN_ID_DESC, examples=[CHAIN_ID_EXAMPLE])
    residue: int = Field(ge=1, description="Residue index (1-based).", examples=[248])
    amino_acid: str | None = Field(
        default=None,
        min_length=1,
        max_length=1,
        description="One-letter code of the residue expected at this position. Checked against the chain's "
        "sequence, so a numbering mistake is caught before the job runs.",
        examples=["P"],
    )


class Epitope(ServiceModel):
    """Asks that the movable chains bind a set of target residues, naming none of their own."""

    residues: list[EpitopeResidue] = Field(
        min_length=1, description="Target residues to be bound. None of them may lie in a movable chain."
    )
    paratope: Literal["all", "cdr"] = Field(
        default="all",
        description="Which part of the movable chains counts as the binding face. all uses every residue, "
        "cdr uses the antibody CDR positions.",
    )
    min_fraction: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description="Fraction of the target residues that must be contacted for the request to count as met.",
    )


class Guidance(ServiceModel):
    """Steering applied during diffusion, without changing the model weights.

    This works on both models. The movable chains are shifted as one rigid body until
    the request is met. A sample that already meets it is left alone, and a move that
    would badly overlap atoms is refused.
    """

    contacts: list[GuidanceContact] | None = Field(default=None, description="Distance windows between pairs of atoms.")
    movable_chains: list[str] | None = Field(
        default=None,
        description="Chain ids that move together as one rigid body. Must name some but not all chains.",
        examples=[["H", "L"]],
    )
    epitope: Epitope | None = Field(
        default=None, description="Target residues the movable chains must bind. Requires movable_chains."
    )

    @model_validator(mode="after")
    def validate_guidance(self):
        if not self.contacts and not self.epitope:
            raise ValueError("guidance needs at least one of 'contacts' or 'epitope'")
        if self.epitope and not self.movable_chains:
            raise ValueError("guidance 'epitope' requires 'movable_chains'")
        return self


class OpenDDEParams(ServiceModel):
    """Parameters OpenDDE needs to predict one biomolecular complex.

    `sequences` declares the entities in the complex and is the only required field.
    Each entity carries its own `id`, which names that chain, and bonds and constraints
    refer back to entities by those ids. Add `covalent_bonds` to pin covalent links.

    Two independent constraint mechanisms are available. `distance_constraint` is
    conditioning trained into the model and works only on opendde_v2. `guidance` steers
    the sampler instead, works on both models, and can hold a group of chains together
    as a rigid body. They can be combined.

    Backbone design needs no separate field: mask positions with X in a protein
    sequence or N in a nucleic one and the model builds backbone there. Choose
    opendde_v2_design for that, and read the sequences back off the output structures
    with an inverse-folding service such as solublempnn.

    Multiple sequence alignments are built automatically from the public ColabFold
    server, so no MSA needs to be supplied. Turn use_msa off to run single-sequence,
    which lowers accuracy. Template and RNA-MSA search need large sequence databases
    and are not exposed, nor are precomputed MSAs, which OpenDDE takes as on-disk paths.
    """

    sequences: list[Sequence] = Field(
        description="One entry per entity in the complex. Each entry sets exactly one of protein, dna, rna, ligand, or ion."
    )
    covalent_bonds: list[Bond] | None = Field(default=None, description="Optional covalent bonds.")
    distance_constraint: DistanceConstraint | None = Field(
        default=None, description="Optional distance conditioning. Requires an opendde_v2 model."
    )
    guidance: Guidance | None = Field(
        default=None, description="Optional constraints applied while sampling. Works on either model."
    )

    model: Literal["opendde_v2", "opendde_v2_design", "opendde_v1"] = Field(
        default=OPENDDE_DEFAULT_MODEL,
        description="Model weights.",
    )
    seeds: list[int] = Field(default=[101], min_length=1, description="Random seeds. One prediction is run per seed.")
    recycling_cycles: int = Field(
        default=10, ge=1, description="Pairformer recycling cycles. More gives higher accuracy and runs slower."
    )
    sampling_steps: int = Field(
        default=200,
        ge=1,
        description="Diffusion denoising steps. More gives higher quality and runs slower. 25 is usually enough, "
        "and the default of 200 is more stable on hard targets. Keep the default when using guidance, whose "
        "schedule is tuned for a 200-step run and does less of its work in a short one.",
    )
    num_samples: int = Field(default=5, ge=1, description="Structures sampled per seed.")
    dtype: Literal["bf16", "fp32"] = Field(default="bf16", description="Inference precision.")
    use_msa: bool = Field(
        default=True,
        description="Build MSAs from the public ColabFold server, on by default for accuracy. Set false to run "
        "single-sequence, which adds no network call and lowers accuracy.",
    )
    need_atom_confidence: bool = Field(
        default=False,
        description="Also write the full confidence matrices, including PAE, PDE, and contact probabilities. "
        "Off by default because they can reach hundreds of megabytes for a large complex. Per-atom "
        "pLDDT is in the mmCIF B-factor column either way.",
    )

    @model_validator(mode="after")
    def validate_references(self):
        """Cross-check the model choice and every chain id before any GPU work starts.

        OpenDDE enforces these too, but only after a container has spun up, loaded the
        model, and built MSAs. Rejecting here turns that into an immediate 422.
        """
        if self.distance_constraint and self.model == "opendde_v1":
            raise ValueError(
                "distance_constraint needs an opendde_v2 model, which opendde_v1 has no constraint embedder for. "
                "Use 'guidance' instead, which works on either model."
            )

        chain_map = resolve_chain_map(self.sequences)

        for bond in self.covalent_bonds or []:
            validate_chain_reference(chain_map, bond.atom1.chain_id, "bond atom1")
            validate_chain_reference(chain_map, bond.atom2.chain_id, "bond atom2")

        if self.distance_constraint:
            for index, site in enumerate(self.distance_constraint.site or []):
                for selection in (*site.source, *site.site):
                    validate_chain_reference(chain_map, selection.chain_id, f"distance_constraint site[{index}]")
            for index, pair in enumerate(self.distance_constraint.pair or []):
                for selection in (*pair.left, *pair.right):
                    validate_chain_reference(chain_map, selection.chain_id, f"distance_constraint pair[{index}]")

        if self.guidance:
            for contact in self.guidance.contacts or []:
                validate_chain_reference(chain_map, contact.atom1.chain_id, "guidance contact atom1")
                validate_chain_reference(chain_map, contact.atom2.chain_id, "guidance contact atom2")
            for chain_id in self.guidance.movable_chains or []:
                validate_chain_reference(chain_map, chain_id, "guidance movable_chains")
            protein_sequences = resolve_protein_sequences(self.sequences)
            for residue in self.guidance.epitope.residues if self.guidance.epitope else []:
                validate_chain_reference(chain_map, residue.chain_id, "guidance epitope residue")
                if residue.chain_id in (self.guidance.movable_chains or []):
                    raise ValueError(
                        f"guidance epitope residue is on chain '{residue.chain_id}', which is also a movable chain"
                    )
                validate_epitope_residue(protein_sequences, residue)
        return self


def resolve_chain_map(sequences: list[Sequence]) -> dict[str, tuple[int, int]]:
    """Map each chain id to OpenDDE's (entity number, copy index) addressing.

    OpenDDE references chains by their 1-based position in `sequences` (the entity
    number) and a 1-based copy index within that entity. This API references chains by
    id instead, matching the other structure-prediction services, so this builds the
    translation and rejects duplicate ids along the way.
    """
    chain_map: dict[str, tuple[int, int]] = {}
    for entity_number, sequence in enumerate(sequences, start=1):
        _, entity = sequence.entity()
        ids = entity.id if isinstance(entity.id, list) else [entity.id]
        for copy_index, chain_id in enumerate(ids, start=1):
            if chain_id in chain_map:
                raise ValueError(f"duplicate chain id '{chain_id}' in sequences")
            chain_map[chain_id] = (entity_number, copy_index)
    return chain_map


def resolve_protein_sequences(sequences: list[Sequence]) -> dict[str, str]:
    """Map each protein chain id to its sequence, for checking residue references against."""
    protein_sequences: dict[str, str] = {}
    for sequence in sequences:
        if sequence.protein is None:
            continue
        ids = sequence.protein.id if isinstance(sequence.protein.id, list) else [sequence.protein.id]
        for chain_id in ids:
            protein_sequences[chain_id] = sequence.protein.sequence
    return protein_sequences


def validate_epitope_residue(protein_sequences: dict[str, str], residue: EpitopeResidue) -> None:
    """Check one epitope residue against the sequence of the chain it names.

    The position is always checked, and the amino acid only when the caller gave one.
    OpenDDE checks the amino acid too, but not until featurization, on the GPU.

    Args:
        protein_sequences: Protein chain ids mapped to their sequences.
        residue: The epitope residue to check.

    Raises:
        ValueError: If the position is past the end of the chain, or the amino acid
            does not match the one at that position.
    """
    sequence = protein_sequences.get(residue.chain_id)
    if sequence is None:  # not a protein chain, so there is no sequence to check against
        return
    if residue.residue > len(sequence):
        raise ValueError(
            f"guidance epitope residue {residue.residue} is past the end of chain "
            f"'{residue.chain_id}', which has {len(sequence)} residues"
        )
    found = sequence[residue.residue - 1]
    if residue.amino_acid is not None and residue.amino_acid.upper() != found:
        raise ValueError(
            f"guidance epitope residue {residue.residue} of chain '{residue.chain_id}' is "
            f"'{found}', not '{residue.amino_acid}'"
        )


def validate_chain_reference(chain_map: dict[str, tuple[int, int]], chain_id: str, location: str) -> None:
    """Validate that a referenced chain id was declared in `sequences`.

    Args:
        chain_map: Chain ids declared in the sequences, mapped to their OpenDDE addressing.
        chain_id: The chain id to validate.
        location: Where the reference appears, e.g. "guidance movable_chains", named in the error.

    Raises:
        ValueError: If the chain id was never declared.
    """
    if chain_id not in chain_map:
        raise ValueError(f"{location} references chain '{chain_id}', which is not declared in sequences")


def render_entity(entity_type: str, entity: Protein | Nucleic | Ligand | Ion) -> dict:
    """Render one entity into the object OpenDDE's `sequences` list expects.

    OpenDDE keys each entity by an AlphaFold-Server-style type name and takes a
    per-entity `count` with an explicit `id` list, so identical copies declared as a
    list of ids become one entity of that count. Modifications carry different field
    names for polymers versus nucleic acids, and both ligand and ion CCD codes are
    prefixed with `CCD_`, except an ion given as a bare code.
    """
    ids = entity.id if isinstance(entity.id, list) else [entity.id]
    spec: dict = {"count": len(ids), "id": ids}

    if entity_type == "protein":
        assert isinstance(entity, Protein)
        spec["sequence"] = entity.sequence
        if entity.modifications:
            spec["modifications"] = [
                {"ptmType": f"CCD_{m.ccd}", "ptmPosition": m.position} for m in entity.modifications
            ]
        return {"proteinChain": spec}
    if entity_type in ("dna", "rna"):
        assert isinstance(entity, Nucleic)
        spec["sequence"] = entity.sequence
        if entity.modifications:
            spec["modifications"] = [
                {"modificationType": f"CCD_{m.ccd}", "basePosition": m.position} for m in entity.modifications
            ]
        return {"dnaSequence" if entity_type == "dna" else "rnaSequence": spec}
    if entity_type == "ligand":
        assert isinstance(entity, Ligand)
        spec["ligand"] = entity.smiles if entity.smiles else f"CCD_{entity.ccd}"
        return {"ligand": spec}
    assert isinstance(entity, Ion)
    spec["ion"] = entity.ccd
    return {"ion": spec}


def render_atom_pair(atom1: Atom, atom2: Atom, chain_map: dict[str, tuple[int, int]]) -> dict:
    """Render two atoms into OpenDDE's entity-and-copy addressed pair form.

    Covalent bonds and guidance contacts use the same addressing, so both go through here.
    """
    spec: dict = {}
    for suffix, atom in (("1", atom1), ("2", atom2)):
        entity, copy = chain_map[atom.chain_id]
        spec[f"entity{suffix}"] = str(entity)
        spec[f"copy{suffix}"] = copy
        spec[f"position{suffix}"] = str(atom.residue)
        spec[f"atom{suffix}"] = atom.atom_name
    return spec


def render_selections(selections: list[Selection], chain_map: dict[str, tuple[int, int]]) -> list[dict]:
    """Render residue selections into OpenDDE's entity-addressed selector form."""
    rendered = []
    for selection in selections:
        entity, copy = chain_map[selection.chain_id]
        selector: dict = {"entity": entity, "copy": copy}
        if selection.positions is not None:
            selector["positions"] = selection.positions
        rendered.append(selector)
    return rendered


def render_distance_constraint(constraint: DistanceConstraint, chain_map: dict[str, tuple[int, int]]) -> dict:
    """Render the trained-embedder constraints into OpenDDE's `distance_constraint`."""
    spec: dict = {}
    if constraint.site:
        spec["site"] = [
            {
                "source": render_selections(entry.source, chain_map),
                "site": render_selections(entry.site, chain_map),
                "max_distance": entry.max_distance,
            }
            for entry in constraint.site
        ]
    if constraint.pair:
        spec["pair"] = [
            {
                "left": render_selections(entry.left, chain_map),
                "right": render_selections(entry.right, chain_map),
                "min_distance": entry.min_distance,
                "max_distance": entry.max_distance,
            }
            for entry in constraint.pair
        ]
    return spec


def render_guidance(guidance: Guidance, chain_map: dict[str, tuple[int, int]]) -> dict:
    """Render sampler steering into OpenDDE's `constraint` object."""
    spec: dict = {}
    if guidance.contacts:
        spec["contact"] = [
            {
                **render_atom_pair(contact.atom1, contact.atom2, chain_map),
                "min_distance": contact.min_distance,
                "max_distance": contact.max_distance,
            }
            for contact in guidance.contacts
        ]
    if guidance.movable_chains:
        spec["movable_chains"] = guidance.movable_chains
    if guidance.epitope:
        spec["epitope"] = {
            "residues": [
                {
                    "entity": str(chain_map[residue.chain_id][0]),
                    "copy": chain_map[residue.chain_id][1],
                    "position": str(residue.residue),
                    **({"residue": residue.amino_acid.upper()} if residue.amino_acid else {}),
                }
                for residue in guidance.epitope.residues
            ],
            "paratope": guidance.epitope.paratope,
            "min_fraction": guidance.epitope.min_fraction,
        }
    return spec


def render_opendde_spec(params: OpenDDEParams) -> list[dict]:
    """Render validated params into OpenDDE's input JSON, a list holding one job dict."""
    chain_map = resolve_chain_map(params.sequences)
    job: dict = {
        "name": OPENDDE_JOB_NAME,
        "sequences": [render_entity(*sequence.entity()) for sequence in params.sequences],
    }

    if params.covalent_bonds:
        job["covalent_bonds"] = [render_atom_pair(b.atom1, b.atom2, chain_map) for b in params.covalent_bonds]
    if params.distance_constraint:
        job["distance_constraint"] = render_distance_constraint(params.distance_constraint, chain_map)
    if params.guidance:
        job["constraint"] = render_guidance(params.guidance, chain_map)

    return [job]


def resolve_model(model: str) -> tuple[str, str | None]:
    """Return the OpenDDE model name and the checkpoint to load for it.

    Both v2 options run the same architecture and differ only in weights, so the design
    option is the v2 model pointed at its design-tuned checkpoint. The others load the
    model's default checkpoint, which needs no path.
    """
    if model == "opendde_v2_design":
        return "opendde_v2", f"{VOLUME_OPENDDE_CACHE}/checkpoint/{OPENDDE_DESIGN_CHECKPOINT}"
    return model, None


@app.function(
    name="opendde",
    image=opendde_image,
    gpu=OPENDDE_GPU,
    volumes={VOLUME_ROOT: volume},
    timeout=OPENDDE_TIMEOUT,
    max_containers=OPENDDE_MAX_CONTAINERS,
    scaledown_window=OPENDDE_SCALEDOWN_WINDOW,
)
def run(job_id: str, job_name: str | None, params: dict) -> None:
    """Predict a complex structure with OpenDDE and persist the output.

    The output directory holds one structure per seed and diffusion sample, each with a
    summary confidence JSON, plus a full per-atom confidence JSON when
    need_atom_confidence is set. Structures are written as mmCIF.

    Args:
        job_id: Unique id identifying the job.
        job_name: The caller's label for the job, recorded in the run log. None
            when the caller did not supply one.
        params: An OpenDDEParams dump, revalidated here so the container never
            trusts the payload it was handed.
    """
    logger.info(f"Starting opendde prediction: job={job_id}")
    started_at = datetime.now(UTC)
    job_command = ""
    stderr = ""

    try:
        job_params = OpenDDEParams.model_validate(params)
        opendde_spec = render_opendde_spec(job_params)
        model_name, checkpoint_path = resolve_model(job_params.model)

        if job_params.guidance and job_params.sampling_steps <= OPENDDE_GUIDANCE_MIN_STEPS:
            logger.warning(
                f"guidance with sampling_steps={job_params.sampling_steps}: only part of its schedule will run. "
                f"Use more than {OPENDDE_GUIDANCE_MIN_STEPS} steps, or the default of 200, for the full effect."
            )

        volume.reload()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            input_path = tmpdir / "input.json"
            input_path.write_text(json.dumps(opendde_spec, indent=2))
            output_dir = tmpdir / "output"

            cmd = [
                "opendde",
                "pred",
                "-i",
                str(input_path),
                "-o",
                str(output_dir),
                "-n",
                model_name,
                "-s",
                ",".join(str(seed) for seed in job_params.seeds),
                "-c",
                str(job_params.recycling_cycles),
                "-p",
                str(job_params.sampling_steps),
                "-e",
                str(job_params.num_samples),
                "-d",
                job_params.dtype,
                "--use_msa",
                str(job_params.use_msa),
                "--use_tfg_guidance",
                str(job_params.guidance is not None),
                "--need_atom_confidence",
                str(job_params.need_atom_confidence),
            ]
            if checkpoint_path:
                cmd += ["--load_checkpoint_path", checkpoint_path]
            job_command = " ".join(cmd)

            run_env = os.environ.copy()
            if job_params.use_msa:
                run_env[OPENDDE_MSA_SERVER_ENV] = OPENDDE_COLABFOLD_MSA_URL

            logger.info(f"Running: {job_command}")
            result = subprocess.run(cmd, capture_output=True, text=True, env=run_env)
            stderr = result.stderr

            if result.returncode != 0:
                logger.error(f"opendde stderr: {stderr}")
                raise RuntimeError(f"opendde pred exited with code {result.returncode}")

            persist_job_output(job_id, output_dir)

        log = format_run_log(job_id, job_name, "opendde", OPENDDE_SPEC, job_command, result.stdout, stderr, started_at)
        mark_job_complete(job_id, log)
        logger.info(f"Done: job={job_id}")
    except Exception as e:
        logger.error(f"Failed: job={job_id}: {e}")
        log = format_run_log(job_id, job_name, "opendde", OPENDDE_SPEC, job_command, str(e), stderr, started_at)
        mark_job_failed(job_id, log)
        raise
