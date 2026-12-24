import json
import logging
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import modal
from pydantic import BaseModel, Field, model_validator

from common.models import ServiceModel
from common.utils import (
    format_run_log,
    mark_job_complete,
    mark_job_failed,
    persist_job_output,
    validate_protein_sequence,
)
from config import (
    PROTEIN_PROPERTIES_GPU,
    PROTEIN_PROPERTIES_MAX_CONTAINERS,
    PROTEIN_PROPERTIES_SCALEDOWN_WINDOW,
    PROTEIN_PROPERTIES_TIMEOUT,
)
from constants import (
    BIOPYTHON_SPEC,
    BOMAN_TRANSFER_ENERGY,
    PYDANTIC_SPEC,
    PYTHON_3_12,
    SERVICE_SOURCES,
    VOLUME_ROOT,
)
from core import app, volume

logger = logging.getLogger(__name__)


protein_properties_image = (
    modal.Image.debian_slim(python_version=PYTHON_3_12)
    .uv_pip_install(BIOPYTHON_SPEC, PYDANTIC_SPEC)
    .add_local_python_source(*SERVICE_SOURCES)
)


class ProteinPropertiesParams(ServiceModel):
    """Parameters for scoring one protein, given as its sequences."""

    sequences: list[str] = Field(
        min_length=1,
        description="The protein's sequences in one-letter codes, one for a monomer and several for a complex.",
        examples=[["ACDEFGHIKL", "MNPQRSTVWY"]],
    )

    @model_validator(mode="after")
    def check_sequences(self):
        """Reject any sequence that is empty or has non-standard amino-acid codes."""
        for sequence in self.sequences:
            validate_protein_sequence(sequence)
        return self


class BaseProperties(BaseModel):
    """Sequence-derived properties shared by one sequence and the protein aggregate."""

    # Physicochemical
    molecular_weight: float
    molecular_weight_monoisotopic: float
    isoelectric_point: float
    net_charge_ph7_4: float  # net charge at physiological pH 7.4
    kyte_doolittle_avg_hydropathy: float
    instability_index: float
    aliphatic_index: float
    boman_index: float
    extinction_coeff_reduced: int
    aa_frac_charged: float
    aa_frac_aromatic: float
    aa_frac_hydrophobic: float

    # Chemical liabilities
    deamidation_sites: int  # N[GS]
    isomerization_sites: int  # D[GSTH]
    oxidation_met_sites: int  # M
    oxidation_trp_sites: int  # W
    nglyc_sequons: int  # N[^P][ST]
    protease_sites: int  # a small motif set
    cysteine_count: int


class SequenceProperties(BaseProperties):
    """Properties for one sequence."""

    length: int


class ProteinProperties(BaseProperties):
    """Properties aggregated over the protein."""


def calculate_aliphatic_index(seq: str) -> float:
    """Ikai aliphatic index. AI = mole%Ala + 2.9*mole%Val + 3.9*(mole%Ile + mole%Leu)."""
    n = len(seq)
    mole_pct = {aa: 100.0 * seq.count(aa) / n for aa in ("A", "V", "I", "L")}
    return mole_pct["A"] + 2.9 * mole_pct["V"] + 3.9 * (mole_pct["I"] + mole_pct["L"])


def calculate_boman_index(seq: str) -> float:
    """Boman index, the mean protein-binding potential (Boman 2003)."""
    return -sum(BOMAN_TRANSFER_ENERGY[aa] for aa in seq) / len(seq)


def calculate_liabilities(seq: str) -> dict:
    """Count chemical and structural liability motifs in the sequence."""
    motifs = {
        "deamidation_sites": r"N[GS]",
        "isomerization_sites": r"D[GSTH]",
        "nglyc_sequons": r"N[^P][ST]",
        "protease_sites": r"DP",
    }
    counts = {name: len(re.findall(rf"(?=({pattern}))", seq)) for name, pattern in motifs.items()}
    counts["oxidation_met_sites"] = seq.count("M")
    counts["oxidation_trp_sites"] = seq.count("W")
    return counts


def score_sequence(seq: str) -> SequenceProperties:
    """Compute every property for one sequence."""
    from Bio.SeqUtils.ProtParam import ProteinAnalysis  # pyright: ignore[reportMissingImports]

    analysis = ProteinAnalysis(seq)
    mono = ProteinAnalysis(seq, monoisotopic=True)
    percent = analysis.amino_acids_percent
    counts = analysis.count_amino_acids()

    charged_aa = ("D", "E", "K", "R")
    aromatic_aa = ("F", "W", "Y")
    hydrophobic_aa = ("A", "C", "F", "I", "L", "M", "V", "W")

    return SequenceProperties(
        length=len(seq),
        molecular_weight=analysis.molecular_weight(),
        molecular_weight_monoisotopic=mono.molecular_weight(),
        isoelectric_point=analysis.isoelectric_point(),
        net_charge_ph7_4=analysis.charge_at_pH(7.4),
        kyte_doolittle_avg_hydropathy=analysis.gravy(),
        instability_index=analysis.instability_index(),
        aliphatic_index=calculate_aliphatic_index(seq),
        boman_index=calculate_boman_index(seq),
        extinction_coeff_reduced=int(analysis.molar_extinction_coefficient()[0]),
        aa_frac_charged=sum(percent[a] for a in charged_aa) / 100,
        aa_frac_aromatic=sum(percent[a] for a in aromatic_aa) / 100,
        aa_frac_hydrophobic=sum(percent[a] for a in hydrophobic_aa) / 100,
        **calculate_liabilities(seq),
        cysteine_count=counts["C"],
    )


def aggregate_sequence_properties(
    sequences: list[str], sequence_properties: list[SequenceProperties]
) -> ProteinProperties:
    """Combine the per-sequence properties into the protein-level aggregate."""
    from Bio.SeqUtils.ProtParam import ProteinAnalysis  # pyright: ignore[reportMissingImports]

    total_len = sum(s.length for s in sequence_properties)

    def wmean(attr: str) -> float:
        return sum(getattr(s, attr) * s.length for s in sequence_properties) / total_len

    return ProteinProperties(
        molecular_weight=sum(s.molecular_weight for s in sequence_properties),
        molecular_weight_monoisotopic=sum(s.molecular_weight_monoisotopic for s in sequence_properties),
        isoelectric_point=ProteinAnalysis("".join(sequences)).isoelectric_point(),
        net_charge_ph7_4=sum(s.net_charge_ph7_4 for s in sequence_properties),
        kyte_doolittle_avg_hydropathy=wmean("kyte_doolittle_avg_hydropathy"),
        instability_index=wmean("instability_index"),
        aliphatic_index=wmean("aliphatic_index"),
        boman_index=wmean("boman_index"),
        extinction_coeff_reduced=sum(s.extinction_coeff_reduced for s in sequence_properties),
        aa_frac_charged=wmean("aa_frac_charged"),
        aa_frac_aromatic=wmean("aa_frac_aromatic"),
        aa_frac_hydrophobic=wmean("aa_frac_hydrophobic"),
        deamidation_sites=sum(s.deamidation_sites for s in sequence_properties),
        isomerization_sites=sum(s.isomerization_sites for s in sequence_properties),
        oxidation_met_sites=sum(s.oxidation_met_sites for s in sequence_properties),
        oxidation_trp_sites=sum(s.oxidation_trp_sites for s in sequence_properties),
        nglyc_sequons=sum(s.nglyc_sequons for s in sequence_properties),
        protease_sites=sum(s.protease_sites for s in sequence_properties),
        cysteine_count=sum(s.cysteine_count for s in sequence_properties),
    )


@app.function(
    name="protein_properties",
    image=protein_properties_image,
    gpu=PROTEIN_PROPERTIES_GPU,
    volumes={VOLUME_ROOT: volume},
    timeout=PROTEIN_PROPERTIES_TIMEOUT,
    max_containers=PROTEIN_PROPERTIES_MAX_CONTAINERS,
    scaledown_window=PROTEIN_PROPERTIES_SCALEDOWN_WINDOW,
)
def run(job_id: str, job_name: str | None, params: dict) -> None:
    """Score the protein and persist the result.

    Args:
        job_id: Unique id identifying the job.
        job_name: The caller's label for the job, recorded in the run log. None
            when the caller did not supply one.
        params: A ProteinPropertiesParams dump, revalidated here so the
            container never trusts the payload it was handed.
    """
    import importlib.metadata

    logger.info(f"Starting protein_properties job={job_id}")
    started_at = datetime.now(UTC)

    try:
        job_params = ProteinPropertiesParams.model_validate(params)

        sequence_properties = [score_sequence(seq) for seq in job_params.sequences]
        result = aggregate_sequence_properties(job_params.sequences, sequence_properties)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "output"
            output_dir.mkdir()
            (output_dir / "scores.json").write_text(json.dumps(result.model_dump(), indent=2))
            metadata = {
                "n_sequences": len(job_params.sequences),
                "biopython_version": importlib.metadata.version("biopython"),
            }
            (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
            persist_job_output(job_id, output_dir)

        summary = f"Scored a protein with {len(job_params.sequences)} sequence(s)"
        log = format_run_log(job_id, job_name, "protein_properties", BIOPYTHON_SPEC, "", summary, "", started_at)
        mark_job_complete(job_id, log)
        logger.info(f"Done: job={job_id}")
    except Exception as e:
        logger.error(f"Failed: job={job_id}: {e}")
        log = format_run_log(job_id, job_name, "protein_properties", BIOPYTHON_SPEC, "", str(e), "", started_at)
        mark_job_failed(job_id, log)
        raise
