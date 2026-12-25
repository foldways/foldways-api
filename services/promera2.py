import json
import logging
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import modal
from pydantic import Field, model_validator

from common.models import ServiceModel
from common.utils import format_run_log, mark_job_complete, mark_job_failed, persist_job_output
from config import PROMERA2_GPU, PROMERA2_MAX_CONTAINERS, PROMERA2_SCALEDOWN_WINDOW, PROMERA2_TIMEOUT
from constants import (
    PROMERA2_COMMIT,
    PROMERA2_CUDA_IMAGE,
    PROMERA2_DIR,
    PROMERA2_ESMC_DIR,
    PROMERA2_PYTHON,
    PROMERA2_REPO,
    PROMERA2_SPEC,
    PROMERA2_TINYPROT_CACHE,
    PROMERA2_UV_SPEC,
    PROMERA2_WEIGHTS_DIR,
    PYDANTIC_SPEC,
    PYTHON_3_12,
    SERVICE_SOURCES,
    VOLUME_ROOT,
)
from core import app, volume

logger = logging.getLogger(__name__)


promera2_image = (
    modal.Image.from_registry(PROMERA2_CUDA_IMAGE, add_python=PYTHON_3_12)
    .apt_install("git", "build-essential", "libgomp1")
    .pip_install(PROMERA2_UV_SPEC, PYDANTIC_SPEC)
    .run_commands(
        f"git clone {PROMERA2_REPO} {PROMERA2_DIR} && cd {PROMERA2_DIR} && git checkout {PROMERA2_COMMIT}",
        f"cd {PROMERA2_DIR} && uv sync --frozen --no-dev",
    )
    .env(
        {
            "TINYPROT_CACHE": PROMERA2_TINYPROT_CACHE,
            "PROMERA2_WEIGHTS": PROMERA2_WEIGHTS_DIR,
            "PROMERA2_ESMC_MODEL": PROMERA2_ESMC_DIR,
            "HF_HUB_OFFLINE": "1",
            "WANDB_MODE": "disabled",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_python_source(*SERVICE_SOURCES)
)


class Chain(ServiceModel):
    """One protein chain of a complex or target, as an amino-acid sequence."""

    sequence: str = Field(description="Amino-acid sequence in one-letter codes.", examples=["MKTAYIAKQR"])
    type: Literal["protein"] = Field(default="protein", description="Entity type. Only protein chains are supported.")


class FoldParams(ServiceModel):
    """Inputs for co-folding one complex from sequence."""

    chains: dict[str, Chain] = Field(
        description="Chains of the complex, keyed by chain id.", examples=[{"A": {"sequence": "MKTAYIAKQR"}}]
    )
    recycling_steps: int = Field(
        default=4, ge=1, description="Trunk iterations. More gives higher accuracy and runs slower."
    )
    diffusion_samples: int = Field(default=5, ge=1, description="Structures sampled per seed.")
    diffusion_steps: int = Field(
        default=200, ge=1, description="Diffusion denoising steps. More gives higher quality and runs slower."
    )
    num_seeds: int = Field(default=1, ge=1, description="Number of seeds. One trunk run per seed.")
    assert_msa: bool = Field(
        default=False,
        description="Require an MSA for each protein chain. Off runs single-sequence, which needs no MSA and "
        "lowers accuracy.",
    )


class DesignParams(ServiceModel):
    """Inputs for designing VHH nanobodies against a target."""

    target: dict[str, Chain] = Field(
        description="Target chains, keyed by chain id. Chain id 'B' is reserved for the designed nanobody.",
        examples=[{"A": {"sequence": "MKTAYIAKQR"}}],
    )
    hotspots: list[str] | None = Field(
        default=None,
        description="Target residues to focus the binder on, as '<chain>:<residue>' labels. Residues are numbered "
        "from one along each chain's sequence.",
        examples=[["A:35", "A:52"]],
    )
    num_designs: int = Field(default=1, ge=1, description="Number of nanobodies to design.")
    objective: Literal["cdr_iptm", "iptm"] = Field(
        default="cdr_iptm",
        description="Binding objective. cdr_iptm scores the CDR-to-target interface, iptm the whole nanobody.",
    )
    steps: int = Field(default=150, ge=1, description="Optimization steps per design.")
    epitope_mode: Literal["hotspot_restricted", "contact_nll", "contact_ce"] = Field(
        default="hotspot_restricted",
        description="How hotspots constrain the design. Used only when hotspots are set.",
    )
    save_structure: bool = Field(default=True, description="Save a predicted complex structure for each design.")

    @model_validator(mode="after")
    def reject_binder_chain(self):
        """Keep chain id 'B' free, since Promera-2 gives it to the designed nanobody."""
        if "B" in self.target:
            raise ValueError("chain id 'B' is reserved for the designed nanobody and cannot be a target chain")
        return self


class Promera2Params(ServiceModel):
    """Parameters for one Promera-2 run, either co-folding or nanobody design."""

    mode: Literal["fold", "design"] = Field(description="Which task to run.")
    fold: FoldParams | None = Field(default=None, description="Inputs for mode 'fold'.")
    design: DesignParams | None = Field(default=None, description="Inputs for mode 'design'.")

    @model_validator(mode="after")
    def require_matching_mode(self):
        """Require the sub-object for the chosen mode, and only that one."""
        selected = {"fold": self.fold, "design": self.design}
        if selected[self.mode] is None:
            raise ValueError(f"mode '{self.mode}' requires the '{self.mode}' object")
        for name, value in selected.items():
            if name != self.mode and value is not None:
                raise ValueError(f"mode '{self.mode}' must not set the '{name}' object")
        return self


@app.function(
    name="promera2",
    image=promera2_image,
    gpu=PROMERA2_GPU,
    volumes={VOLUME_ROOT: volume},
    timeout=PROMERA2_TIMEOUT,
    max_containers=PROMERA2_MAX_CONTAINERS,
    scaledown_window=PROMERA2_SCALEDOWN_WINDOW,
)
def run(job_id: str, job_name: str | None, params: dict) -> None:
    """Run Promera-2 co-folding or nanobody design and persist the output.

    Args:
        job_id: Unique id identifying the job.
        job_name: The caller's label for the job, recorded in the run log. None
            when the caller did not supply one.
        params: A Promera2Params dump, revalidated here so the container never
            trusts the payload it was handed.
    """
    logger.info(f"Starting promera2 job={job_id}")
    started_at = datetime.now(UTC)
    job_command = ""
    stderr = ""

    try:
        job_params = Promera2Params.model_validate(params)

        if job_params.mode == "fold":
            fold = job_params.fold
            assert fold is not None
            input_json = {cid: {"type": chain.type, "sequence": chain.sequence} for cid, chain in fold.chains.items()}
            overrides = [
                f"recycling_steps={fold.recycling_steps}",
                f"diffusion_samples={fold.diffusion_samples}",
                f"diffusion_steps={fold.diffusion_steps}",
                f"num_seeds={fold.num_seeds}",
                f"assert_msa={'true' if fold.assert_msa else 'false'}",
            ]
            summary = (
                f"Co-folded {len(fold.chains)} chain(s) with {fold.num_seeds} seed(s), "
                f"{fold.diffusion_samples} sample(s) each"
            )
        else:
            design = job_params.design
            assert design is not None
            target = {cid: {"type": chain.type, "sequence": chain.sequence} for cid, chain in design.target.items()}
            input_json = {"target": target, "hotspots": design.hotspots} if design.hotspots else target
            overrides = [
                f"sampling.num_designs={design.num_designs}",
                f"design.objective={design.objective}",
                f"design.steps={design.steps}",
                f"scoring.save_structure={'true' if design.save_structure else 'false'}",
            ]
            if design.hotspots:
                overrides.append(f"epitope.mode={design.epitope_mode}")
                if design.epitope_mode != "hotspot_restricted":
                    overrides.append("epitope.weight=0.5")
            summary = (
                f"Designed {design.num_designs} nanobody candidate(s) against {len(design.target)} target chain(s)"
            )

        volume.reload()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            input_dir = tmpdir / "input"
            input_dir.mkdir()
            output_dir = tmpdir / "output"
            (input_dir / "input.json").write_text(json.dumps(input_json))

            cmd = [
                PROMERA2_PYTHON,
                "-m",
                "promera2",
                job_params.mode,
                f"input={input_dir}",
                f"output={output_dir}",
                *overrides,
            ]
            job_command = " ".join(cmd)

            logger.info(f"Running: {job_command}")
            result = subprocess.run(cmd, capture_output=True, text=True)
            stderr = result.stderr

            if result.returncode != 0:
                logger.error(f"promera2 stderr: {stderr}")
                raise RuntimeError(f"promera2 {job_params.mode} exited with code {result.returncode}")

            persist_job_output(job_id, output_dir)

        log = format_run_log(job_id, job_name, "promera2", PROMERA2_SPEC, job_command, summary, stderr, started_at)
        mark_job_complete(job_id, log)
        logger.info(f"Done: job={job_id}")
    except Exception as e:
        logger.error(f"Failed: job={job_id}: {e}")
        log = format_run_log(job_id, job_name, "promera2", PROMERA2_SPEC, job_command, str(e), stderr, started_at)
        mark_job_failed(job_id, log)
        raise
