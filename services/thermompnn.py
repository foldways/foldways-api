import csv
import logging
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import modal
from pydantic import Field

from common.models import ServiceModel
from common.utils import format_run_log, mark_job_complete, mark_job_failed, persist_job_output
from config import THERMOMPNN_GPU, THERMOMPNN_MAX_CONTAINERS, THERMOMPNN_SCALEDOWN_WINDOW, THERMOMPNN_TIMEOUT
from constants import (
    PYDANTIC_SPEC,
    PYTHON_3_12,
    SERVICE_SOURCES,
    THERMOMPNN_COMMIT,
    THERMOMPNN_DIR,
    THERMOMPNN_MODEL_PATH,
    THERMOMPNN_REPO,
    THERMOMPNN_SPEC,
    VOLUME_ROOT,
)
from core import app, volume

logger = logging.getLogger(__name__)


thermompnn_image = (
    modal.Image.debian_slim(python_version=PYTHON_3_12)
    .apt_install("git")
    .pip_install(
        "torch",
        "pytorch-lightning<3.0.0",
        "torchmetrics<2.0.0",
        "biopython",
        "omegaconf",
        "pandas",
        "numpy",
        "tqdm",
        "joblib",
        "wandb",
        PYDANTIC_SPEC,
    )
    .env({"WANDB_MODE": "disabled"})
    .run_commands(
        f"git clone {THERMOMPNN_REPO} {THERMOMPNN_DIR}",
        f"cd {THERMOMPNN_DIR} && git checkout {THERMOMPNN_COMMIT}",
        f'printf \'platform:\\n  accel: "gpu"\\n  thermompnn_dir: "{THERMOMPNN_DIR}"\\n\' > {THERMOMPNN_DIR}/local.yaml',
    )
    .add_local_python_source(*SERVICE_SOURCES)
)


class ThermoMPNNParams(ServiceModel):
    """Parameters for predicting point-mutation stability changes with ThermoMPNN."""

    pdb: str = Field(description="Inline PDB content of the structure to run mutagenesis on.")
    chains: list[str] = Field(
        min_length=1,
        description="Chains in the PDB to run site-saturation mutagenesis on.",
        examples=[["A"], ["A", "B"]],
    )


def load_thermompnn_model():
    """Load the ThermoMPNN model once, building the config as custom_inference.py does."""
    import torch  # pyright: ignore[reportMissingImports]
    from omegaconf import OmegaConf  # pyright: ignore[reportMissingImports]
    from thermompnn_benchmarking import get_trained_model  # pyright: ignore[reportMissingImports]

    config = {
        "training": {"num_workers": 8, "learn_rate": 0.001, "epochs": 100, "lr_schedule": True},
        "model": {
            "hidden_dims": [64, 32],
            "subtract_mut": True,
            "num_final_layers": 2,
            "freeze_weights": True,
            "load_pretrained": True,
            "lightattn": True,
            "lr_schedule": True,
        },
    }
    local_config = OmegaConf.load(f"{THERMOMPNN_DIR}/local.yaml")
    merged_config = OmegaConf.merge(local_config, OmegaConf.create(config))
    merged_config.platform.thermompnn_dir = THERMOMPNN_DIR

    model = get_trained_model(model_name=THERMOMPNN_MODEL_PATH, config=merged_config, override_custom=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.eval().to(device)


def score_chain(model, pdb_path: str, chain: str) -> list[dict]:
    """Score every single substitution on one chain, one result row per substitution."""
    import torch  # pyright: ignore[reportMissingImports]
    from datasets import Mutation  # pyright: ignore[reportMissingImports]
    from protein_mpnn_utils import alt_parse_PDB  # pyright: ignore[reportMissingImports]
    from SSM import get_ssm_mutations  # pyright: ignore[reportMissingImports]

    parsed = alt_parse_PDB(pdb_path, chain)
    mutation_list = get_ssm_mutations(parsed[0])
    mutations = []
    for code in mutation_list:
        if code is None:
            mutations.append(None)
            continue
        code = code.strip()
        wildtype, position, mutant = code[0], int(code[1:-1]), code[-1]
        mutations.append(
            Mutation(position=position, wildtype=wildtype, mutation=mutant, ddG=None, pdb=parsed[0]["name"])
        )

    with torch.no_grad():
        predictions, _ = model(parsed, mutations)

    rows = []
    for mutation, prediction in zip(mutations, predictions):
        if mutation is not None:
            rows.append(
                {
                    "ddG_pred": prediction["ddG"].cpu().item(),
                    "position": mutation.position,
                    "wildtype": mutation.wildtype,
                    "mutation": mutation.mutation,
                    "pdb": mutation.pdb.strip(".pdb"),
                    "chain": chain,
                }
            )
    return rows


def get_protein_chains(pdb_path: str) -> list[str]:
    """Return the IDs of the protein chains in a PDB, in file order."""
    from Bio.PDB.PDBParser import PDBParser
    from Bio.PDB.Polypeptide import is_aa

    structure = PDBParser(QUIET=True).get_structure("", pdb_path)
    return [
        chain.id
        for chain in structure[0]  # pyright: ignore[reportOptionalSubscript]
        if any(is_aa(residue, standard=True) for residue in chain)
    ]


@app.function(
    name="thermompnn",
    image=thermompnn_image,
    gpu=THERMOMPNN_GPU,
    volumes={VOLUME_ROOT: volume},
    timeout=THERMOMPNN_TIMEOUT,
    max_containers=THERMOMPNN_MAX_CONTAINERS,
    scaledown_window=THERMOMPNN_SCALEDOWN_WINDOW,
)
def run(job_id: str, job_name: str | None, params: dict) -> None:
    """Predict point-mutation stability changes with ThermoMPNN and persist the output.

    The output directory holds predictions.csv, one row per single
    substitution with its predicted ddG and the chain it belongs to. The model is
    loaded once and each requested chain is scored in turn.

    Args:
        job_id: Unique id identifying the job.
        job_name: The caller's label for the job, recorded in the run log. None
            when the caller did not supply one.
        params: A ThermoMPNNParams dump, revalidated here so the container never
            trusts the payload it was handed.
    """
    logger.info(f"Starting thermompnn job={job_id}")
    started_at = datetime.now(UTC)
    stderr = ""

    try:
        job_params = ThermoMPNNParams.model_validate(params)
        sys.path.insert(0, THERMOMPNN_DIR)
        sys.path.insert(0, f"{THERMOMPNN_DIR}/analysis")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            pdb_path = tmpdir / "input.pdb"
            pdb_path.write_text(job_params.pdb)
            output_dir = tmpdir / "output"
            output_dir.mkdir()

            protein_chains = get_protein_chains(str(pdb_path))
            unknown = [chain for chain in job_params.chains if chain not in protein_chains]
            if unknown:
                raise ValueError(f"Requested chain(s) {unknown} are not protein chains in the structure.")

            model = load_thermompnn_model()
            rows = []
            for chain in job_params.chains:
                rows.extend(score_chain(model, str(pdb_path), chain))

            csv_path = output_dir / "predictions.csv"
            with csv_path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    ["", "Model", "Dataset", "ddG_pred", "position", "wildtype", "mutation", "pdb", "chain"]
                )
                for index, row in enumerate(rows):
                    writer.writerow(
                        [
                            index,
                            "ThermoMPNN",
                            "input",
                            row["ddG_pred"],
                            row["position"],
                            row["wildtype"],
                            row["mutation"],
                            row["pdb"],
                            row["chain"],
                        ]
                    )

            persist_job_output(job_id, output_dir)

        summary = (
            f"Scored {len(rows)} substitution(s) across {len(job_params.chains)} "
            f"chain(s): {', '.join(job_params.chains)}"
        )
        log = format_run_log(job_id, job_name, "thermompnn", THERMOMPNN_SPEC, "", summary, stderr, started_at)
        mark_job_complete(job_id, log)
        logger.info(f"Done: job={job_id}")
    except Exception as e:
        logger.error(f"Failed: job={job_id}: {e}")
        log = format_run_log(job_id, job_name, "thermompnn", THERMOMPNN_SPEC, "", str(e), stderr, started_at)
        mark_job_failed(job_id, log)
        raise
