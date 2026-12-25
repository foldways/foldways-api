APP_NAME = "foldways"
API_VERSION = "0.27.0"
ROUTE_PREFIX = ""
LOCAL_MOCKS_DIR = "mocks"
MOCK_OUTPUT_DIR = "output"
MOCK_REQUEST_FILE = "request.json"
SERVICE_SOURCES = ("config", "constants", "core", "services", "common")
API_SOURCES = SERVICE_SOURCES + ("api",)

FOLDWAYS_TOML_CONFIG_FILENAME = "foldways.toml"
FOLDWAYS_TOML_CONFIG_REMOTE_PATH = f"/root/{FOLDWAYS_TOML_CONFIG_FILENAME}"

# Modal volume config
VOLUME_NAME = "foldways-data"
VOLUME_ROOT = "/data"
VOLUME_OUTPUTS_DIR = f"{VOLUME_ROOT}/outputs"
VOLUME_JOBS_DIR = f"{VOLUME_ROOT}/jobs"
VOLUME_MOCKS_SUBDIR = "mocks"
VOLUME_MOCKS_DIR = f"{VOLUME_ROOT}/{VOLUME_MOCKS_SUBDIR}"
VOLUME_BOLTZ2_CACHE = f"{VOLUME_ROOT}/boltz2_cache"
VOLUME_ESMC_CACHE = f"{VOLUME_ROOT}/esmc_cache"
VOLUME_ESMFOLD2_CACHE = f"{VOLUME_ROOT}/esmfold2_cache"
VOLUME_ESM3_CACHE = f"{VOLUME_ROOT}/esm3_cache"
VOLUME_BOLTZGEN_CACHE = f"{VOLUME_ROOT}/boltzgen_cache"
VOLUME_PROTEINMPNN_CACHE = f"{VOLUME_ROOT}/proteinmpnn_cache"
VOLUME_LIGANDMPNN_CACHE = f"{VOLUME_ROOT}/ligandmpnn_cache"
VOLUME_SOLUBLEMPNN_CACHE = f"{VOLUME_ROOT}/solublempnn_cache"
VOLUME_BINDCRAFT_CACHE = f"{VOLUME_ROOT}/bindcraft_cache"
VOLUME_BINDCRAFT2_CACHE = f"{VOLUME_ROOT}/bindcraft2_cache"
VOLUME_CHAI_CACHE = f"{VOLUME_ROOT}/chai_cache"
VOLUME_VESM_CACHE = f"{VOLUME_ROOT}/vesm_cache"
VOLUME_INTELLIFOLD_CACHE = f"{VOLUME_ROOT}/intellifold_cache"
VOLUME_IMMUNEBUILDER_CACHE = f"{VOLUME_ROOT}/immunebuilder_cache"
VOLUME_PROTENIX_CACHE = f"{VOLUME_ROOT}/protenix_cache"
VOLUME_BIOEMU2_CACHE = f"{VOLUME_ROOT}/bioemu2_cache"
VOLUME_OPENDDE_CACHE = f"{VOLUME_ROOT}/opendde_cache"
VOLUME_PROMERA2_CACHE = f"{VOLUME_ROOT}/promera2_cache"

# Modal job config
JOB_COMPLETE_MARKER = "job.log"
JOB_ERROR_MARKER = "error.log"

# Image dependency pins
FASTAPI_SPEC = "fastapi>=0.139.2,<0.140.0"
PYDANTIC_SPEC = "pydantic>=2.13.4,<3.0.0"
MCP_SPEC = "mcp>=2.3.0,<3.0.0"

# MCP config
MCP_MAX_READ_BYTES = 200_000
MCP_SERVER_INSTRUCTIONS = """\
Foldways runs protein engineering tools such as structure prediction, inverse folding, and binder design.
Call list_services to see what is deployed, then get_service for the params a service takes.
Submit with submit_job, or submit_batch to run one service over many param sets.
Jobs run in the background and can take minutes to hours, so check on them with get_job or get_batch.
When a job is complete, call list_job_files and give the user its download_command, so they can download the
results. Also give its download_url as a clickable link, unless the download_command has Modal auth headers,
since the link then won't open in a browser. read_job_file reads one text output for review.
Stopping and deleting cannot be undone, so confirm with the user first."""

# Modal function config
MAX_CONTAINERS = 5
PYTHON_3_10 = "3.10"
PYTHON_3_11 = "3.11"
PYTHON_3_12 = "3.12"
MINUTES_1 = 1 * 60
MINUTES_10 = 10 * 60
MINUTES_15 = 15 * 60
MINUTES_20 = 20 * 60
MINUTES_30 = 30 * 60
MINUTES_40 = 40 * 60
MINUTES_60 = 60 * 60
HOURS_6 = 6 * 60 * 60

# Modal GPU types
GPU_T4 = "T4"
GPU_L4 = "L4"
GPU_A10G = "A10G"
GPU_L40S = "L40S"
GPU_A100 = "A100"
GPU_A100_40GB = "A100-40GB"
GPU_A100_80GB = "A100-80GB"
GPU_RTX_PRO_6000 = "RTX-PRO-6000"
GPU_H100 = "H100"
GPU_H200 = "H200"
GPU_B200 = "B200"

TERM_DISPLAY_NAMES = {
    "aa": "AA",
    "ccd": "CCD",
    "cif": "CIF",
    "diffn": "diffusion",
    "dna": "DNA",
    "dtype": "data type",
    "esm": "ESM",
    "fasta": "FASTA",
    "hetatm": "HETATM",
    "id": "ID",
    "ids": "IDs",
    "iptm": "ipTM",
    "ipsae": "ipSAE",
    "iters": "iterations",
    "mods": "modifications",
    "msa": "MSA",
    "mw": "MW",
    "num": "number of",
    "pae": "PAE",
    "pdb": "PDB",
    "pde": "PDE",
    "pdockq": "pDockQ",
    "plddt": "pLDDT",
    "ptm": "pTM",
    "res": "residue",
    "rmsd": "RMSD",
    "rna": "RNA",
    "smiles": "SMILES",
    "url": "URL",
}

# Boltz-2
BOLTZ2_SPEC = "boltz==2.1.1"
BOLTZ2_WEIGHTS_REPO = "boltz-community/boltz-2"
BOLTZ2_WEIGHTS_REVISION = "6fdef46d763fee7fbb83ca5501ccceff43b85607"

# ESM
ESM_COMMIT_HASH = "0e49787c701f63416d39b0007a2ee4269e740620"  # v3.5.1
ESM_SPEC = f"esm @ git+https://github.com/Biohub/esm.git@{ESM_COMMIT_HASH}"
ESMC_SPEC = ESM_SPEC
ESMC_300M_WEIGHTS_REPO = "biohub/esmc-300m-2024-12"
ESMC_600M_WEIGHTS_REPO = "biohub/ESMC-600M"
ESMC_600M_WEIGHTS_REVISION = "45ba85f9664ac065e37fe130fae1ecf43ba92b01"
ESMFOLD2_WEIGHTS_REPO = "biohub/ESMFold2"
ESMFOLD2_WEIGHTS_REVISION = "8fc3ff471022fdce52c77030685eb775de0c00a3"
ESMFOLD2_ESM_SPEC = ESM_SPEC
ESMFOLD2_LM_REPO = "biohub/ESMC-6B"
ESMFOLD2_LM_REVISION = "45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a"
ESM3_SPEC = ESM_SPEC
ESM3_WEIGHTS_REPO = "biohub/esm3-sm-open-v1"
ESM3_WEIGHTS_REVISION = "47f0545b2b6daf26a93439a3cd610f4f7f3d5478"
ESM3_MODEL_NAME = "esm3-sm-open-v1"

# BoltzGen
BOLTZGEN_SPEC = "boltzgen==0.3.2"
BOLTZGEN_MODEL_REPO = "boltzgen/boltzgen-1"
BOLTZGEN_MODEL_REVISION = "c1be29e1f82ffcc72264f64b993c43fb4e0d17f0"
BOLTZGEN_DATA_REPO = "boltzgen/inference-data"
BOLTZGEN_DATA_REVISION = "c3d36fd276e9caf098c75d4113c6d5eb320b1a4c"

# LigandMPNN
LIGANDMPNN_REPO = "https://github.com/dauparas/LigandMPNN.git"
LIGANDMPNN_COMMIT = "26ec57ac976ade5379920dbd43c7f97a91cf82de"
LIGANDMPNN_DIR = "/opt/LigandMPNN"
PROTEINMPNN_SPEC = f"LigandMPNN@{LIGANDMPNN_COMMIT}"
LIGANDMPNN_SPEC = f"LigandMPNN@{LIGANDMPNN_COMMIT}"
SOLUBLEMPNN_SPEC = f"LigandMPNN@{LIGANDMPNN_COMMIT}"
PROTEINMPNN_WEIGHTS_URL = "https://files.ipd.uw.edu/pub/ligandmpnn"
PROTEINMPNN_CHECKPOINTS = (
    "proteinmpnn_v_48_002.pt",
    "proteinmpnn_v_48_010.pt",
    "proteinmpnn_v_48_020.pt",
    "proteinmpnn_v_48_030.pt",
)
LIGANDMPNN_SC_CHECKPOINT = "ligandmpnn_sc_v_32_002_16.pt"
LIGANDMPNN_CHECKPOINTS = (
    "ligandmpnn_v_32_005_25.pt",
    "ligandmpnn_v_32_010_25.pt",
    "ligandmpnn_v_32_020_25.pt",
    "ligandmpnn_v_32_030_25.pt",
)
SOLUBLEMPNN_CHECKPOINTS = (
    "solublempnn_v_48_002.pt",
    "solublempnn_v_48_010.pt",
    "solublempnn_v_48_020.pt",
    "solublempnn_v_48_030.pt",
)

# Chai-1
CHAI_COMMIT = "c691da74d6f348b19bc9f931abe95d66d0b88e78"
CHAI_SPEC = f"chai_lab @ git+https://github.com/chaidiscovery/chai-lab.git@{CHAI_COMMIT}"
CHAI_ASSETS_URL = "https://chaiassets.com/chai1-inference-depencencies"
CHAI_CACHE_FILES = (
    "models_v2/feature_embedding.pt",
    "models_v2/bond_loss_input_proj.pt",
    "models_v2/token_embedder.pt",
    "models_v2/trunk.pt",
    "models_v2/diffusion_module.pt",
    "models_v2/confidence_head.pt",
    "conformers_v1.apkl",
)

CHAI_ESM_URL_PATH = "esm2/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt"
CHAI_ESM_CACHE_PATH = "esm/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt"

# ThermoMPNN
THERMOMPNN_REPO = "https://github.com/Kuhlman-Lab/ThermoMPNN.git"
THERMOMPNN_COMMIT = "370f76ec62bd929f7425e311d8df04a0d094990f"
THERMOMPNN_DIR = "/opt/ThermoMPNN"
THERMOMPNN_SPEC = f"ThermoMPNN@{THERMOMPNN_COMMIT}"
THERMOMPNN_MODEL_PATH = f"{THERMOMPNN_DIR}/models/thermoMPNN_default.pt"

# VESM
VESM_COMMIT = "86d8bc78c589a8dd7cbb5feafea11580698981a2"
VESM_SPEC = f"vesm@{VESM_COMMIT}"
VESM_TORCH_SPEC = "torch==2.3.0"
VESM_TRANSFORMERS_SPEC = "transformers==4.41.1"
VESM_NUMPY_SPEC = "numpy<2"
VESM_WEIGHTS_REPO = "ntranoslab/vesm"
VESM_WEIGHTS_REVISION = "946749efe0c5bda4693884092df3a73c542752f3"
VESM_MODELS = {
    "VESM_35M": "facebook/esm2_t12_35M_UR50D",
    "VESM_150M": "facebook/esm2_t30_150M_UR50D",
    "VESM_650M": "facebook/esm2_t33_650M_UR50D",
    "VESM_3B": "facebook/esm2_t36_3B_UR50D",
}
VESM_BASE_REVISIONS = {
    "facebook/esm2_t12_35M_UR50D": "6fbf070e65b0b7291e7bbcd451118c216cff79d8",
    "facebook/esm2_t30_150M_UR50D": "a695f6045e2e32885fa60af20c13cb35398ce30c",
    "facebook/esm2_t33_650M_UR50D": "08e4846e537177426273712802403f7ba8261b6c",
    "facebook/esm2_t36_3B_UR50D": "476b639933c8baad5ad09a60ac1a87f987b656fc",
}
VESM_MODEL_WINDOW = 1022

INTELLIFOLD_SPEC = "intellifold==2.0.2"
INTELLIFOLD_WEIGHTS_REPO = "intelligenAI/intellifold"
INTELLIFOLD_CCD_FILE = "ccd_v2.pkl"
INTELLIFOLD_CHECKPOINTS = (
    "intellifold_v2_flash.pt",
    "intellifold_v2.pt",
    "intellifold_v0.1.0.pt",
)
INTELLIFOLD_DATA_FILES = (
    "unique_protein_sequences.fasta",
    "unique_nucleic_acid_sequences.fasta",
    "protein_id_groups.json",
    "nucleic_acid_id_groups.json",
)

# ImmuneBuilder
IMMUNEBUILDER_SPEC = "ImmuneBuilder==1.2"
IMMUNEBUILDER_ZENODO_BASE = "https://zenodo.org/records"
IMMUNEBUILDER_AB_NB_RECORD = "7258553"  # antibody and nanobody weights
IMMUNEBUILDER_TCR_RECORD = "10892159"  # default TCRBuilder2+ weights
IMMUNEBUILDER_WEIGHTS_URL = "https://github.com/foldways/foldways-api/releases/download/immunebuilder-weights-v1"
IMMUNEBUILDER_WEIGHTS = (
    "antibody_model_1",
    "antibody_model_2",
    "antibody_model_3",
    "antibody_model_4",
    "nanobody_model_1",
    "nanobody_model_2",
    "nanobody_model_3",
    "nanobody_model_4",
    "tcr_model_1",
    "tcr_model_2",
    "tcr_model_3",
    "tcr_model_4",
)

# Protenix
PROTENIX_SPEC = "protenix==2.0.0"
PROTENIX_ROOT_ENV = "PROTENIX_ROOT_DIR"
PROTENIX_DOWNLOAD_URL = "https://protenix.tos-cn-beijing.volces.com"
PROTENIX_CUDA_IMAGE = "nvidia/cuda:12.6.3-devel-ubuntu22.04"
PROTENIX_CUDA_ARCH = "8.0;9.0"
PROTENIX_MSA_SERVER_ENV = "MMSEQS_SERVICE_HOST_URL"
PROTENIX_COLABFOLD_MSA_URL = "https://api.colabfold.com"
PROTENIX_MODELS = (
    "protenix_base_default_v1.0.0",
    "protenix_mini_default_v0.5.0",
)
PROTENIX_CACHE_FILES = (
    "components.cif",
    "components.cif.rdkit_mol.pkl",
    "clusters-by-entity-40.txt",
    "obsolete_release_date.csv",
)

# OpenDDE
OPENDDE_SPEC = "opendde[gpu]==2.0.0"
OPENDDE_CUDA_IMAGE = "nvidia/cuda:13.0.1-base-ubuntu24.04"
OPENDDE_ROOT_ENV = "OPENDDE_ROOT_DIR"
OPENDDE_MSA_SERVER_ENV = "MMSEQS_SERVICE_HOST_URL"
OPENDDE_COLABFOLD_MSA_URL = "https://api.colabfold.com"
OPENDDE_HF_REVISION = "e37b53cd1a703bb96a51daa48981126721768369"
OPENDDE_DOWNLOAD_URL = f"https://huggingface.co/aurekaresearch/OpenDDE/resolve/{OPENDDE_HF_REVISION}"
OPENDDE_CHECKPOINTS = {
    "checkpoints/v2/opendde_v2.pt": "opendde_v2.pt",
    "checkpoints/v2/opendde_v2_co.pt": "opendde_v2_co.pt",
    "checkpoints/v1/opendde.pt": "opendde.pt",
}
OPENDDE_ABAG_CHECKPOINT = "checkpoints/v1/opendde_abag.pt"
OPENDDE_CACHE_FILES = (
    "components.cif",
    "components.cif.rdkit_mol.pkl",
)
OPENDDE_TEMPLATE_CACHE_FILES = (
    "release_date_cache.json",
    "obsolete_to_successor.json",
)
OPENDDE_DESIGN_CHECKPOINT = "opendde_v2_co.pt"
OPENDDE_DEFAULT_MODEL = "opendde_v2"
OPENDDE_JOB_NAME = "prediction"
OPENDDE_MAX_CONSTRAINT_DISTANCE = 32.0
OPENDDE_GUIDANCE_MIN_STEPS = 100

# Promera-2
PROMERA2_REPO = "https://github.com/DivergenceLabs/promera2"
PROMERA2_COMMIT = "7fecf765503c79498aa2259f65cb3393f199bb66"
PROMERA2_DIR = "/opt/promera2"
PROMERA2_PYTHON = f"{PROMERA2_DIR}/.venv/bin/python"
PROMERA2_SPEC = f"promera2@{PROMERA2_COMMIT}"
PROMERA2_CUDA_IMAGE = "nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04"
PROMERA2_UV_SPEC = "uv==0.12.9"
PROMERA2_WEIGHTS_REPO = "bjing-div/promera-2"
PROMERA2_WEIGHTS_REVISION = "466103003c81702aace55c05d9e51c293c39f88e"
PROMERA2_WEIGHTS_DIR = f"{VOLUME_PROMERA2_CACHE}/weights"
PROMERA2_ESMC_REPO = "biohub/ESMC-6B"
PROMERA2_ESMC_REVISION = "af1602ba7406f521b11bf8f81d52af378cde09e4"
PROMERA2_ESMC_ALLOW_PATTERNS = (
    "config.json",
    "tokenizer*.json",
    "special_tokens_map.json",
    "*.safetensors",
    "*.safetensors.index.json",
    "LICENSE*",
    "*.md",
)
PROMERA2_ESMC_DIR = f"{VOLUME_PROMERA2_CACHE}/esmc/esmc_6b"
PROMERA2_TINYPROT_CACHE = f"{VOLUME_PROMERA2_CACHE}/tinyprot"
PROMERA2_TINYPROT_REVISION = "081eca7cdee678606dfeb380dab27157d345fa81"
PROMERA2_TINYPROT_URL = f"https://huggingface.co/datasets/bjing-mit/tinyprot/resolve/{PROMERA2_TINYPROT_REVISION}"
PROMERA2_TINYPROT_FILES = ("ccd.lmdb/data.mdb", "taxonomy.lmdb/data.mdb")

# BindCraft
BINDCRAFT_REPO = "https://github.com/martinpacesa/BindCraft.git"
BINDCRAFT_COMMIT = "b971db42ba6e091afab63ccb30ae02215150a990"
BINDCRAFT_DIR = "/opt/BindCraft"
BINDCRAFT_SPEC = f"BindCraft@{BINDCRAFT_COMMIT}"
COLABDESIGN_SPEC = "git+https://github.com/sokrypton/ColabDesign.git"
PYROSETTA_FIND_LINKS = "https://west.rosettacommons.org/pyrosetta/quarterly/release.cxx11thread.serialization"
PYROSETTA_SPEC = "pyrosetta==2026.3"
BINDCRAFT_AF2_WEIGHTS_URL = "https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar"
BINDCRAFT_AF2_PARAMS_DIR = f"{VOLUME_BINDCRAFT_CACHE}/params"
BINDCRAFT_AF2_PARAMS_MARKER = "params_model_5_ptm.npz"
BINDCRAFT_SETTINGS_ADVANCED_DIR = f"{BINDCRAFT_DIR}/settings_advanced"
BINDCRAFT_SETTINGS_FILTERS_DIR = f"{BINDCRAFT_DIR}/settings_filters"

# BindCraft2
BINDCRAFT2_REPO = "https://github.com/PacesaLab/BindCraft2.git"
BINDCRAFT2_COMMIT = "18a9042fbe9a5373a5b7d98fe82335127c2fd70d"
BINDCRAFT2_DIR = "/opt/BindCraft2"
BINDCRAFT2_SPEC = f"BindCraft2@{BINDCRAFT2_COMMIT}"
BINDCRAFT2_ACCELERATOR_EXTRA = "cuda12"
BINDCRAFT2_AF2_WEIGHTS_URL = BINDCRAFT_AF2_WEIGHTS_URL
BINDCRAFT2_AF2_PARAMS_DIR = f"{VOLUME_BINDCRAFT2_CACHE}/params"
BINDCRAFT2_AF2_PARAMS_MARKER = "params_model_5_ptm.npz"
BINDCRAFT2_AF2_PARAMS_ENV = "BINDCRAFT_AF2_PARAMS"
BINDCRAFT2_COMPILE_CACHE_ENV = "JAX_COMPILATION_CACHE_DIR"

# BioEmu2
BIOEMU2_SPEC = "bioemu2[cuda]==0.1.0rc0"
BIOEMU2_WEIGHTS_REPO = "microsoft/bioemu2"
BIOEMU2_WEIGHTS_REVISION = "dd4b0c1b69984b68edcb6200a544213be4d75242"
BIOEMU2_CHECKPOINT = "bioemu2-preview"
BIOEMU2_CHECKPOINT_FILES = ("checkpoint.ckpt", "config.yaml")

# Protein Properties
BIOPYTHON_SPEC = "biopython==1.89"

BOMAN_TRANSFER_ENERGY = {
    "L": -4.92,
    "I": -4.92,
    "V": -4.04,
    "F": -2.98,
    "M": -2.35,
    "W": -2.33,
    "A": -1.81,
    "C": -1.28,
    "G": -0.94,
    "Y": 0.14,
    "T": 2.57,
    "S": 3.40,
    "H": 4.66,
    "Q": 5.54,
    "K": 5.55,
    "N": 6.64,
    "E": 6.81,
    "D": 8.72,
    "R": 14.92,
    "P": 0.0,
}


# Amino acids
AMINO_ACID_ONE_LETTER = "ACDEFGHIKLMNPQRSTVWY"
