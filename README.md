<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/wordmark-dark.svg">
    <img alt="Foldways API" src="assets/wordmark-light.svg" width="560">
  </picture>
</p>

<h1 align="center">Run your own protein design stack</h1>

<p align="center">
  <a href="https://github.com/foldways/foldways-api/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/github/license/foldways/foldways-api.svg?color=yellow"></a>
  <a href="https://www.python.org"><img alt="Python" src="https://img.shields.io/badge/python-3.12+-blue.svg?logo=python&logoColor=white"></a>
  <a href="https://modal.com"><img alt="Modal" src="https://img.shields.io/badge/Modal-7C3AED.svg?logo=modal&logoColor=white"></a>
  <a href="https://fastapi.tiangolo.com"><img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688.svg?logo=fastapi&logoColor=white"></a>
  <a href="https://github.com/astral-sh/uv"><img alt="uv" src="https://img.shields.io/badge/uv-DE5FE9.svg?logo=uv&logoColor=white"></a>
  <a href="https://github.com/astral-sh/ruff"><img alt="Ruff" src="https://img.shields.io/badge/Ruff-000000.svg?logo=ruff&logoColor=white"></a>
  <a href="https://github.com/foldways/foldways-api/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/foldways/foldways-api/ci.yml.svg?branch=main&label=CI"></a>
</p>

<h4 align="center">
  <a href="https://foldways.github.io/foldways-api/">API docs</a> &middot;
  <a href="#services">Services</a> &middot;
  <a href="#quickstart">Quickstart</a> &middot;
  <a href="#ai-agents">AI agents</a>
</h4>

<p align="center">
  Deploy popular protein design tools behind a REST API in your Modal
  account.
</p>

## Contents

- [About Foldways API](#about-foldways-api)
- [How it works](#how-it-works)
- [Services](#services)
- [Requirements](#requirements)
- [Quickstart](#quickstart)
- [Usage](#usage)
- [AI agents](#ai-agents)
- [Configuration](#configuration)
- [Contributing](#contributing)
- [License](#license)

## About Foldways API

Computational tools for protein design have become incredibly powerful over the
past few years. An array of models now covers structure prediction, inverse
folding, binder design, and stability prediction. Altogether, they have
transformed the field.

However, structure prediction and protein design tools each ship their own
dependencies, weights, installation methods, CLI, I/O formats, and GPU
assumptions. Running several of them has significant operational overhead.

Foldways API puts them behind one REST API with a shared job model. This makes
it possible to submit a workload, poll for status, and download results the same
way for every service. The interface is uniform and self-describing, so both
people and AI agents can use it.

It runs on Modal so GPU-intensive workloads stay cost-efficient. The API is not
a hosted service, so you deploy it to your own Modal account and control the
resources, usage, and billing.

## How it works

Foldways API runs on [Modal](https://modal.com), which is a platform for running
Python on cloud GPUs without managing servers. The API is deployed as a single
Modal App, and Modal builds a container image for each service. Containers start
when a workload arrives, and Modal scales them to zero when the workload is
done. You are billed for the seconds a GPU is actually busy. Each service
declares its own GPU type, timeout, and concurrency limit.

Every tool is exposed through the same lifecycle:

1. **Submit.** `POST /jobs` or `POST /batches` with a service name and its
   params returns ids immediately.
2. **Poll.** `GET /jobs/{job_id}` or `GET /batches/{batch_id}` reports status.
3. **Download.** `GET /jobs/{job_id}/download` returns the tool's entire output
   directory as a zip.

Foldways API creates a Modal volume in your account. The volume is used to store
ML weights and any large artifacts needed to deploy the protein design tools. It
is also used to store workload results, so they outlive the container that
produced them and stay available after the GPU has scaled down.

Each service publishes its parameter schema at `GET /services/{name}`, and the
whole API is documented at
[foldways.github.io/foldways-api](https://foldways.github.io/foldways-api/).

Boltz-2, Chai, BioEmu2, and OpenDDE use multiple sequence alignments (MSAs).
Foldways API builds them with the
[ColabFold MSA server](https://github.com/sokrypton/ColabFold), so each protein
sequence you submit is sent to that third-party service. This is done to avoid
storing large MSA files in the Modal volume.

## Services

### Supported

Pass the name as `service` in a job or batch request, or as the path in
`GET /services/{name}`.

| Service            | Name                 | Codebase                                                                  | Type                 |
| ------------------ | -------------------- | ------------------------------------------------------------------------- | -------------------- |
| Boltz-2            | `boltz2`             | [jwohlwend/boltz](https://github.com/jwohlwend/boltz)                     | Structure prediction |
| Chai               | `chai`               | [chaidiscovery/chai-lab](https://github.com/chaidiscovery/chai-lab)       | Structure prediction |
| ESMFold2           | `esmfold2`           | [Biohub/esm](https://github.com/Biohub/esm)                               | Structure prediction |
| ImmuneBuilder      | `immunebuilder`      | [oxpig/ImmuneBuilder](https://github.com/oxpig/ImmuneBuilder)             | Structure prediction |
| IntelliFold        | `intellifold`        | [IntelliGen-AI/IntelliFold](https://github.com/IntelliGen-AI/IntelliFold) | Structure prediction |
| OpenDDE            | `opendde`            | [aurekaresearch/OpenDDE](https://github.com/aurekaresearch/OpenDDE)       | Structure prediction |
| Protenix           | `protenix`           | [bytedance/Protenix](https://github.com/bytedance/Protenix)               | Structure prediction |
| BioEmu2            | `bioemu2`            | [microsoft/bioemu2](https://github.com/microsoft/bioemu2)                 | Ensemble sampling    |
| BindCraft          | `bindcraft`          | [martinpacesa/BindCraft](https://github.com/martinpacesa/BindCraft)       | De novo design       |
| BindCraft2         | `bindcraft2`         | [PacesaLab/BindCraft2](https://github.com/PacesaLab/BindCraft2)           | De novo design       |
| BoltzGen           | `boltzgen`           | [HannesStark/boltzgen](https://github.com/HannesStark/boltzgen)           | De novo design       |
| ESM3               | `esm3`               | [Biohub/esm](https://github.com/Biohub/esm)                               | De novo design       |
| Promera-2          | `promera2`           | [DivergenceLabs/promera2](https://github.com/DivergenceLabs/promera2)     | De novo design, Structure prediction |
| ThermoMPNN         | `thermompnn`         | [Kuhlman-Lab/ThermoMPNN](https://github.com/Kuhlman-Lab/ThermoMPNN)       | Scoring              |
| VESM               | `vesm`               | [ntranoslab/vesm](https://github.com/ntranoslab/vesm)                     | Scoring              |
| ESMC               | `esmc`               | [Biohub/esm](https://github.com/Biohub/esm)                               | Scoring, Embedding   |
| Protein Properties | `protein_properties` |                                                                           | Scoring              |
| LigandMPNN         | `ligandmpnn`         | [dauparas/LigandMPNN](https://github.com/dauparas/LigandMPNN)             | Sequence design      |
| ProteinMPNN        | `proteinmpnn`        | [dauparas/LigandMPNN](https://github.com/dauparas/LigandMPNN)             | Sequence design      |
| SolubleMPNN        | `solublempnn`        | [dauparas/LigandMPNN](https://github.com/dauparas/LigandMPNN)             | Sequence design      |

### Planned

| Service         | Codebase                                                                                      | Type             |
| --------------- | --------------------------------------------------------------------------------------------- | ---------------- |
| Aggrescan3D     | [lcbio/aggrescan3d](https://bitbucket.org/lcbio/aggrescan3d/src/master/)                      | Scoring          |
| DeepImmuno      | [frankligy/DeepImmuno](https://github.com/frankligy/DeepImmuno)                               | Scoring          |
| DeepViscosity   | [Lailabcode/DeepViscosity](https://github.com/Lailabcode/DeepViscosity)                       | Scoring          |
| ESM-Scan        | [xuebingwu/ESM-Scan](https://github.com/xuebingwu/ESM-Scan)                                   | Scoring          |
| NetSolP         | [teevee112/NetSolP-1.0](https://github.com/teevee112/NetSolP-1.0)                             | Scoring          |
| ProteinMPNN-ddg | [PeptoneLtd/proteinmpnn_ddg](https://github.com/PeptoneLtd/proteinmpnn_ddg)                   | Scoring          |
| TemStaPro       | [ievapudz/TemStaPro](https://github.com/ievapudz/TemStaPro)                                   | Scoring          |
| ThermoMPNN-D    | [Kuhlman-Lab/ThermoMPNN-D](https://github.com/Kuhlman-Lab/ThermoMPNN-D)                       | Scoring          |
| AntiBMPNN       | [zeysun/AntiBMPNN](https://github.com/zeysun/AntiBMPNN)                                       | Sequence design  |
| AntiFold        | [oxpig/AntiFold](https://github.com/oxpig/AntiFold)                                           | Sequence design  |
| BioPhi          | [Merck/BioPhi](https://github.com/Merck/BioPhi)                                               | Sequence design  |
| Humatch         | [oxpig/Humatch](https://github.com/oxpig/Humatch)                                             | Sequence design  |
| HyperMPNN       | [meilerlab/HyperMPNN](https://github.com/meilerlab/HyperMPNN)                                 | Sequence design  |
| Lacuna          | [mooreneural/lacuna](https://github.com/mooreneural/lacuna)                                   | Pocket detection |
| SO3LR           | [general-molecular-simulations/so3lr](https://github.com/general-molecular-simulations/so3lr) | Simulation       |

## Requirements

- Python 3.12+
- [uv](https://github.com/astral-sh/uv)
- A [Modal](https://modal.com) account

## Quickstart

First, clone the repository and authenticate with Modal. This is a one-time
setup.

```bash
git clone git@github.com:foldways/foldways-api.git
cd foldways-api
uv run modal setup
```

From there, standing up the full API takes three steps:

```bash
make install   # install dependencies
make setup     # stage model weights onto a Modal volume
make deploy    # deploy the API to your Modal account
```

See [Usage](#usage) to find your API URL and submit your first job, or
[Configuration](#configuration) to deploy only the services you need.

## Usage

Modal displays the API URL in the [Modal dashboard](https://modal.com/apps),
under the app's `api` function. The URL has the format
`https://<workspace>--foldways-api.modal.run`. API docs are published at
[foldways.github.io/foldways-api](https://foldways.github.io/foldways-api/).

The examples below read the URL from `FOLDWAYS_API_URL`, so export it into your
shell first:

```bash
export FOLDWAYS_API_URL=https://<workspace>--foldways-api.modal.run
```

Nothing in the app reads this variable. It only keeps the commands below short.

Submit a job. The response comes back with an id, while the workload runs on a
GPU in the background.

```bash
curl -X POST "$FOLDWAYS_API_URL/jobs" \
  -H "Content-Type: application/json" \
  -d '{
    "service": "boltz2",
    "name": "my-job",
    "params": {
      "sequences": [
        {"protein": {"id": "A", "sequence": "MELLKKLLEELKG"}}
      ]
    }
  }'
```

```json
{
  "id": "224f226c37b845d59a05b28405a4de0e",
  "name": "my-job",
  "service": "boltz2",
  "status": "pending",
  "created_at": "2025-07-22T16:00:00Z",
  "batch_id": null
}
```

Poll until the status is `complete`.

```bash
curl "$FOLDWAYS_API_URL/jobs/224f226c37b845d59a05b28405a4de0e"
```

Download the results as a zip, containing the predicted structures, confidence
scores, and the run log.

```bash
curl -OJ "$FOLDWAYS_API_URL/jobs/224f226c37b845d59a05b28405a4de0e/download"
```

To sweep one service over many parameter sets, submit a batch instead. It
returns a batch id plus a job id per member, and every job is validated before
any of them spawn.

```bash
curl -X POST "$FOLDWAYS_API_URL/batches" \
  -H "Content-Type: application/json" \
  -d '{
    "service": "boltz2",
    "name": "my-batch",
    "params": [
      {"sequences": [{"protein": {"id": "A", "sequence": "MELLKKLLEELKG"}}]},
      {"sequences": [{"protein": {"id": "A", "sequence": "MELLKKLLEELKA"}}]}
    ]
  }'
```

Then poll the batch for an aggregate status and the state of each job.

```bash
curl "$FOLDWAYS_API_URL/batches/<batch_id>"
```

Every parameter each service accepts is listed at `GET /services/{name}`, or
browsable in the [API docs](https://foldways.github.io/foldways-api/).

## AI agents

Agents can use Foldways by calling the REST API directly, or through its MCP
server.

### REST API

Foldways API is a standard REST API and can be used by sending web requests to
your Foldways API URL, as in the `curl` examples under [Usage](#usage). Any tool
that can send web requests works, such as `curl` or a Python script.

An AI agent that can send web requests, such as Claude Code, can also use the
API for you. Give it your Foldways API URL and a prompt like:

> The Foldways API is at `<FOLDWAYS_API_URL>`. Read
> `<FOLDWAYS_API_URL>/openapi.json` for the contract and
> `<FOLDWAYS_API_URL>/services` for the available services. Submit a job with
> `POST /jobs`, poll `GET /jobs/{id}` until the status is `complete`, then
> `GET /jobs/{id}/download`. Add `"mock": true` to a request to test the flow
> without running on a GPU.

### MCP server

The API also serves an [MCP](https://modelcontextprotocol.io) server at `/mcp`,
so chat apps and coding agents can list services, submit jobs and batches, check
on them, and read results without hand-written requests.

#### Claude

Add it as a custom connector in Claude on the web, desktop, or mobile:

1. Go to **Customize** > **Connectors**.
2. Select **Add**, then **Add custom connector**.
3. Enter a name, such as Foldways, and the URL `<FOLDWAYS_API_URL>/mcp`.
4. Choose **No sign-in**, then select **Add**.

On Team and Enterprise plans, an owner adds the connector under **Organization
settings** > **Connectors**, and members connect to it under **Customize** >
**Connectors**.

If you turned on Modal proxy auth (`require_modal_proxy_auth = true` in
`foldways.toml`, see [Configuration](#configuration)), the connector must send
your proxy auth token. In step 4, select **Add header** under **Request
headers**, and add `Modal-Key` and `Modal-Secret` with the token's values.

#### ChatGPT

1. Go to [ChatGPT Plugins](https://chatgpt.com/plugins).
2. Select the plus button, then **Add custom MCP server**.
3. Enter a name, such as Foldways, and a description.
4. Under **Connection**, enter `<FOLDWAYS_API_URL>/mcp`.
5. Set authentication to none, review the warning, and select **I understand and
   want to continue**.
6. Select **Create as a plugin**.

In a ChatGPT Business or Enterprise workspace, an admin may need to allow custom
MCP servers first.

#### Claude Code

```bash
claude mcp add --transport http foldways "$FOLDWAYS_API_URL/mcp"
```

If the API requires Modal proxy auth, pass the token as headers:

```bash
claude mcp add --transport http foldways "$FOLDWAYS_API_URL/mcp" \
  --header "Modal-Key: $MODAL_KEY" --header "Modal-Secret: $MODAL_SECRET"
```

## Configuration

Configuration is optional. Foldways API ships with sensible defaults for every
service, so with no config file every service is deployed and pre-staged using
those defaults.

Configuration lives in one file, `foldways.toml`, and covers three things:
whether the API requires Modal proxy auth, which services are deployed, and each
service's deployment settings (GPU type, timeout, max containers, and scaledown
window). To customize, copy [`foldways.toml.example`](foldways.toml.example) to
`foldways.toml` and edit what you need.

The example lists every service under `[services].enabled`, so remove the ones
you do not want. Only the listed services are built, downloaded, and served, and
leaving the list empty includes all of them.

The API is public by default, so anyone with its URL can submit jobs and
download results. Set `require_modal_proxy_auth = true` under `[api]` to have
Modal reject any request without a valid
[proxy auth token](https://modal.com/docs/guide/webhook-proxy-auth). Create a
token in your Modal workspace settings.

These settings are read while `modal deploy` builds the app and while
`make setup` stages weights, not while the app serves traffic, so they are baked
into the deployment. Change the file and redeploy for it to take effect.

## Contributing

Issues and pull requests are welcome.

### Project layout

```
api/                FastAPI routers, request/response schemas, and the MCP server
common/             Service registry, durable job/batch registries, shared helpers
services/           Per-tool Modal functions and images
mocks/              Fixture outputs served by mock job submissions
scripts/            Developer scripts, run as modules from the repo root
tests/              Pytest suite
docs/               Generated OpenAPI schema (openapi.json) and its GitHub Pages viewer
app.py              FastAPI app, exposed via modal.asgi_app
core.py             Modal app, images, and volume
setup_artifacts.py  Stages weights and mocks onto the volume
config.py           Service registry and settings, read from foldways.toml
constants.py        Static configuration
```

### Setup

Install the dev tooling:

```bash
make install-dev
```

### Branch names

Work happens on branches off `main`, named `<type>/<short-description>` with a
lowercase, hyphenated description:

| Prefix      | Use for                               | Example                  |
| ----------- | ------------------------------------- | ------------------------ |
| `feature/`  | New services or endpoints             | `feature/add-boltz2`     |
| `fix/`      | Bug fixes                             | `fix/batch-status-stuck` |
| `docs/`     | Documentation only                    | `docs/quickstart-volume` |
| `chore/`    | Tooling, dependencies, and CI         | `chore/bump-modal`       |
| `refactor/` | Restructuring with no behavior change | `refactor/job-registry`  |

### Checks

Linting and formatting use [Ruff](https://github.com/astral-sh/ruff).
Configuration lives in `pyproject.toml`, and CI runs the same lint, format,
typecheck, and test checks on every pull request.

Before opening a PR:

```bash
make format
make typecheck
make test
```

CI must pass before a pull request can be merged.

### OpenAPI schema

The API's OpenAPI schema is generated from the FastAPI app into
[`docs/openapi.json`](docs/openapi.json). It is committed so its diff shows
schema changes in review, and so the docs site has a fixed file to render.

When you change the API, regenerate it and commit the result with your change:

```bash
make openapi
```

### Mock fixtures

A job submitted with `"mock": true` returns a stored fixture instead of running
on a GPU, so the full submit, poll, and download lifecycle can be exercised
without any compute. Each service keeps its fixture under `mocks/<service>/`:

```
mocks/boltz2/request.json   The request that recorded the fixture
mocks/boltz2/output/        The recorded output, served as the mock result
```

Only `output/` is served, so `request.json` records provenance without appearing
in the download. Fixtures are staged onto the Modal volume by the artifact setup
step, alongside model weights.

To record or refresh a fixture, submit its request against a live deployment and
capture the result:

```bash
uv run python -m scripts.make_mocks boltz2 --url https://<workspace>--foldways-api.modal.run
```

This runs real compute on a GPU. It reads `mocks/<service>/request.json`, waits
for the job, and overwrites `output/` with what it downloads. Review the diff,
commit it, then run `uv run modal run setup_artifacts.py` to stage the new
fixture on the volume.

### Releases

Release versions follow [Semantic Versioning](https://semver.org). The version
is only bumped when a release is cut, so the number describes compatibility
rather than counting commits. Bumping means editing two places,
`project.version` in [`pyproject.toml`](pyproject.toml) and `API_VERSION` in
[`constants.py`](constants.py).

To cut a release, bump the version in a `chore/release-<version>` branch and
merge it. Then publish the release on GitHub:

1. Go to the repository's **Releases** page and choose **Draft a new release**.
2. Under **Choose a tag**, type the new tag as `v<version>`, for example
   `v0.2.0`, and select **Create new tag on publish**. Leave the target as
   `main`, which tags the merge commit from step one.
3. Choose **Generate release notes** to build the notes from merged pull
   requests, then edit them to lead with anything that changes behavior.
4. Choose **Publish release**.

## License

[MIT](LICENSE)
