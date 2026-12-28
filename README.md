# PrismMoves

## Complete preset portraits and contact sheets (0.3.0)

The hybrid workflow combines reference-free style, colour, shape and movement
observations with controlled silence/music and sound-probe comparisons in **one
paragraph**. Numerical analysis runs first; at most 24 distinct output images
receive appearance inference. Labelled contact sheets and exact original
keyframes are retained for comparison with the paragraph.
See [hybrid preset analysis](docs/hybrid-preset-analysis.md) for the unified
launcher, no-rerender reanalysis, model policy, data retention and limitations.

## Preset-only motion and audio response (0.3.0)

The controlled audio-response workflow separates standalone no-image-feed output,
silence, frequency/level/envelope probes and optional musical excerpts. Its measurement-only API uses
repeated PixelCue measurements with **zero neural calls**; reference
colours, objects and captions cannot supply the main paragraph. See
[the controlled-response protocol](docs/controlled-audio-response.md).
The older reference-fed description remains available as
`synthesise_sample_description`; `synthesise_description` now refuses to pass that
appearance off as standalone preset identity. Existing receipts are not deleted.

![PrismMoves prism and three evidence paths](https://raw.githubusercontent.com/kieransimkin/PrismMoves/main/docs/branding/logo.png)

**Understand an image before you extend its visual language.**

Bring colour, texture, composition and selected model interpretations into one inspectable report. Use PrismMoves to examine cover artwork, campaign visuals and reference images before making design decisions.

PrismMoves turns **PixelCue analysis** into a broad, evidence-labelled visual-language profile of an image. It belongs to the [DanceFlow ecosystem](https://kieransimkin.co.uk/danceflow/).

PixelCue owns decoding, measurements, model loading, inference and tag extraction. PrismMoves calls PixelCue's Python API or local HTTP service, organises its receipts along the visual-identity assessment axes, and writes JSON, Markdown and a self-contained HTML report. It contains no competing image-analysis engine or model implementation.

![Synthetic geometric fixture beside actual PixelCue palette and texture measurements, showing the handoff to PrismMoves reports](https://raw.githubusercontent.com/kieransimkin/PrismMoves/main/docs/images/visual-profile-example.png)

Generated measurement figure for PixelCue 0.9.0 and PrismMoves 0.1.0, using the original synthetic fixture from `examples/create_synthetic_fixture.py`. The palette and statistics are actual engine output; this figure is not a UI screenshot or pretrained-model accuracy test. Reproduce it with `examples/render_documentation_example.py INPUT OUTPUT` in a PixelCue-enabled runtime.

## Before every new workflow

Check the latest stable official release and the actual installed/imported version before starting; do not infer currency from a directory name or a development checkout. Read the current release notes, tagged capability documentation and relevant Potential problems. Use the [DanceFlow release preflight](https://github.com/kieransimkin/DanceFlow/blob/main/docs/workflows/release-preflight.md) and [complete capability references](https://github.com/kieransimkin/DanceFlow/blob/main/docs/capabilities/index.md).

People and agents should consider the full ecosystem, use all capabilities that materially serve the task, compose supported files/APIs, and improve a demonstrated reusable gap in its canonical tool. Record why no worthwhile change is justified when that is the result. Keep independent tool identities, compatibility, source clocks, privacy, model/download costs and publication/deployment permissions intact. Store weights and model-specific caches in the owning project's ignored `models/`.

## Find your route

[Install and run](#install-and-run) · [What PixelCue contributes](#what-pixelcue-contributes) · [Visualiser descriptions: temporal-first analysis](#visualiser-descriptions-temporal-first-analysis) · [Evidence contract](#evidence-contract) · [Interpretation limits](#interpretation-limits) · [Development and Potential problems](#development-and-potential-problems)

## Install and run

Requires Python 3.13. Install PrismMoves from the wheel on its GitHub release. The HTTP client has no third-party dependencies. For an in-process backend install `prismmoves[local]`, which requires PixelCue 0.9.0 or later and its dependencies. If using release wheels before a new package is available in a registry, install the downloaded wheel with `python -m pip install path/to/prismmoves-0.2.0-py3-none-any.whl`.

With an existing PixelCue service:

```powershell
pixelcue-server --host 127.0.0.1 --port 8765
prismmoves cover.png --pixelcue-url http://127.0.0.1:8765 --out analysis/cover
```

Or use the installed PixelCue Python API:

```powershell
prismmoves cover.png --out analysis/cover
prismmoves cover.png --models clip dinov2 blip ocr --out analysis/cover-models
```

`--out` must be a new directory. Originals are never modified. Inputs are explicit files, with a maximum of 64 per invocation; there is no filesystem scan. Multiple images receive individual profiles and a shared evidence ledger. Recurrence, independent lineages, clusters and outliers require reviewed comparison evidence; PrismMoves does not invent a unified brand identity.

## What PixelCue contributes

| Evidence | Mechanism and scope |
|---|---|
| Colour | Deterministic sampled Lab k-means palette; hue histogram; HSV saturation; linear sRGB luminance distribution and palette-pair contrast |
| Texture | Grayscale entropy; 8-neighbour local binary patterns; symmetric 16-level grey-level co-occurrence statistics |
| Geometry/composition | Edge density and orientation histogram; horizontal/vertical mirror error; spatial luminance/saturation/edge grid |
| Frequency and signal novelty | Mean-removed 2D Fourier power bands; spectral residual centroid and spatial grid |
| CLIP | Prompt-relative medium, material, light, tone and setting hypotheses; image embedding and exact prompt bank |
| DINOv2 | Visual embedding for later same-model reference comparison; no labels invented from the vector |
| BLIP | Caption hypothesis |
| Tesseract OCR | Text hypotheses, engine confidence and boxes in analysis-raster coordinates |
| Existing PixelCue VLMs | Calls the existing keyword service, e.g. SmolVLM/JoyCaption; no copied tagger |

All optional models are selected explicitly. Missing dependencies, absent cached weights and failed inference produce individual `unavailable` receipts; statistical measurements survive. The default run uses no neural model. `--models clip dinov2 blip` uses locally cached checkpoints only. `--model-path clip=PATH` selects a local model directory; no remote custom code is enabled. `--device cpu` is the default, with explicit CUDA/MPS options.

### Project-local models

DanceFlow stores downloaded model weights and model-specific caches in the owning project's `models/` directory and excludes it with `models/` in `.gitignore`. `--models-dir PROJECT/models` (or `PIXELCUE_MODELS_DIR`) selects that location; otherwise PixelCue uses the current working project's `models/`. Neural adapter caches stay under its `.cache/huggingface`. The My Songs launcher selects this PrismMoves project's models directory. Existing PixelCue VLMs use the server process's project model root. Explicit legacy model paths are retained until deliberately migrated; no automatic relocation or model deletion occurs.

To explicitly install all three default neural analysis models through PixelCue:

```powershell
python -m pixelcue.visual_models clip dinov2 blip --models-dir models
```

This performs downloads only when invoked. Each model gets a `pixelcue-model.json` manifest with pinned hub revision, licence metadata and SHA-256 hashes. It selects one supported weight format and skips unrelated framework weights. Tesseract trained-data also belongs under the project model directory when installed; its executable is a separate runtime dependency. No weights belong in Git or release archives.

```powershell
prismmoves cover.png --pixelcue-url http://127.0.0.1:8765 --models clip dinov2 --out analysis/local-models
prismmoves cover.png --pixelcue-url http://127.0.0.1:8765 --pixelcue-models smolvlm-256m --allow-download --out analysis/tagged
```

**Download consent:** `--allow-download` explicitly permits downloads for the selected models. Existing PixelCue VLM taggers may download on first use, so they are not invoked without this flag. No hosted inference or image upload is performed. HTTP is restricted to a loopback origin; redirects and environment proxies are disabled. Paths refer to files visible to that local PixelCue service. Heavy model work can exceed the client's 300-second request timeout; a timeout is not proof that server work stopped.

OCR requires PixelCue's `analysis` extra (`pytesseract`) and a separately installed Tesseract executable. Neural adapters use PixelCue's Torch/Transformers installation. Checkpoint licences and suitability require review before downloading or using weights.

## Visualiser descriptions: temporal-first analysis

Use `prismmoves-preset analyse --captures captures.json --out analysis/preset
--models-dir models` for an evidence-linked paragraph per visualiser preset.
PixelCue measures the dense sequence first; PrismMoves selects at most 24 unique,
non-blank images for CLIP/BLIP interpretation. A model is loaded once per selected
batch, not per captured frame. Motion never waits on captioning, and still-image
captions never establish rotation or pulsing. The standard image CLI is unchanged.

`prismmoves-preset legacy --reports PATH --out NEW_PATH` reorganises saved
FrameRudiments reports without new inference or invented temporal evidence.
See [preset behaviour, caching, selection and limitations](docs/preset-behaviour.md).
The sequence extra needs the coordinated PixelCue 0.9.1 release.

## Evidence contract

`analysis.json` retains PixelCue's source SHA-256, original and analysed dimensions, EXIF orientation handling, alpha matte, ICC handling, measurement methods, model checkpoint/revision where available, dependency versions, prompt bank and per-model completion/failure state. `report.md` and `report.html` distinguish observations, model interpretations, unknowns and proposed next evidence. `visual-summary.svg` draws the measured palette and model completion status and is embedded beside the Markdown explanation. `SHA256SUMS.txt` covers all four outputs. `--role` and `--lineage` retain supplied labels; they never imply verified approval or independent authorship. Local source paths are not copied into the source ledger; model paths and service errors may still be private and require review before sharing reports.

Exit codes: `0` all inputs and requested models completed; `2` usable report with missing inputs/models; `1` backend/configuration failure. Invalid CLI usage exits with argparse's code `2` and creates no report.

## Interpretation limits

Measurements describe a bounded raster (default longest edge 768, maximum 2048), with alpha composited over `--background` (default white). Palette centres are approximations. Resizing, ICC handling and matte choice can change the measurements. Animated inputs use frame zero only. Spectral residual is a signal novelty proxy, not an eye-tracking or subject detector. Palette-pair contrast cannot certify actual text/background contrast. CLIP similarity is prompt-relative, not probability or calibrated confidence. Captions, OCR and tags can be wrong. No model establishes artist intent, provenance, rights, personal identity, audience response or aesthetic quality.

The assessment axes also include typography, narrative, representation, motion, accessibility and provenance. Where no adequate evidence exists, the report records unknowns. Visual review remains necessary.

## Development and Potential problems

The portable `skills/prismmoves/SKILL.md` is included in the source and wheel under `share/prismmoves/skills/prismmoves`. It routes image analysis to PixelCue and collection conclusions to the visual-identity workflow. Install it into your agent's skill directory when useful; package installation does not automatically activate an agent skill.

```powershell
python -m pip install -e '.[dev]'
python -m pytest -q
python -m build
python -m twine check --strict dist/*
```

Tests use synthetic protocol fixtures, including a loopback HTTP server; they do not download weights. Real PixelCue engine/service tests live in PixelCue's repository. A service without `/health.visual_analysis` is an old PixelCue and must be upgraded. Partial results require checking each model receipt before making semantic claims.


## Reliable Python tests on Windows

Run focused tests through `pwsh ./scripts/Invoke-Tests.ps1 <test-path> [...]`.
The wrapper probes create/read/atomic-rename/delete access before collection,
uses a unique per-run root beneath `%LOCALAPPDATA%/<project>/pytest-tmp` on
Windows, redirects Python process temporary files, pytest's `--basetemp` and cache,
then removes only that run's directory and restores the caller's environment.
This avoids stale or sandbox-altered `%TEMP%\pytest-of-*` ACLs and prevents
parallel checkouts from sharing a pytest root.

Repository text is stored and checked out as LF through `.gitattributes`;
declared binary media, archives, fonts and model formats remain byte-exact.

An omitted test selection fails closed. Use `-FullSuite` only for an explicit
release or whole-environment diagnostic; routine local work should select the
affected tests, while GitHub Actions owns the complete platform matrix.

This is a command-line environment-isolation contract, so screenshots or video
would not add reliable evidence. The probe messages, selected test output and
process exit code are the verification evidence.

### Operation progress

PixelCue backend check, per-image analysis/completion, and report writing now emit immediate stderr progress and elapsed time. A mocked test verifies progress appears before blocking calls and private input names stay out of progress.
