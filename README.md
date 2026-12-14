# Digital Earth Pacific ML Products: MRD land cover

Land-cover classification for Fiji. MRD is **Mineral Resource Detection**: the maps help find and monitor mineral
resources such as quarries. A random forest classifies every 10 m pixel of each dep grid tile, for each year, into:

| Value | Class |
|---|---|
| 1 | bare_land |
| 2 | forest |
| 3 | crops |
| 4 | grassland |
| 5 | settlements |
| 6 | mangroves |
| 7 | water |
| 8 | quarry |

The approach (tile grid, antimeridian handling, outputs) follows [auspatious/ldn-lulc](https://github.com/auspatious/ldn-lulc).

## Outputs

Per tile and year, under `s3://dep-public-staging/dep_s2s1_mrd/<version>/<col>/<row>/<year>/`:

- `..._class.tif`: class value, uint8, nodata 255.
- `..._proba.tif`: probability of the winning class (0-100), uint8, nodata 255.
- `....stac-item.json`: written last, so it marks a finished tile. It links the model used and records the image tag.

Writing to `dep-public-prod` later only needs `--output-bucket dep-public-prod`. The output bucket must be public-read:
the STAC item is built by reading the written COGs back over HTTPS.

## Inputs and their limits

- DEP Sentinel-2 and Sentinel-1 geomads (`dep_s2_geomad`, `dep_s1_geomad`) from https://stac.digitalearthpacific.org.
- Copernicus DEM GLO-30 from Planetary Computer, for elevation, slope, northness and eastness.
- **Where Sentinel-1 is missing, tiles are classified without it.** That's every tile in 2025 (`dep_s1_geomad` has
  2017-2024 so far) and some outer islands in other years (e.g. Rotuma and parts of Lau in 2022). The S1 features are
  NaN and the STAC item's `mrd:missing_inputs` lists `dep_s1_geomad`. Treat those outputs with caution: the model was
  trained only on points with S1, so it's likely less accurate without it. When DEP publishes S1 for 2025, rerun with
  `-p years=2025 -p overwrite=--overwrite`.
- DEP's S2 geomad has no data in a band about 30 km wide around 180°, so those pixels (e.g. parts of Taveuni) are
  nodata in every year.

## Setup

```bash
uv sync
```

### AWS credentials

Publishing a model and writing classified tiles need credentials that can write to the output bucket. Log in with
AWS SSO and export the profile in the shell you run `mrd` (or `make`) from:

```bash
aws sso login --profile dep-staging-admin
export AWS_PROFILE=dep-staging-admin
```

## Train

The model is trained once, by hand, on `data/mred-tdata.geojson`. Each point has a `year` (2022 or 2025 so far) and
is sampled from that year's imagery, so points from every year train one model. 2025 has no Sentinel-1 yet, so its
points train with NaN S1 features, the same as classifying 2025.

**Limitation: the training data isn't in this repository.** The labelled points are kept out of this public repo.
They live in [nicholasmetherall/minerals-model](https://github.com/nicholasmetherall/minerals-model), so you need
access to that repo to train. `make training-data` downloads them to `data/` (git-ignored); set `GITHUB_TOKEN` if the
repo is private. Classifying with a published model doesn't need them.

For the same reason, `mrd train` publishes only the model and its metrics (`models/<version>/`), not the training
points or the features sampled at them: `dep-public-staging` is public-read, so either would expose the samples. The
sampled features stay local, in `data/features/` (git-ignored).


```bash
uv run mrd train --no-upload   # local only: data/models/<version>/
uv run mrd train               # also publishes to s3://dep-public-staging/dep_s2s1_mrd/models/<version>/
```

Run it from the repo root. Publishing refuses to replace a model already published for that version unless you pass
`--overwrite`. `notebooks/1-ml-learning.ipynb` explores the same steps.

## Classify

One tile locally (needs [AWS credentials](#aws-credentials) that can write to the output bucket):

```bash
uv run mrd run --tile-id 64,20 --year 2022 --overwrite
uv run mrd print-tasks --years 2017-2024 --overwrite   # the task list the workflow uses
```

`notebooks/2-prediction.ipynb` classifies a small window without writing anything.

## Run the workflow

```bash
argo submit workflow/ml-mrd-annual.yaml                          # Fiji, 2017-2024
argo submit workflow/ml-mrd-annual.yaml -p years=2022            # one year
```

- Pods run the image tagged with the workflow's `version` (e.g. `ghcr.io/digitalearthpacific/dep-ml-products:0-0-2`).
  CI pushes that tag (plus `git describe` and `latest` tags) when `main` is pushed or a GitHub release is published
  (e.g. tag `0.0.2`), so merge or release before running. The `version` tag is rebuilt on every push there; the `git describe` tag pins an exact build.
- The model for `version` must be published first (`mrd train`); otherwise each task fails loading it.
- Fiji for 8 years is 216 tasks (27 tiles).
- Pod resources (32Gi, 8 CPU) are an unmeasured estimate. Re-set them from a measured single-tile run.

## Versions

The version is `version` in `pyproject.toml` (`0.0.2`). With dashes (`0-0-2`) it is `mrd.VERSION`, the S3 output and
model folders, and the Docker image tag. To release a new version, bump it in `pyproject.toml` and the workflow's
`version` parameter together (a test checks they match), then train and publish a model for it.

## Docker

The image is `linux/amd64` only (`fiona`, needed by dep-tools, has no ARM Linux wheel). It's a plain Python image:
GDAL comes bundled in the `rasterio` and `fiona` wheels. On Apple Silicon, `make build` builds it under emulation.

## Development

```bash
make test                                    # offline tests
make lint
uv run python tests/test_data.py network    # loads real data across the antimeridian (slow)
```


## Training Data

Will is in comms with MRD for newer quarries and tenements data.
https://www.lands.gov.fj/
