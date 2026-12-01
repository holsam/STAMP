# STAMP - CLI

This document outlines the available command-line options for each STAMP command.

**Contents**
- [Global logging options](#global-logging-options)
- [`stamp pick`](#stamp-pick)
- [`stamp decoy`](#stamp-decoy)
    - [`stamp decoy` methods](#stamp-decoy-methods)
- [`stamp classify`](#stamp-classify)
- [`stamp identify`](#stamp-identify)
- [`stamp refine`](#stamp-refine)
    - [`stamp refine prepare`](#stamp-refine-prepare)
    - [`stamp refine assess`](#stamp-refine-assess)
- [`stamp filter`](#stamp-filter)
- [`stamp plot`](#stamp-plot)
- [`stamp tools`](#stamp-tools)
    - [`stamp tools diagram`](#stamp-tools-diagram)
    - [`stamp tools completion`](#stamp-tools-completion)


<br>

## Global logging options

Logging configuration is set using global options before any STAMP command:
```
stamp [-d/--directory PATH] [-m/--mode append|overwrite] [-q/--quiet] [-v/--verbose] <command> ...
```

Available options:
Option | Default | Meaning | Notes
-- | -- | -- | --
`-d, --directory` | Current working directory | Directory to write STAMP log file to |
`-m, --mode` | `append` | If a log file already exists in the directory, `append` or `overwrite` it |
`-q, --quiet` | *n/a* | Decreases verbosity (repeatable, capped at 2) | Mutually exclusive with `-v/--verbose`
`-v, --verbose` | *n/a* | Increases verbosity (repeatable, capped at 2) | Mutually exclusive with `-q/--quiet`

<br>

## Resuming interrupted commands

STAMP's `pick`, `decoy`, `classify` and `identify` commands periodically checkpoint finished work throughout processing. Re-running a command with the same inputs/parameters will be detected, and the command will resume from the previous checkpoint. Partial output lives in `raw/` alongside a `checkpoint.json` fingerprint of everything that affects the results.

If a command's inputs or parameters differ, any old partial output is discarded with a warning. Parameters which don't affect results (e.g. `--n-processes`, plots, `--keep-raw`) and steps applied after checkpointed work (for `pick`: consensus rule, distance threshold, seed and beam angle filter) can change between runs without invalidating a given checkpoint.

<br>

## `stamp pick`

```
stamp pick <picks_files...> -s SEG_DIR -r RAW_DIR [options]
```

Argument/Option | Default | Use
-- | -- | --
`picks_files` | *n/a (required)* | One or more files containing picks (`.csv`, `.star`, `.json`), one file from each picker
`-s, --seg-dir` | *n/a (required)* | Directory containing segmented MRC files
`-r, --raw-dir` | *n/a (required)* | Directory of raw tomogram MRCs
`-o, --out-dir` | `.` | Output directory (outputs will be saved to `<dir>/stamp/pick`)
`--voxel-size-a` | `None` *(read from MRC file header)* | Voxel size in Å
`--name` | `None` *(derived from file stems)* |	Picker name for each file, in order (repeatable)
`--consensus-rule` | `union` | Rule to use for reconciling picks (`union` or `intersection`)
`--distance-threshold` | `15.0` | Voxel distance within which picks are merged
`--max-surface-distance-a` | `300.0` | Distance (Å) from a segmentation surface that a pick can be before STAMP no longer infers its orientation
`--half-set-seed` | `0` | Seed for half-set assignment
`--plots/--no-plots` | `--plots` | Write consensus-pick position plots
`--pick-plot-style` | `segmented` | Style of consensus-pick position plots (`segmented` or `none`)
`--plot-format` | `tiff` | Consensus-pick position plot file format (`png` or `jpg` or `tiff` or `svg`)
`--pick-zstack-movie/--no-pick-zstack-movie` | `--pick-zstack-movie` | Write a per-tomogram movie through Z with picks highlighted
`--pick-plot-3d/--no-pick-plot-3d` | `--no-pick-plot-3d` | Write a static 3D pick visualisation per tomogram
`--max-beam-angle-deviation` | `None` | Drop particles whose normal deviates from the beam-orthogonal plane by more than this many degrees
`--vesicle-labels-mrc` | `None` | Path to an MRC file produced by EValuator's `label` command, or a directory to be matched by filename stem
`-n, --n-processes` | `1` | Processes to use for reconciliation, vesicle summary and plots
`--keep-raw` | `False` | Keep the raw intermediate output instead of archiving it to `raw.tar.gz`

### Picks file formats
Pick supports pick files in the following formats:
- **CSV** (`.csv`). Requires data to follow header format: `tomogram_id,x,y,z[,confidence][,qw,qx,qy,qz]`
- **RELION STAR** (`.star`). Requires columns `rlnTomoName`, `rlnCoordinateX`, `rlnCoordinateY`, `rlnCoordinateZ` in pixels, plus optional `rlnAutopickFigureOfMerit` as confidence. RELION5 centred-Angstrom columns are not yet supported.
-- **JSON / JSONL** (`.json`, `.jsonl`). Requires picks to be consistent with STAMPs internal raw pick class (`tomogram_id`, `position`, optional `orientation`, `confidence`).

For each file, positions must be voxels in (x, y, z) order, at the same voxel size of the tomograms in `--raw-dir`. `tomogram_id` must equal the segmentation filename stem; a trailing `_segmented` on either side is ignored. Unknown ids will raise an error.

### Orientation inference

Where a quaternion is not provided for a pick, `stamp pick` will find the segmentation surface and normal pointing towards the pick, storing the quaternion after rotating +z onto it. It will also fill `beam_angle_deviation_degrees` and, with `--vesicle-labels-mrc`, `vesicle_id`. Quaternions supplied in the pick file are kept as is. Picks further than `--max-surface-distance-a` from any surface are left without an orientation, with a warning giving the count.


<br>

## `stamp decoy`

```
stamp decoy -o OUT_DIR --voxel-size-a V [options]
```

Option | Default | Use
-- | -- | --
`--voxel-size-a` | *n/a (required)* | Voxel size in Å
`-o, --out-dir` | `.` | Output directory (outputs will be saved to `<dir>/stamp/decoy`)
`--method` | `shifted` | Decoy generation method to use (`shifted` or `synthetic-noise`) *[(see below)](#stamp-decoy-methods)*
`--real-particle-set` | *n/a (required unless `--method synthetic-noise`)* | Path to `particle_set.json` from `stamp pick`
`-s, --seg-dir` | *n/a (required unless `--method synthetic-noise`)* | Directory containing segmented MRC files
`-r, --raw-dir` | *n/a (required unless `--method synthetic-noise`)* | Directory of raw tomogram MRCs
`--density-sign` | `-1` | `+1` if the synthetic membrane shell is brighter than background, `-1` if darker (`--method synthetic-noise` only)
`--n-decoys-per-tomogram` | `None` *(adaptive: matches the real pick count per tomogram)* | Decoy positions per noise volume (required for `--method synthetic-noise`), shifted places one decoy per real pick
`--min-distance-from-real-a` | `100.0` | Minimum distance in Å from the membrane surface for `--method shifted`
`--min-pick-distance-a` | `60.0` | Minimum distance from a real pick in Å for `--method shifted`
`--min-shift-a` | `200.0` | Minimum displacement in Å for `--method shifted`
`--max-shift-a` | `600.0` | Maximum displacement in Å for `--method shifted`
`--n-synthetic-tomograms` | `3` | Number of volumes to produce for `--method synthetic-noise`
`--synthetic-shape` | `'200,200,200'` | Volume shape (in `z,y,x`) to use for `--method synthetic-noise`
`--seed` | `0` | Seed to use for sampling and half-set assignment
`--plots/--no-plots` | `--plots` | Write decoy position plots
`--pick-plot-style` | `segmented` | Style of decoy position plots (`segmented` or `none`)
`--plot-format` | `tiff` | Decoy plot file format (`png` or `jpg` or `tiff` or `svg`)
`--pick-zstack-movie/--no-pick-zstack-movie` | `--pick-zstack-movie` | Write a per-tomogram movie through Z with picks highlighted
`--pick-plot-3d/--no-pick-plot-3d` | `--no-pick-plot-3d` | Write a static 3D pick visualisation per tomogram
`-n, --n-processes` | `1` | Processes to use for per-tomogram decoy generation (1 = sequential)
`--keep-raw` | `False` | Keep the raw intermediate output instead of archiving it to `raw.tar.gz`

### `stamp decoy` methods
`stamp decoy` provides two methods for generating decoy picks:

Method | What it controls for | Notes
-- | -- | --
`shifted` (default) | Structure emerging from the tomogram at large, independent of the membrane |
`synthetic-noise` | Structure emerging from pure noise |

<br>

## `stamp classify`

```
stamp classify --particles PARTICLES.json -r RAW_DIR -o OUT_DIR --voxel-size-a V [options]
```

Option | Default | Use
-- | -- | --
`--particles` | *n/a (required)* | Path to `particle_set.json` from `stamp pick`, or `decoy_particle_set.json` from `stamp decoy`
`-r, --raw-dir` | *n/a (required)* | Directory of raw tomogram MRCs
`--voxel-size-a` | *n/a (required)* | Voxel size in Å
`-s, --seg-dir` | `None` | Directory containing segmented MRC files
`-o, --out-dir` | `.` | Output directory (outputs will be saved to `<dir>/stamp/classify` or `<dir/stamp/classify_decoy>`)
`--box-length-a` | `300.0` | Extraction box edge length in Å (roughly 2x the largest expected particle)
`--n-bins` | `12` | Radial bins in the rotational average
`--method` | `hdbscan` | Clustering method to use (`hdbscan` or `kmeans`)
`--min-cluster-size` | `20` | HDBSCAN minimum cluster size
`--n-clusters` | `5` | Number of KMeans clusters to use
`--n-components` | `20` | Number of PCA components to use
`--strict-halfset-independence` | `True` | Cluster each halfset separately and match clusters afterwards, rather than clustering the combined set
`--seed` | `0` | Seed to use for PCA/KMeans clustering
`--inplane-alignment/--no-inplane-alignment` | `--inplane-alignment` | Estimate per-particle in-plane angle for averaging
`--inplane-step-deg` | `10.0` | In-plane search step in degrees
`--inplane-iterations` | `3` | Number of iterations to use for reference refinement
`--azimuthal-modes` | `4` | Highest azimuthal Fourier mode retained; `0` = pure rotational averaging, `4` = capture C4 symmetry
`--min-radius-fraction` | `0.25` | Radial bins below this fraction of box radius are excluded from azimuthal features
`--n-azimuthal-samples` | `64` | Number of azimuthal sampling points (must be >= `2*(modes+1)`)
`--plots/--no-plots` | `--plots` | Write embedding and class-average plots
`--plot-format` | `tiff` | Embedding and class average plot file format (`png` or `jpg` or `tiff` or `svg`)
`-n, --n-processes` | `1` | Processes to use for per-cluster in-plane alignment, extraction and feature building (1 = sequential)
`--keep-raw` | `False` | Keep the raw intermediate output instead of archiving it to `raw.tar.gz`
`--gpu` | `False` | Run alignment and averaging on every assigned GPU (requires stamp[gpu] dependencies)


<br>

## `stamp identify`

```
stamp identify --classes CLASSES_DIR --candidates CANDIDATES.yaml -o OUT_DIR -r RESOLUTION [options]
```

Option | Default | Use
-- | -- | --
`--classes` | *n/a (required)* | Directory of class-average MRCs from `stamp classify`
`--candidates` | *n/a (required)* | Path to YAML file containing candidates from proteomics
`-r, --resolution` | *n/a (required)* | Class-average resolution in Å, used for low-pass filtering
`-o, --out-dir` | `.` | Output directory (outputs will be saved to `<dir>/stamp/identify`)
`--decoy-classes` | `None` | Directory containing decoy class averages from `stamp decoy`
`--fitter` | `native` | Fitting tool to use
`--fetch-missing` | `False` | Fetch model from AlphaFold when a candidate has no local `structure_path`
`--plots/--no-plots` | `--plots` | Write fit-score heatmap and decoy-control histogram plots
`--plot-format` | `tiff` | Fit-score heatmap and decoy-control histogram plot file format (`png` or `jpg` or `tiff` or `svg`)
`-n, --n-processes` | `1` | Processes to use for candidate fitting (1 = sequential)

<br>

## `stamp refine`

`stamp refine` has two subcommands: `prepare` writes independent half-set inputs for external refinement (RELION-5, or M) and `assess` computes the FSC between the two half-maps it gets back.

### `stamp refine prepare`

```
stamp refine prepare --class-id ID --identification ID.json --particles P.json --class-assignments CA.json -r RAW_DIR [options]
```

Option | Default | Use
-- | -- | --
`--class-id` | *n/a (required)* | ID for class to prepare, or `all` for every identified class
`--identification` | *n/a (required)* | Path to `identification.json` from `stamp identify`
`--particles` | *n/a (required)* | Path to `particle_set.json` from `stamp pick`
`--class-assignments` | *n/a (required)* | Path to `class_assignments.json` from `stamp classify`
`-r, --raw-dir` | *n/a (required)* | Directory of raw tomogram MRCs
`-o, --out-dir` | `.` | Output directory (outputs will be saved to `<dir>/stamp/refine`)
`--voxel-size-a` | `None` *(read from MRC file header)* | Voxel size in Å

For each class, `prepare` writes `<class>/halfA/` and `<class>/halfB/`, each containing:
- `particles.star`: the particles of that half, in RELION-5 format, with full poses where classify estimated them and normal-derived angle priors otherwise
- `reference.mrc`: a copy of that half's class average, used as the starting reference
- `README.md`: suggested RELION settings for that half (advice only, nothing is executed)

It also writes `<class>/prepare.json` (class id, voxel size, half sizes), which `assess` reads, and a provenance sidecar.

`prepare` refuses a class that does not have particles in both halves, or whose two seed references are the same file.

### `stamp refine assess`

```
stamp refine assess --class-id ID --prepared-dir STAMP_REFINE/ID --half-a FINAL_A.mrc --half-b FINAL_B.mrc [options]
```

Option | Default | Use
-- | -- | --
`--class-id` | *n/a (required)* | Class ID the half-maps belong to
`--prepared-dir` | *n/a (required)* | Class directory written by `stamp refine prepare` (`<dir>/stamp/refine/<class>`)
`--half-a` | *n/a (required)* | Final map from the half A refinement
`--half-b` | *n/a (required)* | Final map from the half B refinement
`--threshold` | `0.143` | FSC threshold used to read the resolution
`--mask` | `None` | Path to MRC file to use as mask (otherwise a soft sphere is used)
`--plots/--no-plots` | `--plots` | Write FSC curve plots
`--plot-format` | `tiff` | FSC curve plot file format (`png` or `jpg` or `tiff` or `svg`)

Before computing the FSC, `assess` refuses the half-maps unless:
- `--half-a` and `--half-b` are different files, in different directories
- the two maps have the same box shape
- neither map is identical to its seed reference, so each was actually refined
- the two maps are not identical to each other
- each map's voxel size matches the one in `prepare.json`, where the header records one

Results (`fsc.txt`, `fsc.svg`, and a sidecar) are written to the class directory.

<br>

## `stamp filter`
```
stamp filter filter <particle_set.json> -s SEG_DIR -r RAW_DIR
```

Argument/Option | Default | Use
-- | -- | --
`particle_set` (positional) | *n/a (required)* | `particle_set.json` from `stamp pick`
`-s, --seg-dir` | `None` | Directory of segmentation MRCs, matched to particles by `tomogram_id`
`-r, --raw-dir` | `None` | Directory of raw tomogram MRCs, matched to particles by `tomogram_id`

<br>

## `stamp plot`

### `stamp plot pick`
```
stamp plot pick <particle_set.json> [options]
```

Renders position plots for an already-picked particle set, without re-running picking.

Argument/Option | Default | Use
-- | -- | --
`particle_set` (positional) | *n/a (required)* | `particle_set.json` (from `stamp pick`) or `decoy_particle_set.json` (from `stamp decoy`)
`-s, --seg-dir` | `None` | Directory of segmented MRC files
`-r, --raw-dir` | `None` | Directory of raw tomogram MRCs
`-o, --out-dir` | `.` | Directory to write plots to
`--pick-plot-style` | `segmented` | Plot style to use (`segmented` or `none`)
`--plot-format` | `tiff` | Image format for static plots (`png` or `jpg` or `tiff` or `svg`)
`--pick-zstack-movie/--no-pick-zstack-movie` | `--pick-zstack-movie` | Write a per-tomogram movie through Z with picks highlighted
`--pick-plot-3d/--no-pick-plot-3d` | `--no-pick-plot-3d` | Write a static 3D pick visualisation per tomogram
`--tomogram-ids` | `None` | Comma-separated tomogram IDs to plot. Mutually exclusive with `--n-tomograms`
`--n-tomograms` | `None` | Randomly select this many tomograms to plot. Mutually exclusive with `--tomogram-ids`
`--seed` | `0` | Seed for random tomogram selection
`-n, --n-processes` | `1` | Processes to use for plot rendering (1 = sequential)

<br>

## `stamp tools`

### `stamp tools diagram`

Generate diagrams of STAMP workflows from a mocked 2D pipeline. Run `stamp tools diagram --help` for the current subcommand list.

The decoy panel follows `--method auto` (`shifted` for `normal`, `random-volume` for `axis` and `none`), with `synthetic-noise` drawn for `normal` only.

```
stamp tools diagram {overview|pick|classify|identify|stream} TARGET.pdb DISTRACTOR.pdb [options]
```

Option | Default | Description
-- | -- | --
`-o, --out-dir` | `out/diagrams/<subcommand>` | Output directory for PNGs
`--orientation-prior` | `normal` | `normal` (particles on vesicles), `axis` (on filaments), `none` (anywhere) or `mixed` (all three on one tomogram)
`--all-priors` | off | Render once per prior into `<out-dir>/<prior>/` and add a `00_<subcommand>_priors.png` comparison; `--orientation-prior` is ignored
`--also` | none | Extra PDBs that are classified but not in the identify panel
`--n-synthetic-unknowns` | `2` | Procedurally generated extra species
`--box-size-px`, `--pixel-size-a`, `--seed` | `64`, `3.0`, `0` | Geometry and random seed
`--cluster-method`, `--min-cluster-size`, `--polish-rounds` | `leiden`, `10`, `2` | `classify` only: seed clustering and polish settings
`--field-px`, `--n-vesicles` | `900`, `14` | `pick` only: scene size
`--n-tomograms` | `4` | `stream` only: tomograms appended before finalise

### `stamp tools completion`

Install or print `stamp` shell completion.
