'''
STAMP: unsupervised classification CLI
'''

# Import external dependencies
import typer
from pathlib import Path
from typing import Annotated

# Import classify command functions/variables
from stamp.utils.options.cli import AzimuthalModesOption, BinFactorOption, BoxAngstromOption, FeatureNormalisationOption, GpuOption, InplaneAngularStepDegreesOption, KeepRawOption, MergeFractionOption, MethodOption, MinClusterSizeOption, MinRadiusFractionOption, NAzimuthalSamplesOption, NClustersOption, NComponentsOption, NProcessesOption, NRadialBinsOption, NRotationsOption, NullSigmasOption, OptionalRawDirOption, OutDirOption, PlotFormatOption, PlotsOption, PolishRoundsOption, RandomStateOption, RejectQuantileOption, SegDirOption, ShiftRangeVoxelsOption, StrictHalfsetIndependenceOption, TiltAxisDegreesOption, TiltMaxDegreesOption, VoxelSizeOption
import stamp.commands.classify as classifyfuncs
import stamp.commands.stream as streamfuncs
from stamp.decoy.validate import is_decoy_particle_set
from stamp.schemas.particles import load_particle_set
from stamp.utils import backend
from stamp.utils.errors import StampConfigError
from stamp.utils.gpu import require_gpu
from stamp.utils.io import resolve_output_dir
from stamp.utils.log import log_started
from stamp.utils.options.literals import PlotFormat

# Initialise Typer app
classifyCli = typer.Typer(
    no_args_is_help = True,
    add_completion = False,
)

# Define classify command
@classifyCli.command()
def classify(
    inputs: Annotated[
        list[Path],
        typer.Argument(exists=True, help='particle_set.json and/or decoy_particle_set.json, classified in turn.'),
    ],
    raw_tomogram_dir: OptionalRawDirOption = None,
    voxel_size_angstrom: VoxelSizeOption = None,
    segmentation_dir: SegDirOption = None,
    output_dir: OutDirOption = Path('.'),
    box_angstrom: BoxAngstromOption = None,
    n_radial_bins: NRadialBinsOption = 12,
    method: MethodOption = 'leiden',
    min_cluster_size: MinClusterSizeOption = 20,
    n_clusters: NClustersOption = 5,
    n_components: NComponentsOption = 20,
    strict_halfset_independence: StrictHalfsetIndependenceOption = True,
    random_state: RandomStateOption = 0,
    inplane_angular_step_degrees: InplaneAngularStepDegreesOption = 10.0,
    azimuthal_modes: AzimuthalModesOption = 4,
    min_radius_fraction: MinRadiusFractionOption = 0.25,
    n_azimuthal_samples: NAzimuthalSamplesOption = 64,
    feature_normalisation: FeatureNormalisationOption = 'both',
    tilt_max_degrees: TiltMaxDegreesOption = None,
    tilt_axis_degrees: TiltAxisDegreesOption = 90.0,
    bin_factor: BinFactorOption = 2,
    n_rotations: NRotationsOption = 3000,
    shift_range_voxels: ShiftRangeVoxelsOption = 3,
    polish_rounds: PolishRoundsOption = 2,
    null_sigmas: NullSigmasOption = 3.0,
    reject_quantile: RejectQuantileOption = 0.95,
    merge_fraction: MergeFractionOption = 1.0,
    n_workers: NProcessesOption = 1,
    make_plots: PlotsOption = True,
    plot_format: PlotFormatOption = 'tiff',
    keep_raw: KeepRawOption = False,
    gpu: GpuOption = False,
) -> None:
    '''Cluster picked particles by structural similarity, from particle set files or a stream directory.'''
    if gpu:
        try:
            require_gpu()
        except StampConfigError as error:
            raise typer.BadParameter(str(error), param_hint='--gpu') from error
        backend.use_gpu()
    resolved = classifyfuncs.resolve_inputs(inputs)
    classify_options = dict(
        n_radial_bins=n_radial_bins, method=method, min_cluster_size=min_cluster_size, n_clusters=n_clusters,
        n_components=n_components, strict_halfset_independence=strict_halfset_independence, random_state=random_state,
        inplane_angular_step_degrees=inplane_angular_step_degrees, azimuthal_modes=azimuthal_modes,
        min_radius_fraction=min_radius_fraction, n_azimuthal_samples=n_azimuthal_samples,
        feature_normalisation=feature_normalisation, tilt_max_degrees=tilt_max_degrees, tilt_axis_degrees=tilt_axis_degrees,
        bin_factor=bin_factor, n_rotations=n_rotations, shift_range_voxels=shift_range_voxels, polish_rounds=polish_rounds,
        null_sigmas=null_sigmas, reject_quantile=reject_quantile, merge_fraction=merge_fraction, n_workers=n_workers,
    )
    if resolved.stream_dir is not None:
        given = {'-r': raw_tomogram_dir, '-s': segmentation_dir, '--voxel-size-a': voxel_size_angstrom, '--box-length-a': box_angstrom, '-o': None if output_dir == Path('.') else output_dir}
        if bad := [flag for flag, value in given.items() if value is not None]:
            raise typer.BadParameter(f'{", ".join(bad)} not allowed with a stream directory')
        log_started('classification')
        streamfuncs.run_stream_classify(stream_dir=resolved.stream_dir, classify_options=classify_options, make_plots=make_plots, plot_format=plot_format, keep_raw=keep_raw)
        return
    if raw_tomogram_dir is None:
        raise typer.BadParameter('-r is required with particle set files')
    log_started('classification')
    for particles in resolved.particle_sets:
        is_decoy = is_decoy_particle_set(load_particle_set(particles))
        classifyfuncs.run_classify(
            particles=particles,
            raw_tomogram_dir=raw_tomogram_dir,
            segmentation_dir=segmentation_dir,
            output_dir=resolve_output_dir(output_dir, 'classify', 'decoy' if is_decoy else None),
            voxel_size_angstrom=voxel_size_angstrom,
            box_angstrom=300.0 if box_angstrom is None else box_angstrom,
            make_plots=make_plots,
            plot_format=plot_format,
            keep_raw=keep_raw,
            **classify_options,
        )
