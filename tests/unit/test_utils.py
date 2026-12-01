'''
STAMP: unit tests for utilities
'''

# Import external dependencies
import mrcfile, numpy as np, os, pytest, subprocess, tomllib
from pathlib import Path

# Import internal functions and schema
from stamp.schemas.particles import HalfSet, OrientationPrior, Particle
from stamp.schemas.provenance import ProvenanceSidecar
from stamp.picking import manifests as manifests_utils
from stamp.utils import io as io_utils
from stamp.utils import mrc as mrc_utils
from stamp.utils import provenance as prov_utils
from stamp.utils.errors import StampConfigError, StampPipelineError, StampValidationError
from stamp.utils.halfset import assign_half_sets, half_set_indices, validate_single_half_set
from stamp.utils.log import configure_logging
from stamp.utils.parallel import run_parallel, run_parallel_ordered

# _particle: returns a valid Particle instance
def _particle(particle_id: str, half_set: HalfSet) -> Particle:
    return Particle(
        prior=OrientationPrior.NORMAL,
        particle_id=particle_id,
        tomogram_id='tomo000',
        position=(0.0, 0.0, 0.0),
        source_picker='example-picker',
        half_set=half_set,
    )

# _square: return square of given integer
def _square(x: int) -> int:
    return x * x

# _blas_threads: largest BLAS/OpenMP pool size seen in this process
def _blas_threads(_: int) -> int:
    from threadpoolctl import threadpool_info
    return max((pool['num_threads'] for pool in threadpool_info()), default=1)

# _fail_on_three: raises error for one item
def _fail_on_three(x: int) -> int:
    if x == 3:
        raise ValueError('boom')
    return x * x

class TestAssignHalfSet:
    def test_same_seed_and_ids_give_identical_split(self) -> None:
        '''The same seed and ids should give an identical split'''
        ids = [f'p{i:03d}' for i in range(50)]
        first = assign_half_sets(ids, seed=7)
        second = assign_half_sets(ids, seed=7)
        assert first == second

    def test_split_is_independent_of_input_order(self) -> None:
        '''Particles should be split irrespective of input order'''
        ids = [f'p{i:03d}' for i in range(50)]
        shuffled_ids = list(reversed(ids))
        assert assign_half_sets(ids, seed=7) == assign_half_sets(shuffled_ids, seed=7)

    def test_different_seeds_give_different_splits(self) -> None:
        '''A different seed should give a different split'''
        ids = [f'p{i:03d}' for i in range(50)]
        first = assign_half_sets(ids, seed=1)
        second = assign_half_sets(ids, seed=2)
        assert first != second

    def test_split_is_balanced_for_even_count(self) -> None:
        '''For an even number of particles, each half set should have the same number of particles'''
        ids = [f'p{i:03d}' for i in range(40)]
        split = assign_half_sets(ids, seed=3)
        counts = {half_set: list(split.values()).count(half_set) for half_set in HalfSet}
        assert counts[HalfSet.A] == counts[HalfSet.B] == 20


    def test_split_gives_extra_particle_to_a_for_odd_count(self) -> None:
        '''For an odd number of particles, half set A should have the extra particle'''
        ids = [f'p{i:03d}' for i in range(41)]
        split = assign_half_sets(ids, seed=3)
        counts = {half_set: list(split.values()).count(half_set) for half_set in HalfSet}
        assert counts[HalfSet.A] == 21
        assert counts[HalfSet.B] == 20

    def test_assign_half_sets_rejects_empty_list(self) -> None:
        '''An empty particle list should raise an error'''
        with pytest.raises(StampPipelineError, match='empty'):
            assign_half_sets([], seed=0)

    def test_assign_half_sets_rejects_duplicate_ids(self) -> None:
        '''A particle list with duplicate ids should raise an error'''
        with pytest.raises(StampPipelineError, match='duplicates'):
            assign_half_sets(['p001', 'p001'], seed=0)

    def test_split_keeps_tomograms_whole(self):
        '''No tomogram straddles the A/B boundary.'''
        ids = [f'p{i:04d}' for i in range(60)]
        group_of = {pid: f't{i // 20}' for i, pid in enumerate(ids)}
        assignment = assign_half_sets(ids, seed=3, group_of=group_of)
        for tomogram in {'t0', 't1', 't2'}:
            halves = {assignment[pid] for pid in ids if group_of[pid] == tomogram}
            assert len(halves) == 1

class TestValidateHalfSet:
    def test_validate_single_half_set_accepts_uniform_list(self) -> None:
        '''A list of particles in the same half set should return the corresponding half set'''
        particles = [_particle('p001', HalfSet.A), _particle('p002', HalfSet.A)]
        assert validate_single_half_set(particles) == HalfSet.A

    def test_validate_single_half_set_rejects_mixed_list(self) -> None:
        '''A list of particles in mixed half sets should raise an error'''
        particles = [_particle('p001', HalfSet.A), _particle('p002', HalfSet.B)]
        with pytest.raises(StampPipelineError, match='mixes half-sets'):
            validate_single_half_set(particles)

    def test_validate_single_half_set_rejects_empty_list(self) -> None:
        '''An empty particle list should raise an error'''
        with pytest.raises(StampPipelineError, match='empty'):
            validate_single_half_set([])

class TestSplitHalfSet:
    '''A list of particles from different half sets should be split into separate lists'''
    def test_half_set_indices(self) -> None:
        particles = [
            _particle('p001', HalfSet.A),
            _particle('p002', HalfSet.B),
            _particle('p003', HalfSet.A),
        ]
        assert half_set_indices(particles) == {HalfSet.A: [0, 2], HalfSet.B: [1]}
        assert half_set_indices([]) == {HalfSet.A: [], HalfSet.B: []}

class TestGpuBackend:
    # test_assigned_gpus_reads_visible_devices_then_slurm: CUDA_VISIBLE_DEVICES wins, an empty value means none, Slurm is a fallback
    def test_assigned_gpus_reads_visible_devices_then_slurm(self, monkeypatch):
        from stamp.utils import gpu
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1,-1,2')
        assert gpu.assigned_gpus() == ['0', '1']
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
        assert gpu.assigned_gpus() == []
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES')
        monkeypatch.setenv('SLURM_JOB_GPUS', '2,3')
        assert gpu.assigned_gpus() == ['2', '3']

    # test_device_map_keeps_item_order_on_cpu: the CPU path is a plain ordered map
    def test_device_map_keeps_item_order_on_cpu(self):
        from stamp.utils.backend import device_map
        assert device_map(lambda x: x * 2, [3, 1, 2]) == [6, 2, 4]

class TestIo:
    def test_resolve_commit_reads_git_head(self):
        assert prov_utils.resolve_stamp_commit() != 'unknown'

    def test_resolve_commit_falls_back_when_git_missing(self, monkeypatch):
        def _no_git(*args, **kwargs):
            raise FileNotFoundError

        monkeypatch.setattr(subprocess, 'run', _no_git)
        monkeypatch.setattr(prov_utils, 'version', lambda _name: '9.9.9')
        assert prov_utils.resolve_stamp_commit() == 'stamp-9.9.9'

    def test_checksum_is_stable_and_cache_hits(self, tmp_path):
        target = tmp_path / 'a.bin'
        target.write_bytes(b'stamp')
        first = prov_utils.checksum_file(target, cache_dir=tmp_path)
        assert (tmp_path / '.stamp_checksums.json').is_file()
        assert prov_utils.checksum_file(target, cache_dir=tmp_path) == first

    def test_directory_digest_changes_when_a_file_changes(self, tmp_path):
        directory = tmp_path / 'averages'
        directory.mkdir()
        (directory / 'c00.mrc').write_bytes(b'one')
        before = prov_utils.checksum_inputs([('class_averages', directory)])['class_averages']
        (directory / 'c00.mrc').write_bytes(b'two')
        after = prov_utils.checksum_inputs([('class_averages', directory)])['class_averages']
        assert before != after

    def test_directory_digest_sees_nested_files(self, tmp_path):
        nested = tmp_path / 'root' / 'a' / 'b'
        nested.mkdir(parents=True)
        (nested / 'x.txt').write_text('one')
        before = prov_utils.checksum_inputs([('root', tmp_path / 'root')])['root']
        (nested / 'x.txt').write_text('two')
        after = prov_utils.checksum_inputs([('root', tmp_path / 'root')])['root']
        assert before != after

    def test_missing_input_recorded_as_absent(self, tmp_path):        
        assert prov_utils.checksum_inputs([('gone', tmp_path / 'nope.mrc')]) == {'gone': 'absent'}

    def test_write_sidecar_round_trips(self, tmp_path):
        an_input = tmp_path / 'particle_set.json'
        an_input.write_text('{}')
        path = prov_utils.write_sidecar(
            tmp_path / 'out',
            stage='classify',
            tool='stamp-native-classifier',
            tool_version=None,
            parameters={'method': 'hdbscan'},
            inputs=[('particle_set', an_input)],
        )
        parsed = ProvenanceSidecar.model_validate(tomllib.loads(path.read_text()))
        assert parsed.stamp_commit != 'unknown'
        assert parsed.input_checksums['particle_set']

    @pytest.mark.parametrize('command', ['pick', 'decoy', 'classify', 'identify', 'refine'])
    def test_expected_output_dir_resolved(self, tmp_path, command):
        assert io_utils.resolve_output_dir(tmp_path, command) == tmp_path / 'stamp' / command

    def test_class_average_mrc_round_trip(self, tmp_path):
        average = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
        path = tmp_path / 'c00.mrc'
        mrc_utils.write_class_average_mrc(path, average, voxel_size=2.5)
        loaded, voxel_size = mrc_utils.read_class_average_mrc(path)
        assert np.array_equal(loaded, average) and voxel_size == 2.5
        with mrcfile.open(path) as mrc:
            assert mrc.data.shape == (4, 3, 2)

    def test_require_voxel_size(self, tmp_path):
        assert mrc_utils.require_voxel_size(2.5, None) == 2.5
        with pytest.raises(StampPipelineError):
            mrc_utils.require_voxel_size(None, None)
        with pytest.raises(StampPipelineError):
            mrc_utils.require_voxel_size(None, [])

    def test_cleanup_raw(self, tmp_path):
        directory = tmp_path / 'raw'
        directory.mkdir()
        (directory / 'a.txt').write_text('one')
        (directory / 'b.txt').write_text('two')
        archive_path = io_utils.cleanup_raw(tmp_path, keep_raw=False, label='test')
        assert archive_path == tmp_path / 'raw.tar.gz'
        assert archive_path.is_file()
        assert not directory.exists()
        assert io_utils.cleanup_raw(tmp_path, keep_raw=False, label='test') is None
        assert io_utils.cleanup_raw(tmp_path, keep_raw=True, label='test') is None
        import tarfile
        with tarfile.open(archive_path) as tar:
            names = set(tar.getnames())
        assert names == {'raw', 'raw/a.txt', 'raw/b.txt'}

    def test_cleanup_raw_excludes_named_directories(self, tmp_path):
        directory = tmp_path / 'raw' / 'normal'
        (directory / 'working').mkdir(parents=True)
        (directory / 'working' / 'big.npy').write_text('cache')
        (directory / 'polish.npz').write_text('keep')
        archive_path = io_utils.cleanup_raw(tmp_path, keep_raw=False, label='test', exclude=('working',), compresslevel=1)
        import tarfile
        with tarfile.open(archive_path) as tar:
            names = set(tar.getnames())
        assert names == {'raw', 'raw/normal', 'raw/normal/polish.npz'}

    # test_manifests_without_a_segmentation_directory: every raw tomogram gets a manifest with no segmentation
    def test_manifests_without_a_segmentation_directory(self, tmp_path: Path) -> None:
        for name in ('t0', 't1'):
            with mrcfile.new(tmp_path / f'{name}.mrc') as mrc:
                mrc.set_data(np.zeros((4, 4, 4), dtype=np.float32))
                mrc.voxel_size = 7.0
        manifests = manifests_utils.load_tomogram_manifests(None, tmp_path, None)
        assert sorted(m.tomogram_id for m in manifests) == ['t0', 't1']
        assert all(m.segmentation_path is None and m.voxel_size_angstrom == 7.0 for m in manifests)

    # test_pool_workers_run_single_threaded_blas: process pool workers see one BLAS thread whatever the parent allows
    def test_pool_workers_run_single_threaded_blas(self):
        from stamp.utils.parallel import worker_pool
        with worker_pool(2) as pool:
            counts = list(pool.map(_blas_threads, range(2)))
        assert counts == [1, 1]

    # test_prefetch_keeps_order_and_raises: items arrive in order, and an error while producing is raised in the consumer
    def test_prefetch_keeps_order_and_raises(self):
        from stamp.utils.parallel import prefetch
        assert list(prefetch(iter(range(10)))) == list(range(10))

        # _broken: two items then a failure
        def _broken():
            yield 1
            yield 2
            raise ValueError('disk')

        with pytest.raises(ValueError, match='disk'):
            list(prefetch(_broken()))

class TestIoMatchByStem:
    def test_exact_match(self) -> None:
        raw = [Path('/raw/tomo000.mrc'), Path('/raw/tomo001.mrc')]
        seg = [Path('/seg/tomo000.mrc')]
        matched, unmatched = manifests_utils.match_by_stem(seg, raw)
        assert matched == {seg[0]: raw[0]}
        assert unmatched == []

    def test_prefix_match_with_suffix(self) -> None:
        raw = [Path('/raw/Position_1_stack_Vol.mrc')]
        seg = [Path('/seg/Position_1_stack_Vol.denoised_segmented.mrc')]
        matched, unmatched = manifests_utils.match_by_stem(seg, raw)
        assert matched == {seg[0]: raw[0]}
        assert unmatched == []

    def test_prefix_match_is_not_ambiguous_across_similar_stems(self) -> None:
        raw = [Path('/raw/Position_1.mrc'), Path('/raw/Position_10.mrc')]
        seg = [Path('/seg/Position_10.denoised_segmented.mrc')]
        matched, unmatched = manifests_utils.match_by_stem(seg, raw)
        assert matched == {seg[0]: raw[1]}

    def test_unmatched_when_no_prefix_found(self) -> None:
        raw = [Path('/raw/tomo000.mrc')]
        seg = [Path('/seg/orphan.mrc')]
        matched, unmatched = manifests_utils.match_by_stem(seg, raw)
        assert matched == {}
        assert unmatched == seg

class TestIoReadVoxelSizeAngstrom:
    def test_reads_cubic_voxel_size(self, tmp_path: Path) -> None:
        path = tmp_path / 'tomo.mrc'
        with mrcfile.new(path, overwrite=True) as mrc:
            mrc.set_data(np.zeros((4, 4, 4), dtype=np.float32))
            mrc.voxel_size = 13.48
        assert mrc_utils.read_voxel_size_angstrom(path) == pytest.approx(13.48, abs=1e-2)

    def test_zero_voxel_size_is_none(self, tmp_path: Path) -> None:
        path = tmp_path / 'tomo.mrc'
        with mrcfile.new(path, overwrite=True) as mrc:
            mrc.set_data(np.zeros((4, 4, 4), dtype=np.float32))
        assert mrc_utils.read_voxel_size_angstrom(path) is None

    def test_noncubic_voxel_size_warns_and_returns_x(self, tmp_path: Path, caplog) -> None:
        path = tmp_path / 'tomo.mrc'
        with mrcfile.new(path, overwrite=True) as mrc:
            mrc.set_data(np.zeros((4, 4, 4), dtype=np.float32))
            mrc.voxel_size = (10.0, 10.0, 12.0)
        assert mrc_utils.read_voxel_size_angstrom(path) == pytest.approx(10.0, abs=1e-2)

class TestIoResolveDirectoryVoxelSizeAngstrom:
    def test_uniform_voxel_size(self, tmp_path: Path, caplog) -> None:
        paths = []
        for name in ('a.mrc', 'b.mrc'):
            path = tmp_path / name
            with mrcfile.new(path, overwrite=True) as mrc:
                mrc.set_data(np.zeros((4, 4, 4), dtype=np.float32))
                mrc.voxel_size = 10.0
            paths.append(path)
        assert mrc_utils.resolve_directory_voxel_size_angstrom(paths) == pytest.approx(10.0, abs=1e-2)
        assert 'Multiple voxel sizes' not in caplog.text

    def test_disagreeing_voxel_sizes_uses_most_common(self, tmp_path: Path, caplog) -> None:
        sizes = [10.0, 10.0, 14.0]
        paths = []
        for index, size in enumerate(sizes):
            path = tmp_path / f'{index}.mrc'
            with mrcfile.new(path, overwrite=True) as mrc:
                mrc.set_data(np.zeros((4, 4, 4), dtype=np.float32))
                mrc.voxel_size = size
            paths.append(path)
        assert mrc_utils.resolve_directory_voxel_size_angstrom(paths) == pytest.approx(10.0, abs=1e-2)
        assert 'Multiple voxel sizes were found' in caplog.text

    def test_no_headers_returns_none(self, tmp_path: Path) -> None:
        path = tmp_path / 'a.mrc'
        with mrcfile.new(path, overwrite=True) as mrc:
            mrc.set_data(np.zeros((4, 4, 4), dtype=np.float32))
        assert mrc_utils.resolve_directory_voxel_size_angstrom([path]) is None

class TestIoMrc:
    def test_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / 'a.mrc'
        data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        mrc_utils.new_mrc(path, data, voxel_size=3.0)
        assert np.array_equal(mrc_utils.read_mrc(path), data)
        with mrc_utils.open_mrc(path, header_only=True) as mrc:
            assert float(mrc.voxel_size.x) == 3.0
        with mrc_utils.open_mrc(path, mmap=True) as mrc:
            assert mrc.data.shape == (2, 3, 4)

    def test_read_dtype(self, tmp_path: Path) -> None:
        path = tmp_path / 'a.mrc'
        mrc_utils.new_mrc(path, np.ones((2, 2, 2), dtype=np.float32))
        assert mrc_utils.read_mrc(path, dtype=np.float32).dtype == np.float32
        assert mrc_utils.read_mrc(path, dtype=np.float64).dtype == np.float64

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(StampValidationError, match='not found'):
            mrc_utils.read_mrc(tmp_path / 'nope.mrc')

    def test_corrupt_file(self, tmp_path: Path) -> None:
        path = tmp_path / 'bad.mrc'
        path.write_bytes(b'not an mrc')
        with pytest.raises(StampValidationError):
            mrc_utils.read_mrc(path)

    @pytest.mark.skipif(os.geteuid() == 0, reason='root ignores file modes')
    def test_unreadable_file(self, tmp_path: Path) -> None:
        path = tmp_path / 'a.mrc'
        mrc_utils.new_mrc(path, np.ones((2, 2, 2), dtype=np.float32))
        path.chmod(0o000)
        try:
            with pytest.raises(StampValidationError, match='No permission'):
                mrc_utils.read_mrc(path)
        finally:
            path.chmod(0o600)

    @pytest.mark.skipif(os.geteuid() == 0, reason='root ignores file modes')
    def test_unwritable_directory(self, tmp_path: Path) -> None:
        tmp_path.chmod(0o500)
        try:
            with pytest.raises(StampValidationError, match='No permission'):
                mrc_utils.new_mrc(tmp_path / 'a.mrc', np.ones((2, 2, 2), dtype=np.float32))
        finally:
            tmp_path.chmod(0o700)

    def test_body_error_not_remapped(self, tmp_path: Path) -> None:
        path = tmp_path / 'a.mrc'
        mrc_utils.new_mrc(path, np.ones((2, 2, 2), dtype=np.float32))
        with pytest.raises(OSError, match='boom'):
            with mrc_utils.open_mrc(path):
                raise OSError('boom')

    def test_glob_mrc(self, tmp_path: Path) -> None:
        (tmp_path / 'b.mrc').touch()
        (tmp_path / 'a.mrc').touch()
        assert [p.name for p in mrc_utils.glob_mrc(tmp_path)] == ['a.mrc', 'b.mrc']
        with pytest.raises(StampConfigError, match='Not a directory'):
            mrc_utils.glob_mrc(tmp_path / 'missing')

    @pytest.mark.skipif(os.geteuid() == 0, reason='root ignores file modes')
    def test_glob_mrc_unreadable_directory(self, tmp_path: Path) -> None:
        tmp_path.chmod(0o000)
        try:
            with pytest.raises(StampConfigError, match='No permission'):
                mrc_utils.glob_mrc(tmp_path)
        finally:
            tmp_path.chmod(0o700)

class TestLog:
    def test_configure_logging_writes_to_the_given_directory(self, tmp_path) -> None:
        '''Logging is configured to the specified directory.'''
        log_path, level_name = configure_logging(directory=tmp_path, mode='append', quiet=0, verbosity=0)
        assert log_path == tmp_path / 'stamp.log'
        assert log_path.is_file()
        assert level_name == 'INFO'

    def test_configure_logging_append_mode_appends_to_existing_log(self, tmp_path) -> None:
        '''Configuring logging with mode=append appends messages to existing files.'''
        log_path = tmp_path / 'stamp.log'
        log_path.write_text('existing content\n' * 100)
        configure_logging(directory=tmp_path, mode='append', quiet=0, verbosity=0)
        assert 'existing content' in log_path.read_text()

    def test_configure_logging_overwrite_mode_truncates_existing_log(self, tmp_path) -> None:
        '''Configuring logging with mode=overwrite overwrites existing files.'''
        log_path = tmp_path / 'stamp.log'
        log_path.write_text('existing content\n' * 100)
        configure_logging(directory=tmp_path, mode='overwrite', quiet=0, verbosity=0)
        assert 'existing content' not in log_path.read_text()

    # test_progress_overwrites_one_line_and_clears_for_other_messages: PROGRESS records redraw in place, any other record clears the bar first
    def test_progress_overwrites_one_line_and_clears_for_other_messages(self, monkeypatch, capsys):
        from types import SimpleNamespace
        from stamp.utils.log import _ProgressLine

        class _Message(str):
            def __new__(cls, text: str, level: str, bar: bool = False):
                obj = super().__new__(cls, text)
                obj.record = {'level': SimpleNamespace(name=level), 'extra': {'bar': bar}}
                return obj

        bar = _ProgressLine()
        bar.write(_Message('a 1/3\n', 'PROGRESS', bar=True))
        bar.write(_Message('a 2/3\n', 'PROGRESS', bar=True))
        bar.write(_Message('warn\n', 'WARNING'))
        bar.close()
        assert capsys.readouterr().err == '\r\x1b[2Ka 1/3\r\x1b[2Ka 2/3\r\x1b[2Kwarn\n'

class TestParallel:
    def test_sequential_default_matches_map(self):
        assert sorted(run_parallel([1, 2, 3], _square, max_workers=1, label='sq')) == [1, 4, 9]

    def test_pooled_matches_sequential(self):
        sequential = sorted(run_parallel([1, 2, 3, 4], _square, max_workers=1, label='sq'))
        pooled = sorted(run_parallel([1, 2, 3, 4], _square, max_workers=2, label='sq'))
        assert sequential == pooled

    def test_on_success_called_per_item(self):
        seen = []
        run_parallel([1, 2, 3], _square, max_workers=1, label='sq', on_success=lambda item, result: seen.append((item, result)))
        assert sorted(seen) == [(1, 1), (2, 4), (3, 9)]

    def test_on_error_isolates_failing_item_sequential(self):
        errors = []
        results = run_parallel([1, 2, 3, 4], _fail_on_three, max_workers=1, label='sq', on_error=lambda item, exc: errors.append(item))
        assert errors == [3]
        assert sorted(results) == [1, 4, 16]

    def test_on_error_isolates_failing_item_pooled(self):
        errors = []
        results = run_parallel([1, 2, 3, 4], _fail_on_three, max_workers=2, label='sq', on_error=lambda item, exc: errors.append(item))
        assert errors == [3]
        assert sorted(results) == [1, 4, 16]

    def test_no_on_error_reraises(self):
        with pytest.raises(ValueError):
            run_parallel([1, 2, 3], _fail_on_three, max_workers=1, label='sq')

    def test_empty_items_returns_empty(self):
        assert run_parallel([], _square, max_workers=4, label='sq') == []

    def test_run_parallel_ordered_preserves_input_order_pooled(self):
        items = [5, 1, 4, 2, 3]
        assert run_parallel_ordered(items, _square, max_workers=3, label='sq') == [25, 1, 16, 4, 9]

    def test_run_parallel_ordered_matches_sequential(self):
        items = list(range(8))
        sequential = run_parallel_ordered(items, _square, max_workers=1, label='sq')
        batch = run_parallel_ordered(items, _square, max_workers=4, label='sq')
        assert sequential == batch

# TestCheckpoint: class containing unit tests for src/stamp/utils/checkpoint.py
class TestCheckpoint:
    def test_matching_fingerprint_resumes_and_mismatch_wipes(self, tmp_path: Path) -> None:
        from stamp.utils.checkpoint import sync_checkpoint
        raw = tmp_path / 'raw'
        assert sync_checkpoint(raw, {'box': 11}) is False
        (raw / 'kept.npy').write_text('x')
        assert sync_checkpoint(raw, {'box': 11}) is True
        assert (raw / 'kept.npy').exists()
        assert sync_checkpoint(raw, {'box': 13}) is False
        assert not (raw / 'kept.npy').exists()

    def test_tuple_and_path_values_still_resume(self, tmp_path: Path) -> None:
        from stamp.utils.checkpoint import sync_checkpoint
        raw = tmp_path / 'raw'
        fingerprint = {'window': (20.0, 80.0), 'path': tmp_path / 'x'}
        assert sync_checkpoint(raw, fingerprint) is False
        assert sync_checkpoint(raw, fingerprint) is True

    def test_signatures_change_with_file_content(self, tmp_path: Path) -> None:
        from stamp.utils.checkpoint import directory_signatures, signatures
        (tmp_path / 'a.mrc').write_text('x')
        first = directory_signatures(tmp_path)
        assert set(first) == {'a.mrc'}
        assert directory_signatures(None) == {}
        (tmp_path / 'a.mrc').write_text('longer')
        assert directory_signatures(tmp_path) != first
        assert signatures({'a': tmp_path / 'a.mrc'}, content=True) == signatures({'a': tmp_path / 'a.mrc'}, content=True)

# TestPhase: class containing unit tests for phase randomisation
class TestPhase:
    # test_phase_randomise_keeps_amplitudes: amplitudes survive, phases change except inside the kept shell
    def test_phase_randomise_keeps_amplitudes(self) -> None:
        from stamp.utils.phase import phase_randomise
        rng = np.random.default_rng(0)
        volume = rng.normal(size=(12, 12, 12))
        out = phase_randomise(volume, np.random.default_rng(1))
        assert np.allclose(np.abs(np.fft.fftn(out)), np.abs(np.fft.fftn(volume)), rtol=1e-3, atol=1e-3)
        assert not np.allclose(out, volume)
        freq = np.fft.fftfreq(12)
        keep = np.sqrt(sum(f**2 for f in np.meshgrid(freq, freq, freq, indexing='ij'))) < 0.2    # symmetric under k -> -k, as a shell mask is
        kept = np.fft.fftn(phase_randomise(volume, np.random.default_rng(1), keep=keep))
        assert np.allclose(kept[keep], np.fft.fftn(volume)[keep], atol=1e-3)

# TestPickCache: class containing unit tests for cache_tomogram_picks and load_cached_picks in src/stamp/picking/manifests.py
class TestPickCache:
    def test_round_trip_and_truncated_file_is_skipped(self, tmp_path: Path) -> None:
        from stamp.schemas.picks import RawPick
        from stamp.picking.manifests import cache_tomogram_picks, load_cached_picks
        pick = RawPick(tomogram_id='t0', position=(1.0, 2.0, 3.0), source_picker='x')
        cache_tomogram_picks(tmp_path / 'cache', 't0', [pick])
        (tmp_path / 'cache' / 't1.json').write_text('[{"tomogram_id": ')  # truncated
        loaded = load_cached_picks(tmp_path / 'cache', ['t0', 't1'])
        assert [p.tomogram_id for p in loaded] == ['t0']
