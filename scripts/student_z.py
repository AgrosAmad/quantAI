"""Set up the archived Z8 dependencies and fresh Z9/Z10 studies from branch ale.

setup/check are CPU-only. Only the explicit run subcommand starts training.
Frozen experiment modules and original result directories are never edited.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile

REPO = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
Z = Path('experiments/qvf_project_z')
BUNDLE = REPO / 'student_support'
DEFAULT_WORKSPACE = REPO / '.student_z'
PREFIX = 'experiments.qvf_project_z.'
STAGES = {prefix + suffix for prefix in ('combination', 'code_budget')
          for suffix in ('_study', '_verify', '_audit', '_report')}
sys.path.insert(0, str(REPO))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unpack(workspace):
    index = read(BUNDLE / 'bundle.json')
    archive = BUNDLE / index['archive']['name']
    require(digest(archive) == index['archive']['sha256'], 'Support archive SHA256 mismatch')
    dest = workspace / 'original_records'
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=workspace, prefix='unpack-') as temporary:
            temporary = Path(temporary)
            with tarfile.open(archive, 'r:gz') as tar:
                seen = set()
                for member in tar:
                    name = PurePosixPath(member.name)
                    require(member.isfile() and not name.is_absolute() and '..' not in name.parts,
                            f'Unsafe archive member: {name}')
                    require(str(name) in index['files'] and str(name) not in seen,
                            f'Unexpected archive member: {name}')
                    expected = index['files'][str(name)]
                    require(member.size == expected['bytes'], f'Archive size mismatch: {name}')
                    target = temporary / str(name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as source, target.open('wb') as f:
                        shutil.copyfileobj(source, f)
                    require(digest(target) == expected['sha256'], f'Archive hash mismatch: {name}')
                    seen.add(str(name))
                require(seen == set(index['files']), 'Incomplete support archive')
            temporary.rename(dest)
    for name, expected in index['files'].items():
        require(digest(dest / name) == expected['sha256'], f'Original record changed: {name}')
    return index, dest


def check_sources(original):
    files = {}
    for manifest in original.rglob('source_manifest.json'):
        for rel, expected in read(manifest).items():
            require(rel not in files or files[rel] == expected, f'Inconsistent source versions: {rel}')
            files[rel] = expected
    for rel, expected in files.items():
        require(digest(REPO / rel) == expected, f'Frozen source changed: {rel}; use branch ale')
    print(f'Frozen training sources verified: {len(files)} files', flush=True)


def check_environment():
    required = {'torch': '2.1.2', 'torchvision': '0.16.2', 'numpy': '1.26.3',
                'Pillow': '10.2.0', 'PennyLane': '0.34.0', 'PennyLane-Lightning': '0.34.0',
                'autoray': '0.6.7', 'autograd': '1.6.2', 'scipy': '1.11.4',
                'matplotlib': '3.8.2'}
    for name, version in required.items():
        try:
            actual = importlib.metadata.version(name).split('+')[0]
        except importlib.metadata.PackageNotFoundError:
            actual = 'missing'
        require(actual == version, f'{name}: expected {version}, found {actual}. Create/activate quantai-z-student using student_support/environment.yml; see STUDENT_START_HERE.txt.')


def dataset_manifests(original):
    return sorted((original / Z / 'data').glob('*/prepared_*/manifest.json'))


def check_dataset(folder, manifest):
    require(digest(folder / 'manifest.json') == digest(manifest), f'Dataset manifest mismatch: {folder}')
    m = read(manifest)
    expected = m.get('array_sha256') or {k + '.npy': v for k, v in m['arrays_sha256'].items()}
    for name, value in expected.items():
        require(digest(folder / name) == value, f'Dataset array mismatch: {folder / name}')


def data_python(workspace, offline):
    # A separate helper avoids installing PyArrow into the frozen training env.
    probe = "import importlib.metadata as m; assert all(m.version(k)==v for k,v in {'numpy':'1.26.3','Pillow':'10.2.0','pyarrow':'19.0.0'}.items())"
    helper = workspace / 'data_env/bin/python'
    for candidate in (Path(sys.executable), helper):
        if candidate.exists() and subprocess.run([str(candidate), '-c', probe], capture_output=True).returncode == 0:
            return candidate
    require(not offline, 'No data helper environment. Remove --offline to create one, or supply prepared datasets with --local-repo.')
    if not helper.exists():
        subprocess.run([sys.executable, '-m', 'venv', str(workspace / 'data_env')], check=True)
    subprocess.run([str(helper), '-m', 'pip', 'install', 'numpy==1.26.3', 'Pillow==10.2.0', 'pyarrow==19.0.0'], check=True)
    subprocess.run([str(helper), '-c', probe], check=True)
    return helper


def restore_data(workspace, original, local_repo, offline):
    for manifest in dataset_manifests(original):
        rel = manifest.parent.relative_to(original)
        destination = workspace / 'data' / manifest.parent.relative_to(original / Z / 'data')
        if destination.exists():
            check_dataset(destination, manifest)
            continue
        # Remote-first: never probe the author's machine paths automatically.
        source = local_repo / rel if local_repo is not None else None
        if source is not None and source.is_dir():
            check_dataset(source, manifest)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(source.resolve(), target_is_directory=True)
            print(f'Using verified local dataset: {source}', flush=True)
            continue
        require(not offline, f'Dataset missing: {destination}. Allow downloads or explicitly supply --local-repo.')
        helper = data_python(workspace, offline)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix='restore-') as temporary:
            temporary = Path(temporary)
            subprocess.run([str(helper), str(REPO / 'scripts/student_z_data.py'),
                            '--manifest', str(manifest), '--output', str(temporary),
                            '--cache', str(workspace / 'downloads')], check=True)
            check_dataset(temporary, manifest)
            temporary.rename(destination)


def relocate(value, mappings):
    if isinstance(value, str):
        for old, new in mappings:
            if value == old or value.startswith(old + '/'):
                return new + value[len(old):]
        return value
    if isinstance(value, list):
        return [relocate(v, mappings) for v in value]
    if isinstance(value, dict):
        return {relocate(k, mappings): relocate(v, mappings) for k, v in value.items()}
    return value


def materialize_parents(workspace, original, index):
    dest = workspace / 'parents'
    if dest.exists():
        for rel, expected in read(workspace / 'relocation.json')['files'].items():
            require(digest(workspace / rel) == expected['relocated_sha256'], f'Relocated parent record changed: {rel}')
        return dest / Path(index['z8_root']).name
    old = index['original_repo']
    mappings = [(old + '/' + str(Z / 'results'), str(dest)),
                (old + '/' + str(Z / 'data'), str(workspace / 'data')),
                (old, str(REPO))]
    originals = original / Z / 'results'
    ledger = {}
    # Original records remain byte-for-byte intact. These are clearly labelled
    # path-relocated copies for the unchanged queue/report code.
    for source in sorted(originals.rglob('*.json')):
        target = dest / source.relative_to(originals)
        write(target, relocate(read(source), mappings))
        ledger[str(target.relative_to(workspace))] = {
            'original': str(source.relative_to(original)), 'original_sha256': digest(source)}
    for protocol in sorted(dest.rglob('protocol.json')):
        p = read(protocol)
        if 'parent_benchmark' in p:
            p['parent_protocol_sha256'] = digest(Path(p['parent_benchmark']) / 'protocol.json')
            write(protocol, p)
    for manifest in dest.rglob('manifest.json'):
        m = read(manifest)
        if 'reused_protocol_hashes' in m:
            m['reused_protocol_hashes'] = {r: digest(Path(r) / 'protocol.json') for r in m['reused_protocol_hashes']}
            write(manifest, m)
    for rel, record in ledger.items():
        record['relocated_sha256'] = digest(workspace / rel)
    write(workspace / 'relocation.json', {
        'note': 'Only filesystem references and their protocol hashes were relocated. Audit outcomes are imported historical results, not freshly replayed checks. Original bytes are in original_records.',
        'bundle_sha256': index['archive']['sha256'], 'files': ledger})
    return dest / Path(index['z8_root']).name


def check_parents(parent):
    m = read(parent / 'manifest.json')
    require(len(m['coverage']) == 84, 'Expected 84 completed Z8 comparison entries')
    require(read(parent / 'queue_status.json')['phase'] == 'complete', 'Archived Z8 did not complete')
    audited = {name: set() for name in ('verification.json', 'quantum_audit.json')}
    for root in [*(parent / p for p in m['panels']), *(Path(p) for p in m['reused_roots'])]:
        for name in ('verification.json', 'quantum_audit.json'):
            record = read(root / name)
            require(record['complete'] and all(r['passed'] for r in record['runs']), f'Incomplete historical audit: {root / name}')
            audited[name].update(r['directory'] for r in record['runs'])
    for item in m['coverage']:
        directory = Path(item['directory'])
        require(all(str(directory) in covered for covered in audited.values()), f'Missing historical audit for {directory}')
        require(read(directory / 'summary.json')['complete'], f'Incomplete parent run: {directory}')
        read(directory / 'final/train_probe_metrics.json')
    print('All 84 parent results and archived audits available', flush=True)


def freeze_launcher(root):
    # The frozen snapshot function covers experiments/. Include this new adapter.
    for panel in read(root / 'manifest.json')['panels']:
        folder = root / panel
        manifest = read(folder / 'source_manifest.json')
        for rel in ('scripts/student_z.py', 'scripts/student_z_data.py',
                    'student_support/bundle.json', 'student_support/environment.yml'):
            source = REPO / rel
            manifest[rel] = digest(source)
            target = folder / 'source_snapshot' / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        write(folder / 'source_manifest.json', manifest)


def prepare(workspace, parent):
    outputs = [workspace / 'runs' / name for name in ('z9', 'z10')]
    if any(p.exists() for p in outputs):
        require(all((p / 'manifest.json').exists() for p in outputs),
                'Partial setup found; choose a new --workspace. Existing runs are preserved.')
        m9, m10 = [read(p / 'manifest.json') for p in outputs]
        require(m9['wait_for_study'] == str(parent) and m10['wait_for_study'] == str(outputs[0]),
                'Existing protocols use different parents; choose a new --workspace')
        return outputs
    from experiments.qvf_project_z import combination_study, code_budget_study
    combination_study.PARENT = parent
    m9 = combination_study.create_protocol(outputs[0])
    freeze_launcher(outputs[0])
    code_budget_study.PARENT = outputs[0]
    m10 = code_budget_study.create_protocol(outputs[1])
    freeze_launcher(outputs[1])
    require(len(m9['fresh_runs']) == 18 and len(m10['fresh_runs']) == 6, 'Unexpected run count')
    for root in outputs:
        write(root / 'setup_provenance.json', {
            'original_records': str(workspace / 'original_records'),
            'path_relocation': str(workspace / 'relocation.json'),
            'bundle_sha256': read(BUNDLE / 'bundle.json')['archive']['sha256'],
            'training_started_by_setup': False,
            'note': 'Fresh runs; paused November Z9/Z10 directories are not resumed.'})
    return outputs


def check_prepared(workspace):
    index, original = unpack(workspace)
    check_sources(original)
    for manifest in dataset_manifests(original):
        check_dataset(workspace / 'data' / manifest.parent.relative_to(original / Z / 'data'), manifest)
    parent = materialize_parents(workspace, original, index)
    check_parents(parent)
    from experiments.qvf_project_z.hires_study import assert_sources
    from experiments.qvf_project_z.routing_study import MATCH_KEYS
    for label, expected in [('z9', 18), ('z10', 6)]:
        root = workspace / 'runs' / label
        m = read(root / 'manifest.json')
        require(len(m['fresh_runs']) == expected, f'Wrong run count for {label}')
        require(digest(Path(m['wait_for_study']) / 'manifest.json') == m['parent_manifest_sha256'], f'{label} parent manifest changed')
        for panel in m['panels']:
            assert_sources(root / panel)
            p = read(root / panel / 'protocol.json')
            parent_path = Path(p['parent_protocol_path'])
            require(digest(parent_path) == p['parent_protocol_sha256'], f'{label} parent protocol changed')
            require(parent_path == Path(m['wait_for_study']) / panel / 'protocol.json', f'{label} verifier parent mismatch')
            parent_protocol = read(parent_path)
            for key in (*MATCH_KEYS, 'noise_query_indices'):
                require(p[key] == parent_protocol[key], f'{label}: changed matched field {key}')
    print('Datasets verified; Z9 has 18 fresh runs and Z10 has 6; correct parent links', flush=True)


def redirect(command):
    """Route the unchanged queue's child stages through the parent-aware adapter."""
    if (isinstance(command, (list, tuple)) and len(command) >= 3
            and command[0] == sys.executable and command[1] == '-m'
            and command[2].startswith(PREFIX) and command[2][len(PREFIX):] in STAGES):
        return [sys.executable, str(SCRIPT), '_stage', command[2][len(PREFIX):], *command[3:]]
    return command


class QueueSubprocess:
    # Module-local proxy; do not monkeypatch the global subprocess module.
    STDOUT = subprocess.STDOUT

    @staticmethod
    def Popen(command, **kwargs):
        return subprocess.Popen(redirect(command), **kwargs)

    @staticmethod
    def run(command, **kwargs):
        return subprocess.run(redirect(command), **kwargs)


def stage(args):
    module = importlib.import_module(PREFIX + args.module)
    if args.module.endswith('_verify'):
        p = read(args.root / 'protocol.json')
        # Frozen verifiers otherwise hard-code the November parent directory.
        parent_path = Path(p['parent_protocol_path'])
        require(digest(parent_path) == p['parent_protocol_sha256'], 'Verifier parent hash mismatch')
        module.PARENT = parent_path.parent.parent
        module.verify(args.root)
    elif args.module.endswith('_study'):
        require(args.architecture is not None and args.seed is not None, 'Training stage needs architecture and seed')
        module.train_one(args.root, args.architecture, args.seed)
    elif args.module.endswith('_audit'):
        module.audit(args.root)
    else:
        module.report(args.root, partial=args.partial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    setup = sub.add_parser('setup', help='Restore dependencies and prepare protocols; no training')
    setup.add_argument('--local-repo', type=Path, help='Optional: reuse datasets from a checkout you can access; default downloads public sources')
    setup.add_argument('--offline', action='store_true')
    check = sub.add_parser('check', help='Check hashes, completed parents, and fresh protocol links')
    run = sub.add_parser('run', help='Explicitly launch a fresh study on GPU 0')
    run.add_argument('study', choices=('z9', 'z10'))
    run.add_argument('--workers', type=int, choices=(1, 2), default=2)
    for command in (setup, check, run):
        command.add_argument('--workspace', type=Path, default=DEFAULT_WORKSPACE)
    worker = sub.add_parser('_stage', help=argparse.SUPPRESS)
    worker.add_argument('module', choices=sorted(STAGES))
    worker.add_argument('--root', type=Path, required=True)
    worker.add_argument('--architecture')
    worker.add_argument('--seed', type=int)
    worker.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    os.chdir(REPO)
    if args.command in ('setup', 'check'):
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    if args.command == '_stage':
        stage(args)
        return
    check_environment()
    workspace = args.workspace.resolve()
    if args.command == 'setup':
        workspace.mkdir(parents=True, exist_ok=True)
        index, original = unpack(workspace)
        check_sources(original)
        restore_data(workspace, original, args.local_repo, args.offline)
        parent = materialize_parents(workspace, original, index)
        check_parents(parent)
        prepare(workspace, parent)
        check_prepared(workspace)
        print(f'READY: {workspace}. Setup has not started training.', flush=True)
    elif args.command == 'check':
        check_prepared(workspace)
    else:
        check_prepared(workspace)
        root = workspace / 'runs' / args.study
        m = read(root / 'manifest.json')
        require(read(Path(m['wait_for_study']) / 'queue_status.json')['phase'] == 'complete',
                'Parent study is not complete. Finish Z9 before launching Z10.')
        # Never restart a partly completed fresh-only queue.
        require(not (root / 'queue_status.json').exists(), f'{root} was already launched; choose a fresh workspace')
        require(not any((Path(j['directory']) / name).exists()
                        for j in m['fresh_runs'] for name in ('started.json', 'run.log')),
                'A run has already started; existing work is preserved')
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
        name = 'combination_run' if args.study == 'z9' else 'code_budget_run'
        module = importlib.import_module(PREFIX + name)
        module.subprocess = QueueSubprocess
        module.run(root, workers=args.workers)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f'Setup/check stopped: {error}') from error
