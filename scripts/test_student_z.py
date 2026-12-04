"""CPU checks for the handoff's integrity boundaries and parent-aware dispatch."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import student_z as support


class StudentSetupTests(unittest.TestCase):
    def test_default_setup_uses_downloads_without_local_repo_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            index, original = support.unpack(workspace)
            original_is_dir = Path.is_dir
            author_data = Path(index['original_repo']) / support.Z / 'data'
            def no_author_data_probe(path):
                if path == author_data or author_data in path.parents:
                    raise AssertionError('Unexpected probe of the author data directory')
                return original_is_dir(path)
            # Only explicitly supplied --local-repo may probe a source directory.
            with patch.object(Path, 'is_dir', no_author_data_probe), \
                    patch.object(support, 'data_python', return_value=Path(sys.executable)), \
                    patch.object(support, 'check_dataset') as checked, \
                    patch.object(support.subprocess, 'run') as launched:
                support.restore_data(workspace, original, local_repo=None, offline=False)
            self.assertEqual(launched.call_count, 2)
            self.assertEqual(checked.call_count, 2)
            for call in launched.call_args_list:
                self.assertIn(str(support.REPO / 'scripts/student_z_data.py'), call.args[0])
                self.assertIn(str(workspace / 'downloads'), call.args[0])

    def test_archive_records_and_relocation_preserve_originals(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            index, original = support.unpack(workspace)
            support.check_sources(original)
            parent = support.materialize_parents(workspace, original, index)
            support.check_parents(parent)
            self.assertEqual(len(support.read(parent / 'manifest.json')['coverage']), 84)
            support.unpack(workspace)  # Originals still match every archive digest.
            z8 = original / index['z8_root']
            for panel in ('cifar32', 'dogs256'):
                before = support.read(z8 / panel / 'protocol.json')
                after = support.read(parent / panel / 'protocol.json')
                # No image IDs, masks, losses, budgets, or architecture settings change.
                for key in before:
                    if key not in ('data_root', 'parent_study'):
                        self.assertEqual(before[key], after[key], key)
            ledger = support.read(workspace / 'relocation.json')
            for rel, item in ledger['files'].items():
                self.assertEqual(support.digest(original / item['original']), item['original_sha256'])
                self.assertEqual(support.digest(workspace / rel), item['relocated_sha256'])
            (parent / 'queue_status.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Relocated parent record changed'):
                support.materialize_parents(workspace, original, index)

    def test_modified_archive_and_original_record_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            index, original = support.unpack(workspace)
            record = original / next(iter(index['files']))
            record.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Original record changed'):
                support.unpack(workspace)
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary)
            index = support.read(support.BUNDLE / 'bundle.json')
            (bundle / index['archive']['name']).write_bytes(b'corrupted')
            support.write(bundle / 'bundle.json', index)
            with patch.object(support, 'BUNDLE', bundle), self.assertRaisesRegex(ValueError, 'archive SHA256 mismatch'):
                support.unpack(bundle)

    def test_archive_cannot_escape_workspace(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary)
            archive = bundle / 'records.tar.gz'
            with tarfile.open(archive, 'w:gz') as tar:
                member = tarfile.TarInfo('../outside')
                member.size = 1
                tar.addfile(member, io.BytesIO(b'x'))
            support.write(bundle / 'bundle.json', {
                'archive': {'name': archive.name, 'sha256': support.digest(archive)},
                'files': {'../outside': {'bytes': 1, 'sha256': hashlib.sha256(b'x').hexdigest()}}})
            with patch.object(support, 'BUNDLE', bundle), self.assertRaisesRegex(ValueError, 'Unsafe archive'):
                support.unpack(bundle)

    def test_z10_verification_uses_recorded_fresh_z9_parent(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            parent = base / 'new_z9' / 'dogs256' / 'protocol.json'
            child = base / 'new_z10' / 'dogs256'
            support.write(parent, {'steps': 50000})
            support.write(child / 'protocol.json', {
                'parent_protocol_path': str(parent), 'parent_protocol_sha256': support.digest(parent)})
            called = []
            module = SimpleNamespace(PARENT=Path('/old/paused_z9'))
            module.verify = lambda root: called.append((module.PARENT, root))
            with patch.object(support.importlib, 'import_module', return_value=module):
                support.stage(SimpleNamespace(module='code_budget_verify', root=child))
                self.assertEqual(called, [(parent.parent.parent, child)])
                parent.write_text('{}')
                with self.assertRaisesRegex(ValueError, 'Verifier parent hash mismatch'):
                    support.stage(SimpleNamespace(module='code_budget_verify', root=child))

    def test_all_frozen_queue_stages_are_redirected_without_global_patch(self):
        original = subprocess.run
        for name in support.STAGES:
            command = [sys.executable, '-m', support.PREFIX + name, '--root', '/tmp/new_study']
            result = support.redirect(command)
            self.assertEqual(result[:4], [sys.executable, str(support.SCRIPT), '_stage', name])
            self.assertEqual(result[4:], command[3:])
        other = [sys.executable, '-m', 'unittest']
        self.assertEqual(support.redirect(other), other)
        self.assertIs(subprocess.run, original)


if __name__ == '__main__':
    unittest.main()
