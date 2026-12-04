"""Restore the frozen image arrays from their original, pinned public sources.

Runs in a data-only Python environment; never imports the training code or Torch.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import pickle
import shutil
import tarfile
import urllib.request

import numpy as np
from PIL import Image, ImageOps


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def download(url, path, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if sha256(path) != digest:
            raise ValueError(f'Cached download has the wrong SHA256: {path}')
        return path
    print(f'Downloading {url}', flush=True)
    temporary = path.with_suffix(path.suffix + '.part')
    request = urllib.request.Request(url, headers={'User-Agent': 'quantAI-student-setup/1'})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open('wb') as f:
        shutil.copyfileobj(response, f, length=1024 * 1024)
    if sha256(temporary) != digest:
        raise ValueError(f'Download has the wrong SHA256: {temporary}')
    temporary.replace(path)
    print(f'Verified download: {path.name}', flush=True)
    return path


def cifar(manifest, output, cache):
    archive = download(
        'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz',
        cache / 'cifar-10-python.tar.gz',
        '6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce')
    # Only unpickle the official archive after its complete SHA256 check above.
    with tarfile.open(archive, 'r:gz') as tar:
        def batch(name):
            with tar.extractfile('cifar-10-batches-py/' + name) as f:
                data = pickle.load(f, encoding='latin1')
            return data['data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), data['labels']
        batches = [batch(f'data_batch_{i}') for i in range(1, 6)]
        training = np.concatenate([b[0] for b in batches])
        labels = np.concatenate([b[1] for b in batches])
        test, test_labels = batch('test_batch')
    for split, ids in manifest['dataset_indices'].items():
        pixels, targets = (test, np.asarray(test_labels)) if split == 'test' else (training, labels)
        if not np.all(targets[ids] == 5):
            raise ValueError('Frozen CIFAR dog membership does not match the source')
        np.save(output / (split + '.npy'), pixels[ids])


def dogs(manifest, output, cache):
    import pyarrow.parquet as pq

    arrays = {split: np.lib.format.open_memmap(
        output / (split + '.npy'), mode='w+', dtype=np.uint8,
        shape=(len(records), 256, 256, 3)) for split, records in manifest['records'].items()}
    restored = {split: set() for split in arrays}
    for source_split in ('train', 'test'):
        name = source_split + '.parquet'
        url = (f"https://huggingface.co/datasets/{manifest['mirror']}/resolve/"
               f"{manifest['revision']}/data/{source_split}-00000-of-00001.parquet")
        path = download(url, cache / name, manifest['download_sha256'][name])
        selected = {record['parquet_row']: (split, index, record)
                    for split, records in manifest['records'].items()
                    for index, record in enumerate(records)
                    if record['official_split'] == source_split}
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            for index, row in enumerate(batch.to_pylist(), start=offset):
                if index not in selected:
                    continue
                split, position, record = selected[index]
                payload = row['image']['bytes']
                if int(row['label']) != record['label'] or hashlib.sha256(payload).hexdigest() != record['jpeg_sha256']:
                    raise ValueError(f'Original image mismatch: {record["image_id"]}')
                with Image.open(io.BytesIO(payload)) as source:
                    image = ImageOps.exif_transpose(source).convert('RGB')
                    width, height = image.size
                    side = min(width, height)
                    left, top = (width - side) // 2, (height - side) // 2
                    box = [left, top, left + side, top + side]
                    if side < 256 or box != record['crop_box']:
                        raise ValueError(f'Crop mismatch: {record["image_id"]}')
                    pixels = np.asarray(image.crop(box).resize((256, 256), Image.Resampling.LANCZOS))
                if hashlib.sha256(pixels.tobytes()).hexdigest() != record['processed_rgb_sha256']:
                    raise ValueError(f'Pixel mismatch: {record["image_id"]}; use Pillow 10.2.0')
                arrays[split][position] = pixels
                restored[split].add(position)
            offset += len(batch)
        print(f'Restored selected Stanford Dogs {source_split} images', flush=True)
    for split, array in arrays.items():
        if len(restored[split]) != len(array):
            raise ValueError(f'Missing images in {split}')
        array.flush()
    arrays.clear()


def restore(manifest_path, output, cache):
    manifest = json.loads(manifest_path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f'Restore requires an empty staging directory: {output}')
    if manifest['dataset'] == 'CIFAR-10':
        cifar(manifest, output, cache)
        expected = {k + '.npy': v for k, v in manifest['arrays_sha256'].items()}
    else:
        dogs(manifest, output, cache)
        expected = manifest['array_sha256']
    for name, digest in expected.items():
        if sha256(output / name) != digest:
            raise ValueError(f'Prepared array SHA256 mismatch: {output / name}')
    # Preserve the original manifest, including its recorded preparation environment.
    shutil.copyfile(manifest_path, output / 'manifest.json')
    print(f"Exact arrays verified: {manifest['dataset']}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    args = parser.parse_args()
    restore(args.manifest, args.output, args.cache)
