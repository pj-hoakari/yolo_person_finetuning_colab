"""ignore領域のグレー塗りつぶしを合成画像・ZIPで検証。実データ取得や学習は行いません。"""
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image


class IgnoreMaskTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        notebook = json.loads((Path(__file__).resolve().parents[1] / 'yolo_person_finetuning.ipynb').read_text())
        source = ''.join(next(c for c in notebook['cells'] if c.get('id') == 'dataset-prepare')['source'])
        definitions = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)]
        self.ns = dict(Path=Path, json=json, hashlib=hashlib, math=math, shutil=shutil,
                       tempfile=tempfile, zipfile=zipfile, Counter=Counter, Image=Image,
                       ThreadPoolExecutor=ThreadPoolExecutor, as_completed=as_completed,
                       tqdm=lambda iterable, **kwargs: iterable)
        exec(compile(ast.Module(body=definitions, type_ignores=[]), '<prepare>', 'exec'), self.ns)

    def test_head_ignore_keeps_person_label(self):
        record = {'gtboxes': [{'tag': 'person', 'vbox': [0, 0, 32, 32],
                              'hbox': [8, 0, 16, 8], 'head_attr': {'ignore': 1}}]}
        regions, counts = self.ns['ignored_regions'](record, 64, 64)
        self.assertEqual(regions, [(8, 0, 24, 8)])
        self.assertEqual(counts['masked_head_regions'], 1)
        lines, _ = self.ns['labels_for_record'](record, 64, 64)
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith('0 '))
        ignored = self.ns['ignore_lines_for_record'](record, 64, 64)
        self.assertEqual(ignored, ['3 0.2500000000 0.0625000000 0.2500000000 0.1250000000'])

    def test_person_mask_tag_and_invalid_boxes(self):
        record = {'gtboxes': [
            {'tag': 'person', 'extra': {'ignore': 1}, 'fbox': [-2.5, 1.5, 10, 10]},
            {'tag': 'mask', 'fbox': [60, 60, 20, 20]},
            {'tag': 'person', 'extra': {'ignore': 1}, 'fbox': [0, 0, 0, 0],
             'vbox': [10, 10, 8, 8], 'hbox': [12, 8, 4, 4]},
            {'tag': 'person', 'head_attr': {'ignore': 1}, 'hbox': [float('nan'), 0, 2, 2]},
            {'tag': 'person', 'extra': {'ignore': 1}, 'fbox': [100, 100, 5, 5]},
        ]}
        regions, counts = self.ns['ignored_regions'](record, 64, 64)
        self.assertEqual(regions, [(0, 1, 8, 12), (60, 60, 64, 64), (10, 10, 18, 18), (12, 8, 16, 12)])
        self.assertEqual(counts['invalid_ignore_boxes'], 2)
        self.assertEqual(counts['masked_regions'], 4)

    def test_no_ignore_preserves_original_image_bytes(self):
        source = self.root / 'image.jpg'
        Image.new('RGB', (64, 64), (200, 200, 200)).save(source)
        before = source.read_bytes()
        width, height, counts = self.ns['prepare_image'](source, source, {'gtboxes': []})
        self.assertEqual((width, height), (64, 64))
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(counts['masked_images'], 0)

    def test_invalid_ignore_box_still_outputs_original_image(self):
        source, target = self.root / 'original.jpg', self.root / 'output.jpg'
        Image.new('RGB', (64, 64), (200, 200, 200)).save(source)
        record = {'gtboxes': [{'tag': 'person', 'extra': {'ignore': 1},
                              'fbox': [0, 0, -1, 4]}]}
        _, _, counts = self.ns['prepare_image'](source, target, record)
        self.assertEqual(target.read_bytes(), source.read_bytes())
        self.assertEqual(counts['invalid_ignore_boxes'], 1)
        self.assertEqual(counts['masked_images'], 0)

    def test_mask_preserves_valid_person_and_head_boxes(self):
        source, target = self.root / 'original.jpg', self.root / 'output.jpg'
        Image.new('RGB', (64, 64), (200, 200, 200)).save(source)
        record = {'gtboxes': [
            {'tag': 'mask', 'fbox': [0, 0, 64, 64]},
            {'tag': 'person', 'vbox': [8.5, 16.25, 24, 24],
             'hbox': [40.25, 1.5, 15, 12]},
            {'tag': 'person', 'vbox': [0, 0, 0, 0], 'hbox': [-4, -4, 10, 10]},
            {'tag': 'person', 'vbox': [40, 40, 16, 16],
             'hbox': [20, 48, 8, 8], 'head_attr': {'ignore': 1}},
            {'tag': 'person', 'vbox': [4, 48, 8, 8],
             'hbox': [4, 48, 4, 4], 'extra': {'ignore': 1}},
        ]}
        real_save = Image.Image.save
        pixels = []

        def capture_before_jpeg(image, path, **kwargs):
            pixels.append(image.copy())
            real_save(image, path, **kwargs)

        with patch.object(Image.Image, 'save', autospec=True, side_effect=capture_before_jpeg):
            self.ns['prepare_image'](source, target, record)
        self.assertEqual(len(pixels), 1)
        for y in range(64):
            for x in range(64):
                protected = (8 <= x < 33 and 16 <= y < 41
                             or 40 <= x < 56 and 1 <= y < 14
                             or 0 <= x < 6 and 0 <= y < 6
                             or 40 <= x < 56 and 40 <= y < 56)
                expected = (200, 200, 200) if protected else (114, 114, 114)
                self.assertEqual(pixels[0].getpixel((x, y)), expected, (x, y))
        lines, _ = self.ns['labels_for_record'](record, 64, 64)
        self.assertEqual([line.split()[0] for line in lines], ['0', '1', '1', '0'])

    def test_ignored_head_inside_valid_person_preserves_original_bytes(self):
        source, target = self.root / 'original.jpg', self.root / 'output.jpg'
        Image.new('RGB', (64, 64), (200, 200, 200)).save(source)
        record = {'gtboxes': [{'tag': 'person', 'vbox': [0, 0, 32, 32],
                              'hbox': [8, 0, 16, 8], 'head_attr': {'ignore': 1}}]}
        _, _, counts = self.ns['prepare_image'](source, target, record)
        self.assertEqual(target.read_bytes(), source.read_bytes())
        self.assertEqual(counts['masked_images'], 0)

    def dataset(self):
        data = self.root / 'drive'
        annotations = data / 'raw/annotations'
        archives = data / 'raw/archives'
        annotations.mkdir(parents=True)
        archives.mkdir()
        objects = [
            {'tag': 'person', 'vbox': [48, 48, 16, 16], 'hbox': [48, 48, 8, 8]},
            {'tag': 'person', 'extra': {'ignore': 1}, 'fbox': [0, 0, 16, 16],
             'vbox': [4, 4, 8, 8], 'hbox': [4, 4, 4, 4]},
            {'tag': 'person', 'head_attr': {'ignore': 1},
             'vbox': [32, 32, 16, 32], 'hbox': [32, 32, 16, 16]},
        ]
        for split in ('train', 'val'):
            records = [{'ID': split + '_masked', 'gtboxes': objects}]
            if split == 'train':
                records.append({'ID': 'train_plain', 'gtboxes': [objects[0]]})
            (annotations / f'annotation_{split}.odgt').write_text(
                ''.join(json.dumps(record) + '\n' for record in records))
        buffer = io.BytesIO()
        Image.new('RGB', (64, 64), (200, 200, 200)).save(buffer, format='JPEG')
        original = buffer.getvalue()
        for name, ids in [('CrowdHuman_train01.zip', ['train_masked', 'train_plain']),
                          ('CrowdHuman_train02.zip', []), ('CrowdHuman_train03.zip', []),
                          ('CrowdHuman_val.zip', ['val_masked'])]:
            with zipfile.ZipFile(archives / name, 'w') as archive:
                for image_id in ids:
                    archive.writestr(f'Images/{image_id}.jpg', original)
        return data, original

    def test_pipeline_masks_both_splits_and_reuses_originals(self):
        data, original = self.dataset()
        before = {path: path.read_bytes() for path in (data / 'raw').rglob('*') if path.is_file()}
        output = self.root / 'prepared'
        self.ns['prepare_dataset'](data, output)
        for split in ('train', 'val'):
            with Image.open(output / 'images' / split / f'{split}_masked.jpg') as image:
                self.assertEqual(image.getpixel((8, 8)), (114, 114, 114))
                self.assertEqual(image.getpixel((40, 40)), (200, 200, 200))
                self.assertEqual(image.getpixel((56, 56)), (200, 200, 200))
            self.assertEqual((output / '.original_images' / split / f'{split}_masked.jpg').read_bytes(), original)
            lines = (output / 'labels' / split / f'{split}_masked.txt').read_text().splitlines()
            ignored = (output / 'ignore' / split / f'{split}_masked.txt').read_text().splitlines()
            self.assertEqual([line.split()[0] for line in ignored], ['2', '3'])
            self.assertEqual([line.split()[0] for line in lines], ['0', '1', '0'])
        self.assertEqual((output / 'images/train/train_plain.jpg').read_bytes(), original)
        report = json.loads((output / 'preparation_report.json').read_text())
        self.assertEqual(report['train']['masked_images'], 1)
        self.assertEqual(report['val']['masked_regions'], 2)
        first = {path: path.read_bytes() for path in (output / 'images').rglob('*.jpg')}
        with patch.dict(self.ns, prepare_image=unittest.mock.Mock(side_effect=AssertionError('再加工しました'))):
            self.ns['prepare_dataset'](data, output)
        self.assertEqual(first, {path: path.read_bytes() for path in (output / 'images').rglob('*.jpg')})
        self.assertEqual(before, {path: path.read_bytes() for path in (data / 'raw').rglob('*') if path.is_file()})

    def test_processed_zip_restores_without_processing(self):
        data, _ = self.dataset()
        output = self.root / 'prepared'
        self.ns['prepare_dataset'](data, output)
        expected = {str(p.relative_to(output)): p.read_bytes() for kind in ('images', 'labels', 'ignore')
                    for p in (output / kind).rglob('*') if p.is_file()}
        cache_zip, = (data / 'prepared_ignore_masked').glob('*.zip')
        with zipfile.ZipFile(cache_zip) as archive:
            self.assertFalse(any('.original_images' in name for name in archive.namelist()))
        restored = self.root / 'new_session'
        with patch.dict(self.ns,
                        prepare_image=unittest.mock.Mock(side_effect=AssertionError('再加工しました')),
                        labels_for_record=unittest.mock.Mock(side_effect=AssertionError('再変換しました'))):
            yaml_path = self.ns['prepare_dataset'](data, restored)
        actual = {str(p.relative_to(restored)): p.read_bytes() for kind in ('images', 'labels', 'ignore')
                  for p in (restored / kind).rglob('*') if p.is_file()}
        self.assertEqual(expected, actual)
        self.assertIn(str(restored.resolve()), yaml_path.read_text())

    def test_existing_complete_output_is_archived_without_processing(self):
        data, _ = self.dataset()
        output = self.root / 'prepared'
        self.ns['prepare_dataset'](data, output)
        shutil.rmtree(data / 'prepared_ignore_masked')
        with patch.dict(self.ns, prepare_image=unittest.mock.Mock(side_effect=AssertionError('再加工しました'))):
            self.ns['prepare_dataset'](data, output)
        self.assertEqual(len(list((data / 'prepared_ignore_masked').glob('*.zip'))), 1)

    def test_corrupt_zip_is_rejected_before_restore(self):
        data, _ = self.dataset()
        self.ns['prepare_dataset'](data, self.root / 'prepared')
        cache_zip, = (data / 'prepared_ignore_masked').glob('*.zip')
        cache_zip.write_bytes(b'corrupt archive')
        restored = self.root / 'restored'
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.ns['prepare_dataset'](data, restored)
        self.assertFalse(restored.exists())

    def test_unsafe_zip_paths_are_rejected(self):
        data, _ = self.dataset()
        output = self.root / 'prepared'
        self.ns['prepare_dataset'](data, output)
        config = json.loads((output / '.build_config.json').read_text())
        cache_zip = self.root / 'unsafe.zip'
        with zipfile.ZipFile(cache_zip, 'w') as archive:
            archive.writestr('.build_config.json', json.dumps(config))
            archive.writestr('../escaped.txt', 'unsafe')
        cache_zip.with_suffix('.json').write_text(json.dumps({
            'size': cache_zip.stat().st_size, 'sha256': self.ns['sha256_file'](cache_zip),
        }))
        with self.assertRaisesRegex(ValueError, '不正なパス'):
            self.ns['restore_prepared_dataset'](self.root / 'restored', config, cache_zip)
        self.assertFalse((self.root / 'escaped.txt').exists())

    def test_failed_save_retries_without_processing(self):
        data, _ = self.dataset()
        output = self.root / 'prepared'
        real_atomic_text = self.ns['atomic_text']

        def fail_cache_metadata(path, text):
            if path.parent.name == 'prepared_ignore_masked':
                raise OSError('Drive write failure')
            real_atomic_text(path, text)

        with patch.dict(self.ns, atomic_text=fail_cache_metadata):
            with self.assertRaisesRegex(OSError, 'Drive write failure'):
                self.ns['prepare_dataset'](data, output)
        self.assertTrue((output / 'preparation_report.json').is_file())
        self.assertFalse(list((data / 'prepared_ignore_masked').glob('*.json')))
        with patch.dict(self.ns, prepare_image=unittest.mock.Mock(side_effect=AssertionError('再加工しました'))):
            self.ns['prepare_dataset'](data, output)
        self.assertEqual(len(list((data / 'prepared_ignore_masked').glob('*.json'))), 1)

    def test_interrupted_restore_is_not_reused_as_complete(self):
        data, _ = self.dataset()
        self.ns['prepare_dataset'](data, self.root / 'prepared')
        restored = self.root / 'restored'
        real_extract = zipfile.ZipFile.extract
        calls = 0

        def interrupted_extract(archive, member, target):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError('interrupted restore')
            return real_extract(archive, member, target)

        with patch.object(zipfile.ZipFile, 'extract', autospec=True, side_effect=interrupted_extract):
            with self.assertRaisesRegex(OSError, 'interrupted restore'):
                self.ns['prepare_dataset'](data, restored)
        self.assertFalse((restored / 'preparation_report.json').exists())
        with patch.dict(self.ns, prepare_image=unittest.mock.Mock(side_effect=AssertionError('再加工しました'))):
            self.ns['prepare_dataset'](data, restored)
        self.assertTrue((restored / 'preparation_report.json').is_file())

    def test_old_preparation_config_is_rejected(self):
        data, _ = self.dataset()
        output = self.root / 'prepared'
        output.mkdir()
        (output / '.build_config.json').write_text('{"schema":1}')
        with self.assertRaisesRegex(RuntimeError, '別設定'):
            self.ns['prepare_dataset'](data, output)

    def test_black_mask_output_is_regenerated_from_originals(self):
        data, original = self.dataset()
        output = self.root / 'prepared'
        self.ns['prepare_dataset'](data, output)
        marker = output / '.build_config.json'
        config = json.loads(marker.read_text())
        self.assertEqual(config['ignore_mask']['fill'], [114, 114, 114])
        config['ignore_mask']['fill'] = [0, 0, 0]
        del config['ignore_mask']['protect']
        marker.write_text(json.dumps(config))
        target = output / 'images/train/train_masked.jpg'
        Image.new('RGB', (64, 64), (0, 0, 0)).save(target)
        self.ns['prepare_dataset'](data, output)
        with Image.open(target) as image:
            self.assertEqual(image.getpixel((8, 8)), (114, 114, 114))
            self.assertEqual(image.getpixel((56, 56)), (200, 200, 200))
        self.assertEqual((output / '.original_images/train/train_masked.jpg').read_bytes(), original)
        self.assertEqual(json.loads(marker.read_text())['ignore_mask']['fill'], [114, 114, 114])

    def test_legacy_mask_cache_is_rebuilt_once_from_raw_images(self):
        data, original = self.dataset()
        output = self.root / 'prepared'
        self.ns['prepare_dataset'](data, output)
        marker = output / '.build_config.json'
        config = json.loads(marker.read_text())
        self.assertEqual(config['ignore_mask']['protect'], 'valid_person_vbox+head_hbox')
        legacy = json.loads(marker.read_text())
        del legacy['ignore_mask']['protect']
        marker.write_text(json.dumps(legacy))
        for split in ('train', 'val'):
            Image.new('RGB', (64, 64), (114, 114, 114)).save(
                output / 'images' / split / f'{split}_masked.jpg')
        shutil.rmtree(data / 'prepared_ignore_masked')
        old_key = hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()
        old_zip = data / 'prepared_ignore_masked' / f'{old_key}.zip'
        self.ns['save_prepared_dataset'](output, old_zip)
        old_bytes = old_zip.read_bytes()
        shutil.rmtree(output / '.original_images')

        self.ns['prepare_dataset'](data, output)
        self.assertEqual(json.loads(marker.read_text()), config)
        self.assertEqual(len(list((data / 'prepared_ignore_masked').glob('*.zip'))), 2)
        self.assertEqual(old_zip.read_bytes(), old_bytes)
        for split in ('train', 'val'):
            with Image.open(output / 'images' / split / f'{split}_masked.jpg') as image:
                self.assertEqual(image.getpixel((8, 8)), (114, 114, 114))
                self.assertEqual(image.getpixel((40, 40)), (200, 200, 200))
            self.assertEqual((output / '.original_images' / split / f'{split}_masked.jpg').read_bytes(), original)
        with patch.dict(self.ns, prepare_image=unittest.mock.Mock(side_effect=AssertionError('再加工しました'))):
            self.ns['prepare_dataset'](data, output)
            restored = self.root / 'restored'
            self.ns['prepare_dataset'](data, restored)
        with Image.open(restored / 'images/train/train_masked.jpg') as image:
            self.assertEqual(image.getpixel((40, 40)), (200, 200, 200))


if __name__ == '__main__':
    unittest.main()
