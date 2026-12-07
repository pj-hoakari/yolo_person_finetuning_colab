"""合成テンソルによる自動保存・再開・NaN停止・ログZIPの検証。

PyTorchとPyYAMLのある環境で python tests/verify_training_cell.py を実行。
Trainerは代替クラスを使用し、実モデルの学習・推論は実行しません。
"""
import ast
from copy import deepcopy
import csv
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import torch
import yaml

NOTEBOOK = json.loads((Path(__file__).resolve().parents[1] / 'yolo_person_finetuning.ipynb').read_text())


def load_definitions(cell_id, namespace):
    source = ''.join(next(cell for cell in NOTEBOOK['cells'] if cell.get('id') == cell_id)['source'])
    definitions = [node for node in ast.parse(source).body if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
    exec(compile(ast.Module(body=definitions, type_ignores=[]), cell_id, 'exec'), namespace)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_text(path, text):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


class RecordingDetectionTrainer:
    def __init__(self, *, overrides):
        self.overrides = overrides
        self.args = SimpleNamespace(**overrides)
        self.callbacks = {}
        self.save_dir = Path(overrides['project']) / overrides['name']
        self.stopper = SimpleNamespace(best_epoch=0, best_fitness=0.0, possible_stop=False)
        self.stop = False
        self.last = self.save_dir / 'weights/last.pt'
        self.best = self.save_dir / 'weights/best.pt'
        self.csv = self.save_dir / 'results.csv'

    def _setup_train(self):
        self.model = torch.nn.Linear(1, 1)
        self.validator = Mock(args=SimpleNamespace(half=True, plots=False, compile=True),
                              return_value={'fitness': 0.5})
        self.run_callbacks('on_pretrain_routine_end')

    def plot_metrics(self):
        (self.save_dir / 'results.png').write_bytes(b'plot placeholder')

    def add_callback(self, event, callback):
        self.callbacks[event] = callback

    def validate(self):
        # 8.4.0のValidatorと同じEMAのdtype変換。推論や学習は実行しません。
        model = self.ema.ema
        model.half() if self.amp else model.float()
        model.float()
        return {'metrics/mAP50-95(B)': 0.5}, 0.5

    def run_callbacks(self, event):
        callback = self.callbacks.get(event)
        if callback is not None:
            callback(self)


class TrainingCellTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        data = self.root / 'data'
        data.mkdir()
        (data / 'data.yaml').write_text('names: {0: person, 1: head}\n')
        for name in ('.build_config.json', 'preparation_report.json'):
            (data / name).write_text('{}')
        (data / '.build_config.json').write_text('{"ignore_loss":"class_specific_v1"}')
        pretrained = self.root / 'initial.pt'
        pretrained.write_bytes(b'pretrained placeholder')
        self.args = (data / 'data.yaml', pretrained, self.root / 'drive', self.root / 'local',
                     'test_run', 20, 640, 8, 2)
        self.ns = dict(torch=torch, yaml=yaml, Path=Path, hashlib=hashlib, json=json,
                       math=math, shutil=shutil, deepcopy=deepcopy, datetime=datetime,
                       sha256_file=sha256_file, atomic_text=atomic_text,
                       unwrap_model=lambda model: model,
                       ultralytics=SimpleNamespace(__version__='8.4.0'),
                       DetectionTrainer=RecordingDetectionTrainer)
        load_definitions('training', self.ns)
        self.run = self.root / 'drive' / 'test_run'

    def trainer(self, epoch=0, **kwargs):
        trainer = self.ns['create_training'](*self.args, require_cuda=False, **kwargs)
        trainer.epoch = epoch
        trainer.loss = torch.tensor(1.)
        trainer.loss_items = trainer.tloss = torch.tensor([1., 2., 3.])
        trainer.model = torch.nn.Linear(1, 1)
        with torch.no_grad():
            trainer.model.weight.fill_(100_000.)
        trainer.ema = SimpleNamespace(ema=deepcopy(trainer.model), updates=50)
        with torch.no_grad():
            trainer.ema.ema.weight.fill_(90_000.)
        state = {'state': {0: {'step': torch.tensor(5.), 'exp_avg': torch.tensor([1e-4]),
                               'exp_avg_sq': torch.tensor([1e-12])}}, 'param_groups': []}
        trainer.optimizer = SimpleNamespace(state_dict=lambda: state)
        trainer.scaler = SimpleNamespace(state_dict=lambda: {'scale': 512.})
        trainer.last = trainer.save_dir / 'weights' / 'last.pt'
        trainer.best = trainer.save_dir / 'weights' / 'best.pt'
        trainer.csv = trainer.save_dir / 'results.csv'
        trainer.csv.write_text('epoch,loss\n1,1\n')
        (trainer.save_dir / 'args.yaml').write_text('epochs: 20\n')
        trainer.best_fitness = trainer.fitness = 0.5
        trainer.metrics = {'metrics/mAP50-95(B)': 0.5}
        trainer.read_results_csv = lambda: {'epoch': [1]}
        return trainer

    def commit(self, trainer):
        trainer.save_model()
        trainer.callbacks['on_model_save'](trainer)

    def test_settings_and_fp32_save(self):
        trainer = self.trainer()
        self.assertEqual(trainer.overrides['optimizer'], 'AdamW')
        self.assertEqual(trainer.overrides['lr0'], 0.001)
        self.assertEqual(trainer.overrides['warmup_bias_lr'], 0.0)
        self.assertEqual(trainer.overrides['max_det'], 1000)
        self.assertTrue(trainer.overrides['amp'])
        self.assertEqual(trainer.overrides['patience'], 10)
        self.assertFalse(trainer.overrides['cache'])
        self.assertFalse(trainer.overrides['single_cls'])
        self.assertTrue(trainer.overrides['cos_lr'])
        self.assertEqual(trainer.overrides['cls'], 0.75)
        self.assertEqual(trainer.overrides['mosaic'], 0.5)
        self.assertEqual(trainer.overrides['scale'], 0.3)
        self.assertEqual(trainer.overrides['close_mosaic'], 10)
        self.assertEqual(trainer.overrides['shear'], 0.0)
        self.assertEqual(trainer.overrides['perspective'], 0.0)
        self.assertTrue(trainer.overrides['save'])
        self.assertFalse(trainer.overrides['resume'])
        self.commit(trainer)
        snapshot = self.run / 'epochs/epoch_000001'
        checkpoint = torch.load(snapshot / 'checkpoint.pt', map_location='cpu', weights_only=False)
        self.assertEqual(checkpoint['ema'].weight.dtype, torch.float32)
        self.assertEqual(checkpoint['ema'].weight.item(), 90_000.)
        self.assertEqual(checkpoint['training_model_state']['weight'].item(), 100_000.)
        moment = checkpoint['optimizer']['state'][0]['exp_avg_sq']
        self.assertEqual(moment.dtype, torch.float32)
        torch.testing.assert_close(moment, torch.tensor([1e-12]), rtol=0, atol=0)
        self.assertEqual(checkpoint['scaler'], {'scale': 512.})
        self.assertEqual(json.loads((self.run / 'latest.json').read_text())['completed_epochs'], 1)

    def test_common_args_from_cell_reach_training_factory(self):
        source = ''.join(next(cell for cell in NOTEBOOK['cells'] if cell.get('id') == 'training')['source'])
        assignments = [node for node in ast.parse(source).body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id in
                               ('EPOCHS', 'IMGSZ', 'BATCH', 'WORKERS', 'RUN_NAME', 'common_args', 'TRAINING')
                               for target in node.targets)]
        calls = []
        namespace = dict(DATA_YAML=self.args[0], PRETRAINED_PATH=self.args[1],
                         DRIVE_RUNS_DIR=self.args[2], LOCAL_RUNS_DIR=self.args[3],
                         create_training=lambda *args, **kwargs: calls.append((args, kwargs)))
        exec(compile(ast.Module(body=assignments, type_ignores=[]), 'settings', 'exec'), namespace)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0][-1], 'yolo26n_person_head_v12')
        self.assertEqual(calls[0][1], dict(
            epochs=300, imgsz=640, batch=32, workers=8, device=0, amp=True,
            patience=10, single_cls=False, cos_lr=True,
            cls=0.75, mosaic=0.5, scale=0.3, close_mosaic=10, shear=0.0, perspective=0.0,
        ))

    def test_custom_common_args_are_saved_and_checked_on_resume(self):
        options = dict(patience=7, cos_lr=False, cls=0.6, mosaic=0.25, scale=0.2, close_mosaic=4,
                       shear=2.0, perspective=0.0001, amp=False, device='cpu')
        trainer = self.trainer(**options)
        stored = json.loads((self.run / 'run_config.json').read_text())['train_args']
        for key, value in options.items():
            self.assertEqual(trainer.overrides[key], value)
            self.assertEqual(stored[key], value)
        self.commit(trainer)
        resumed = self.ns['create_training'](*self.args, require_cuda=False, **options)
        self.assertTrue(resumed.overrides['resume'])
        with self.assertRaisesRegex(RuntimeError, '別設定'):
            self.ns['create_training'](*self.args, require_cuda=False, **{**options, 'patience': 8})

    def test_image_cache_is_disabled_and_only_matching_npy_files_are_removed(self):
        preserved = []
        caches = []
        for split in ('train', 'val'):
            images = self.args[0].parent / 'images' / split
            images.mkdir(parents=True)
            for name in ('sample.jpg', 'sample.npy', 'unrelated.npy'):
                path = images / name
                path.write_bytes(name.encode())
                if name == 'sample.npy':
                    caches.append(path)
                else:
                    preserved.append(path)
            labels = self.args[0].parent / 'labels' / split
            labels.mkdir(parents=True)
            label = labels / 'sample.txt'
            label.write_text('0 .5 .5 .2 .2\n')
            preserved.append(label)
        before = {path: path.read_bytes() for path in preserved}
        trainer = self.ns['create_training'](*self.args, require_cuda=False)
        self.assertFalse(trainer.overrides['cache'])
        self.assertFalse(trainer.args.cache)
        self.assertTrue(all(not path.exists() for path in caches))
        self.assertEqual({path: path.read_bytes() for path in preserved}, before)
        self.assertFalse(json.loads((self.run / 'run_config.json').read_text())['train_args']['cache'])

    def test_old_cache_setting_does_not_change_run_identity(self):
        self.ns['create_training'](*self.args, require_cuda=False)
        markers = [self.run / 'run_config.json', self.args[3] / self.args[4] / '.run_config.json']
        for marker in markers:
            config = json.loads(marker.read_text())
            config['train_args']['cache'] = 'disk'
            marker.write_text(json.dumps(config))
        trainer = self.ns['create_training'](*self.args, require_cuda=False)
        self.assertFalse(trainer.overrides['cache'])
        self.assertFalse(trainer.args.cache)
        for marker in markers:
            self.assertEqual(json.loads(marker.read_text()), config)

    def test_old_cache_checkpoint_resumes_and_keeps_snapshot_hashes(self):
        trainer = self.trainer()
        trainer.args.cache = 'disk'
        self.commit(trainer)
        for marker in (self.run / 'run_config.json',
                       self.args[3] / self.args[4] / '.run_config.json'):
            config = json.loads(marker.read_text())
            config['train_args']['cache'] = 'disk'
            marker.write_text(json.dumps(config))
        digest = hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        metadata_paths = [self.run / 'latest.json', self.run / 'epochs/epoch_000001/snapshot.json']
        for path in metadata_paths:
            metadata = json.loads(path.read_text())
            metadata['config_sha256'] = digest
            path.write_text(json.dumps(metadata))
        before = [path.read_bytes() for path in metadata_paths]
        resumed = self.ns['create_training'](*self.args, require_cuda=False)
        self.assertTrue(resumed.overrides['resume'])
        self.assertFalse(resumed.overrides['cache'])
        self.assertFalse(resumed.args.cache)
        self.assertEqual([path.read_bytes() for path in metadata_paths], before)
        trainer.epoch = 1
        trainer.args.cache = False
        trainer.save_model()
        resumed.callbacks['on_model_save'](trainer)
        self.assertEqual(json.loads((self.run / 'latest.json').read_text())['config_sha256'], digest)
        self.assertTrue(self.ns['create_training'](*self.args, require_cuda=False).overrides['resume'])

    def test_legacy_cache_does_not_hide_other_setting_changes_or_delete_files(self):
        self.ns['create_training'](*self.args, require_cuda=False)
        marker = self.run / 'run_config.json'
        config = json.loads(marker.read_text())
        config['train_args'].update(cache='disk', batch=4)
        marker.write_text(json.dumps(config))
        images = self.args[0].parent / 'images/train'
        images.mkdir(parents=True)
        (images / 'sample.jpg').write_bytes(b'image')
        cache = images / 'sample.npy'
        cache.write_bytes(b'cache')
        with self.assertRaisesRegex(RuntimeError, 'train_args.batch: 保存済み=4 / 今回=8'):
            self.ns['create_training'](*self.args, require_cuda=False)
        self.assertEqual(cache.read_bytes(), b'cache')

    def test_single_cls_cannot_merge_person_and_head(self):
        with self.assertRaisesRegex(ValueError, 'single_cls=False'):
            self.ns['create_training'](*self.args, require_cuda=False, single_cls=True)
        self.assertFalse(self.run.exists())

    def test_config_mismatch_reports_saved_and_current_values(self):
        self.ns['create_training'](*self.args, require_cuda=False)
        changed = list(self.args)
        changed[7] = 16
        with self.assertRaises(RuntimeError) as error:
            self.ns['create_training'](*changed, require_cuda=False)
        message = str(error.exception)
        self.assertIn('train_args.batch: 保存済み=8 / 今回=16', message)
        self.assertIn(str(self.run / 'run_config.json'), message)
        self.assertIn('続きから再開', message)

    def test_dataset_mismatch_is_identified(self):
        self.ns['create_training'](*self.args, require_cuda=False)
        dataset_config = self.args[0].parent / '.build_config.json'
        dataset_config.write_text('{"ignore_loss":"class_specific_v1", "schema":2}')
        with self.assertRaisesRegex(RuntimeError, 'dataset_config_sha256: 保存済み='):
            self.ns['create_training'](*self.args, require_cuda=False)

    def test_unmanaged_directory_reports_missing_marker_without_changing_files(self):
        for root, marker in ((self.run, 'run_config.json'),
                             (self.args[3] / self.args[4], '.run_config.json')):
            with self.subTest(root=root):
                root.mkdir(parents=True, exist_ok=True)
                existing = root / 'best.pt'
                existing.write_bytes(b'existing weights')
                with self.assertRaises(RuntimeError) as error:
                    self.ns['create_training'](*self.args, require_cuda=False)
                self.assertIn('管理ファイルがありません', str(error.exception))
                self.assertIn(str(root / marker), str(error.exception))
                self.assertEqual(existing.read_bytes(), b'existing weights')
                self.assertFalse((self.run / 'run_config.json').exists())
                self.assertFalse((root / marker).exists())
                existing.unlink()

    def test_local_config_mismatch_keeps_both_markers_unchanged(self):
        self.ns['create_training'](*self.args, require_cuda=False)
        drive_marker = self.run / 'run_config.json'
        local_marker = self.args[3] / self.args[4] / '.run_config.json'
        drive_marker.write_text(json.dumps(json.loads(drive_marker.read_text())))
        config = json.loads(local_marker.read_text())
        config['train_args']['batch'] = 4
        local_marker.write_text(json.dumps(config))
        before = [path.read_bytes() for path in (drive_marker, local_marker)]
        with self.assertRaisesRegex(RuntimeError, 'train_args.batch: 保存済み=4 / 今回=8'):
            self.ns['create_training'](*self.args, require_cuda=False)
        self.assertEqual([path.read_bytes() for path in (drive_marker, local_marker)], before)

    def test_removed_config_keys_are_reported(self):
        self.ns['create_training'](*self.args, require_cuda=False)
        marker = self.run / 'run_config.json'
        config = json.loads(marker.read_text())
        config['legacy_option'] = True
        marker.write_text(json.dumps(config))
        with self.assertRaisesRegex(RuntimeError, 'legacy_option: 保存済み=True / 今回=None'):
            self.ns['create_training'](*self.args, require_cuda=False)

    def test_invalid_config_shape_is_rejected_without_overwriting(self):
        self.ns['create_training'](*self.args, require_cuda=False)
        marker = self.run / 'run_config.json'
        for config in ([], None, {'train_args': None}):
            with self.subTest(config=config):
                text = json.dumps(config)
                marker.write_text(text)
                with self.assertRaisesRegex(RuntimeError, '管理ファイルの形式が不正'):
                    self.ns['create_training'](*self.args, require_cuda=False)
                self.assertEqual(marker.read_text(), text)

    def test_old_dataset_without_ignore_metadata_is_rejected(self):
        (self.args[0].parent / '.build_config.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'ignore枠'):
            self.ns['create_training'](*self.args, require_cuda=False)
        self.assertFalse(self.run.exists())

    def test_invalid_early_stopping_and_mosaic_settings_are_rejected(self):
        for options in ({'patience': -1}, {'patience': True},
                        {'close_mosaic': -1}, {'close_mosaic': True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.ns['create_training'](*self.args, require_cuda=False, **options)
        self.assertFalse(self.run.exists())

    def test_early_stopping_state_survives_resume(self):
        trainer = self.trainer(epoch=8)
        trainer.stopper = SimpleNamespace(best_epoch=3, best_fitness=0.6, possible_stop=False)
        self.commit(trainer)
        resumed = self.ns['create_training'](*self.args, require_cuda=False)
        resumed.model = torch.nn.Linear(1, 1)
        resumed.callbacks['on_pretrain_routine_end'](resumed)
        self.assertEqual(vars(resumed.stopper), vars(trainer.stopper))

    def test_nonfinite_early_stopping_state_is_not_saved(self):
        trainer = self.trainer()
        trainer.stopper.best_fitness = float('nan')
        with self.assertRaisesRegex(FloatingPointError, 'early_stopping.best_fitness'):
            trainer.save_model()
        self.assertFalse(trainer.last.exists())
        self.assertFalse((self.run / 'latest.json').exists())

    def test_early_stopped_run_does_not_restart_before_final_save(self):
        trainer = self.trainer(epoch=12)
        trainer.stopper = SimpleNamespace(best_epoch=3, best_fitness=0.6, possible_stop=True)
        trainer.stop = True
        self.commit(trainer)
        self.assertFalse((self.run / 'final/completed.json').exists())
        self.assertIsNone(self.ns['create_training'](*self.args, require_cuda=False))
        self.assertTrue((self.run / 'final/completed.json').is_file())

    def test_resume_restores_end2end_loss_schedule_for_old_checkpoints(self):
        trainer = self.trainer(epoch=8)
        self.commit(trainer)
        resumed = self.ns['create_training'](*self.args, require_cuda=False)

        class Loss:
            total = 1.0
            updates = 0
            o2m = 0.8

            def __init__(self, *args, **kwargs):
                pass

            def decay(self, epoch):
                return max(1 - epoch / 19, 0) * 0.7 + 0.1

        resumed.model = torch.nn.Linear(1, 1)
        resumed.model.end2end = True
        resumed.model.init_criterion = Loss
        with patch.dict(self.ns, E2ELoss=Loss, CrowdHumanDetectionLoss=object):
            resumed.run_callbacks('on_pretrain_routine_end')
        criterion = resumed.model.criterion
        self.assertEqual(criterion.updates, 9)
        self.assertAlmostEqual(criterion.o2m, criterion.decay(9))
        self.assertAlmostEqual(criterion.o2o, 1 - criterion.o2m)
        self.assertEqual(resumed.model.weight.item(), 100_000.)

    def test_retention_keeps_two_successful_snapshots_and_best(self):
        trainer = self.trainer()
        self.commit(trainer)
        best = trainer.best.read_bytes()
        unrelated = self.run / 'epochs/epoch_000000'
        unrelated.mkdir()
        (unrelated / 'snapshot.json').write_text('{}')
        for epoch in (1, 2, 3):
            trainer.epoch = epoch
            trainer.fitness = 0.3
            self.commit(trainer)
        self.assertEqual(sorted(p.name for p in (self.run / 'epochs').iterdir()),
                         ['epoch_000000', 'epoch_000003', 'epoch_000004'])
        self.assertEqual((self.run / 'epochs/epoch_000004/best.pt').read_bytes(), best)
        self.assertTrue(self.ns['create_training'](*self.args, require_cuda=False).overrides['resume'])

    def test_failed_commit_does_not_prune_previous_snapshots(self):
        trainer = self.trainer()
        self.commit(trainer)
        trainer.epoch = 1
        self.commit(trainer)
        trainer.epoch = 2
        trainer.save_model()
        with patch.dict(self.ns, atomic_text=Mock(side_effect=IOError('marker failure'))):
            with self.assertRaisesRegex(IOError, 'marker failure'):
                trainer.run_callbacks('on_model_save')
        self.assertTrue((self.run / 'epochs/epoch_000001/checkpoint.pt').is_file())
        self.assertEqual(json.loads((self.run / 'latest.json').read_text())['completed_epochs'], 2)

    def test_finalization_failure_can_be_retried_after_local_reset(self):
        trainer = self.trainer(epoch=19)
        self.commit(trainer)
        original_copy = self.ns['copy_verified']

        def fail_final(source, target):
            if 'final' in target.parts:
                raise IOError('final copy failure')
            return original_copy(source, target)

        with patch.dict(self.ns, copy_verified=fail_final):
            with self.assertRaisesRegex(IOError, 'final copy failure'):
                self.ns['create_training'](*self.args, require_cuda=False)
        self.assertFalse((self.run / 'final/completed.json').exists())
        (self.root / 'local').rename(self.root / 'previous_session')
        self.assertIsNone(self.ns['create_training'](*self.args, require_cuda=False))
        for name in ('best.pt', 'last.pt'):
            checkpoint = torch.load(self.run / 'final/weights' / name,
                                    map_location='cpu', weights_only=False)
            self.assertIsNone(checkpoint['optimizer'])
        self.assertTrue((self.run / 'final/results.png').is_file())
        self.assertTrue((self.run / 'final/completed.json').is_file())
        with patch.object(RecordingDetectionTrainer, '_setup_train', side_effect=AssertionError):
            self.assertIsNone(self.ns['create_training'](*self.args, require_cuda=False))

    def test_final_evaluation_failure_is_retryable_without_training(self):
        trainer = self.trainer(epoch=19, plots=False)
        self.commit(trainer)
        with patch.object(self.ns['DtypePreservingCheckpointTrainer'], 'final_eval',
                          side_effect=RuntimeError('evaluation failure')):
            with self.assertRaisesRegex(RuntimeError, 'evaluation failure'):
                self.ns['create_training'](*self.args, require_cuda=False, plots=False)
        self.assertFalse((self.run / 'final/completed.json').exists())
        with patch.object(RecordingDetectionTrainer, 'plot_metrics', side_effect=AssertionError):
            self.assertIsNone(self.ns['create_training'](*self.args, require_cuda=False, plots=False))
        self.assertTrue((self.run / 'final/completed.json').is_file())

    def test_prune_failure_keeps_committed_checkpoint_usable(self):
        trainer = self.trainer()
        self.commit(trainer)
        trainer.epoch = 1
        self.commit(trainer)
        trainer.epoch = 2
        with patch.object(shutil, 'rmtree', side_effect=OSError('cleanup failure')):
            self.commit(trainer)
        self.assertEqual(json.loads((self.run / 'latest.json').read_text())['completed_epochs'], 3)
        self.assertTrue(self.ns['create_training'](*self.args, require_cuda=False).overrides['resume'])

    def test_resume_restores_training_model_separately_from_ema(self):
        trainer = self.trainer()
        self.commit(trainer)
        # ランタイムのローカル出力が失われた状態を再現。
        (self.root / 'local').rename(self.root / 'previous_session')
        resumed = self.ns['create_training'](*self.args, require_cuda=False)
        self.assertEqual(resumed.overrides['resume'], str(resumed.save_dir / 'weights/last.pt'))
        resumed.model = torch.nn.Linear(1, 1)
        resumed.callbacks['on_pretrain_routine_end'](resumed)
        self.assertEqual(resumed.model.weight.item(), 100_000.)
        checkpoint = torch.load(resumed.save_dir / 'weights/last.pt', map_location='cpu', weights_only=False)
        self.assertEqual(checkpoint['ema'].weight.item(), 90_000.)
        self.assertTrue((resumed.save_dir / 'results.csv').is_file())

    def test_save_and_finalization_preserve_original_dtypes_and_values(self):
        trainer = self.trainer()
        trainer.model.double()
        trainer.ema.ema.double()
        trainer.ema.ema.register_buffer('half_buffer', torch.tensor([0.125], dtype=torch.float16))
        trainer.ema.ema.register_buffer('counter', torch.tensor([3], dtype=torch.int64))
        state = trainer.optimizer.state_dict()['state'][0]
        state['exp_avg_sq'] = state['exp_avg_sq'].double()
        expected = deepcopy(trainer.ema.ema.state_dict())
        self.commit(trainer)
        checkpoint = torch.load(trainer.last, map_location='cpu', weights_only=False)
        self.assertEqual(checkpoint['resume_precision'], 'preserved')
        self.assertEqual(checkpoint['training_model_state']['weight'].dtype, torch.float64)
        self.assertEqual(checkpoint['optimizer']['state'][0]['exp_avg_sq'].dtype, torch.float64)
        for name, value in checkpoint['ema'].state_dict().items():
            self.assertEqual(value.dtype, expected[name].dtype)
            torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
        self.ns['finalize_checkpoint'](trainer.last)
        finalized = torch.load(trainer.last, map_location='cpu', weights_only=False)
        for name, value in finalized['model'].state_dict().items():
            self.assertEqual(value.dtype, expected[name].dtype)
            torch.testing.assert_close(value, expected[name], rtol=0, atol=0)

    def test_saving_does_not_mutate_live_training_state(self):
        trainer = self.trainer()
        trainer.model.register_buffer('running_value', torch.tensor([0.1, 0.2]))
        states = {
            'model': trainer.model.state_dict(),
            'ema': trainer.ema.ema.state_dict(),
            'optimizer': trainer.optimizer.state_dict(),
            'scaler': trainer.scaler.state_dict(),
        }
        before = deepcopy(states)
        rng_before = torch.get_rng_state().clone()
        flags = (trainer.model.training, trainer.ema.ema.training)
        self.commit(trainer)

        def assert_same(left, right):
            if isinstance(left, torch.Tensor):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
                self.assertEqual(left.dtype, right.dtype)
                self.assertEqual(left.device, right.device)
            elif isinstance(left, dict):
                self.assertEqual(left.keys(), right.keys())
                for key in left:
                    assert_same(left[key], right[key])
            elif isinstance(left, (tuple, list)):
                self.assertEqual(len(left), len(right))
                for a, b in zip(left, right):
                    assert_same(a, b)
            else:
                self.assertEqual(left, right)

        assert_same(before, states)
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
        self.assertEqual(flags, (trainer.model.training, trainer.ema.ema.training))

    def test_fp16_validation_overflow_reproduced_and_fixed(self):
        trainer = self.trainer()
        trainer.ema.ema.add_module('bn', torch.nn.BatchNorm1d(1))
        trainer.ema.ema.bn.running_var.fill_(100_000.)
        trainer.amp = True
        unprotected = SimpleNamespace(ema=deepcopy(trainer.ema), amp=True)
        RecordingDetectionTrainer.validate(unprotected)
        self.assertTrue(torch.isinf(unprotected.ema.ema.bn.running_var).all())
        expected = deepcopy(trainer.ema.ema.state_dict())
        trainer.validate()
        for name, value in trainer.ema.ema.state_dict().items():
            torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
        self.assertTrue(trainer.amp)
        self.assertTrue(trainer.args.amp)
        self.commit(trainer)
        checkpoint = torch.load(trainer.last, map_location='cpu', weights_only=False)
        self.assertEqual(checkpoint['ema'].bn.running_var.item(), 100_000.)
        self.assertEqual(checkpoint['ema'].bn.running_var.dtype, torch.float32)

    def test_training_amp_restored_after_validation_error(self):
        trainer = self.trainer()
        trainer.amp = True
        with patch.object(RecordingDetectionTrainer, 'validate', side_effect=RuntimeError('validation failure')):
            with self.assertRaisesRegex(RuntimeError, 'validation failure'):
                trainer.validate()
        self.assertTrue(trainer.amp)
        self.assertTrue(trainer.args.amp)

    def test_final_eval_does_not_half_cast_batchnorm_statistics(self):
        trainer = self.trainer()
        trainer.ema.ema.add_module('bn', torch.nn.BatchNorm1d(1))
        trainer.ema.ema.bn.running_var.fill_(100_000.)
        self.commit(trainer)

        class RecordingValidator:
            args = SimpleNamespace(half=True, plots=False, compile=True)

            def __call__(self, *, model):
                self.checkpoint = torch.load(model, map_location='cpu', weights_only=False)
                return {'fitness': 0.5, 'metrics/mAP50-95(B)': 0.5}

        trainer.validator = RecordingValidator()
        trainer.final_eval()
        trainer.callbacks['on_train_end'](trainer)
        for name in ('best.pt', 'last.pt'):
            path = self.run / 'final/weights' / name
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            self.assertEqual(checkpoint['model'].bn.running_var.item(), 100_000.)
            self.assertEqual(checkpoint['model'].bn.running_var.dtype, torch.float32)
            self.assertIsNone(checkpoint['optimizer'])
            self.assertNotIn('training_model_state', checkpoint)
        self.assertFalse(trainer.validator.args.half)
        # 再開用のDriveスナップショットは最終処理後も残ります。
        checkpoint = torch.load(self.run / 'epochs/epoch_000001/checkpoint.pt',
                                map_location='cpu', weights_only=False)
        self.assertIsNotNone(checkpoint['optimizer'])

    def test_live_and_copy_anomalies_are_distinguished(self):
        trainer = self.trainer()
        with torch.no_grad():
            trainer.ema.ema.weight.fill_(float('inf'))
        with self.assertRaisesRegex(FloatingPointError, r'保存開始前.ema.weight.*Inf=1'):
            trainer.save_model()
        self.assertFalse(trainer.last.exists())
        with torch.no_grad():
            trainer.ema.ema.weight.fill_(90_000.)

        def corrupted_copy(value):
            copied = deepcopy(value)
            if isinstance(copied, torch.nn.Module):
                with torch.no_grad():
                    copied.weight.fill_(float('nan'))
            return copied

        with patch.dict(self.ns, deepcopy=corrupted_copy):
            with self.assertRaisesRegex(FloatingPointError, r'保存用コピー.ema.weight.*NaN=1'):
                trainer.save_model()
        self.assertEqual(trainer.ema.ema.weight.item(), 90_000.)
        self.assertFalse(trainer.last.exists())
        self.assertFalse((self.run / 'latest.json').exists())

    def test_nan_or_inf_never_advances_latest(self):
        trainer = self.trainer()
        self.commit(trainer)
        latest = (self.run / 'latest.json').read_bytes()
        trainer.epoch = 1
        for key in ('loss', 'loss_items', 'tloss'):
            original = getattr(trainer, key)
            for abnormal in (float('nan'), float('inf')):
                setattr(trainer, key, torch.tensor([1., abnormal]))
                with self.assertRaises(FloatingPointError):
                    trainer.callbacks['on_train_batch_end'](trainer)
                with self.assertRaises(FloatingPointError):
                    trainer.callbacks['on_model_save'](trainer)
            setattr(trainer, key, original)
        trainer.optimizer.state_dict()['state'][0]['exp_avg_sq'].fill_(float('nan'))
        before = trainer.last.read_bytes()
        with self.assertRaises(FloatingPointError):
            trainer.save_model()
        self.assertEqual(trainer.last.read_bytes(), before)
        self.assertEqual((self.run / 'latest.json').read_bytes(), latest)
        self.assertFalse((self.run / 'epochs/epoch_000002').exists())

    def test_save_failures_keep_latest(self):
        trainer = self.trainer()
        self.commit(trainer)
        latest = (self.run / 'latest.json').read_bytes()
        trainer.epoch = 1
        with patch.object(torch, 'save', side_effect=IOError('local save failure')):
            with self.assertRaisesRegex(IOError, 'local save failure'):
                trainer.save_model()
        original_copy = self.ns['copy_verified']

        def fail_copy(source, target):
            if 'epoch_000002' in str(target) and target.name == 'best.pt':
                raise IOError('Drive copy failure')
            return original_copy(source, target)

        trainer.save_model()
        with patch.dict(self.ns, copy_verified=fail_copy):
            with self.assertRaisesRegex(IOError, 'Drive copy failure'):
                trainer.callbacks['on_model_save'](trainer)
        self.assertEqual((self.run / 'latest.json').read_bytes(), latest)
        resumed = self.ns['create_training'](*self.args, require_cuda=False)
        checkpoint = torch.load(resumed.save_dir / 'weights/last.pt', map_location='cpu', weights_only=False)
        self.assertEqual(checkpoint['epoch'], 0)

    def test_completed_run_and_config_change(self):
        trainer = self.trainer(epoch=19)
        self.commit(trainer)
        self.assertIsNone(self.ns['create_training'](*self.args, require_cuda=False))
        changed = list(self.args)
        changed[5] = 21
        with self.assertRaisesRegex(RuntimeError, '別設定'):
            self.ns['create_training'](*changed, require_cuda=False)

    def test_nonfinite_checkpoint_rejected_even_when_hash_matches(self):
        trainer = self.trainer()
        self.commit(trainer)
        snapshot = self.run / 'epochs/epoch_000001'
        path = snapshot / 'checkpoint.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        checkpoint['training_model_state']['weight'].fill_(float('inf'))
        torch.save(checkpoint, path)
        metadata = json.loads((snapshot / 'snapshot.json').read_text())
        metadata['files']['checkpoint.pt'] = sha256_file(path)
        (snapshot / 'snapshot.json').write_text(json.dumps(metadata))
        with self.assertRaisesRegex(FloatingPointError, '再開前.training_model_state'):
            self.ns['create_training'](*self.args, require_cuda=False)

    def test_previous_best_preserved_and_final_artifacts_saved(self):
        trainer = self.trainer()
        self.commit(trainer)
        best_bytes = trainer.best.read_bytes()
        trainer.epoch = 1
        trainer.fitness = 0.3
        trainer.save_model()
        self.assertEqual(trainer.best.read_bytes(), best_bytes)
        trainer.callbacks['on_model_save'](trainer)
        trainer.callbacks['on_train_end'](trainer)
        self.assertTrue((self.run / 'final/weights/best.pt').is_file())
        self.assertTrue((self.run / 'final/results.csv').is_file())
        self.assertEqual(json.loads((self.run / 'final/completed.json').read_text())['completed_epochs'], 2)

    def test_corrupt_file_rejected_by_hash(self):
        trainer = self.trainer()
        self.commit(trainer)
        path = self.run / 'epochs/epoch_000001/checkpoint.pt'
        with path.open('ab') as stream:
            stream.write(b'corrupt')
        with self.assertRaisesRegex(IOError, '検証に失敗'):
            self.ns['create_training'](*self.args, require_cuda=False)

    def test_archives_local_logs(self):
        logs = self.root / 'local_logs'
        logs.mkdir()
        (logs / 'args.yaml').write_text('epochs: 20\ndata: /data/data.yaml\n')
        (logs / 'results.csv').write_text('epoch, metrics/mAP50-95(B), train/box_loss\n1,0.7,2\n2,0.3,1\n')
        ns = dict(Path=Path, datetime=datetime, timezone=timezone, timedelta=timedelta,
                  csv=csv, json=json, math=math, shutil=shutil, tempfile=tempfile, yaml=yaml)
        load_definitions('download-results', ns)
        archive = ns['archive_training_results'](logs)
        self.addCleanup(shutil.rmtree, archive.parent)
        with zipfile.ZipFile(archive) as zipped:
            self.assertIsNone(zipped.testzip())
            summary = json.loads(zipped.read(next(name for name in zipped.namelist() if name.startswith('summary_'))))
            self.assertEqual(summary['total_epochs_run'], 2)
            self.assertEqual(summary['best_epoch'], 1)

    def test_archive_selects_person_best_even_when_mean_ap_falls(self):
        logs = self.root / 'person_logs'
        logs.mkdir()
        (logs / 'args.yaml').write_text('epochs: 2\n')
        (logs / 'results.csv').write_text(
            'epoch,metrics/mAP50-95(B),metrics/person_AP50-95\n1,0.7,0.4\n2,0.5,0.8\n')
        ns = dict(Path=Path, datetime=datetime, timezone=timezone, timedelta=timedelta,
                  csv=csv, json=json, math=math, shutil=shutil, tempfile=tempfile, yaml=yaml)
        load_definitions('download-results', ns)
        archive = ns['archive_training_results'](logs)
        self.addCleanup(shutil.rmtree, archive.parent)
        with zipfile.ZipFile(archive) as zipped:
            summary = json.loads(zipped.read(next(name for name in zipped.namelist() if name.startswith('summary_'))))
        self.assertEqual(summary['best_epoch'], 2)
        self.assertEqual(summary['best_metric_column'], 'metrics/person_AP50-95')


if __name__ == '__main__':
    unittest.main()
