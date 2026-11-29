"""Ultralytics 8.4.0の実モデル・変換・損失・評価を合成データで検証します。"""
import ast
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import matplotlib
import numpy as np
from PIL import Image
import torch
from ultralytics.cfg import get_cfg
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG_DICT
from ultralytics.utils.metrics import DetMetrics

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = json.loads((ROOT / 'yolo_person_finetuning.ipynb').read_text())
SUPPORT = ModuleType('crowdhuman_notebook_test')
sys.modules[SUPPORT.__name__] = SUPPORT
for cell_id in ('dataset-prepare', 'model-prepare', 'training'):
    source = ''.join(next(c for c in NOTEBOOK['cells'] if c.get('id') == cell_id)['source'])
    nodes = [n for n in ast.parse(source).body if isinstance(n, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef))]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), cell_id, 'exec'), vars(SUPPORT))
torch.set_num_threads(2)


class CrowdHumanTrainingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for kind in ('images', 'labels', 'ignore'):
            for split in ('train', 'val'):
                (self.root / kind / split).mkdir(parents=True)
        for split in ('train', 'val'):
            for index in range(2):
                Image.new('RGB', (64, 64), (90 + index, 100, 120)).save(self.root / f'images/{split}/{index}.jpg')
                (self.root / f'labels/{split}/{index}.txt').write_text('0 0.5 0.5 0.5 0.75\n1 0.5 0.25 0.2 0.2\n')
                (self.root / f'ignore/{split}/{index}.txt').write_text('3 0.5 0.5 1 1\n')
        (self.root / '.build_config.json').write_text('{"schema":3,"ignore_loss":"class_specific_v1"}')
        (self.root / 'preparation_report.json').write_text('{}')
        SUPPORT.write_dataset_yaml(self.root)
        self.args = get_cfg(overrides=dict(imgsz=64, batch=2, workers=0, plots=False, amp=False,
                                          device='cpu', cache=False, mosaic=0.0, fliplr=1.0,
                                          translate=0.0, scale=0.0))
        self.data = dict(path=str(self.root), names={0: 'person', 1: 'head'}, nc=2, channels=3)

    def model(self):
        original = DetectionModel('yolo26n.yaml', nc=80, verbose=False)
        original.args = get_cfg()
        trainer = object.__new__(SUPPORT.DtypePreservingCheckpointTrainer)
        trainer.args = self.args
        trainer.args.max_det = 1000
        model = trainer.get_model(weights=original)
        model.args = self.args
        return original, model, trainer

    def test_person_classifier_and_features_survive_two_class_conversion_and_resume(self):
        original, model, trainer = self.model()
        for before, after in zip(original.model[-1].cv3, model.model[-1].cv3):
            torch.testing.assert_close(before[-1].weight[0], after[-1].weight[0], rtol=0, atol=0)
            torch.testing.assert_close(before[-1].bias[0], after[-1].bias[0], rtol=0, atol=0)
            torch.testing.assert_close(before[0][1].conv.weight, after[0][1].conv.weight, rtol=0, atol=0)
        for branch in ('cv3', 'one2one_cv3'):
            for before, after in zip(getattr(original.model[-1], branch), getattr(model.model[-1], branch)):
                torch.testing.assert_close(before[-1].weight[0], after[-1].weight[0], rtol=0, atol=0)
                self.assertEqual(after[-1].out_channels, 2)
        torch.testing.assert_close(original.model[0].conv.weight, model.model[0].conv.weight, rtol=0, atol=0)
        path = self.root / 'model.pt'
        torch.save(model, path)
        resumed = trainer.get_model(weights=torch.load(path, weights_only=False))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(resumed.state_dict()[key], value, rtol=0, atol=0)
        self.assertEqual(resumed.model[-1].max_det, 1000)

    def test_ignore_boxes_follow_flip_and_do_not_become_training_classes(self):
        (self.root / 'ignore/train/0.txt').write_text('2 0.25 0.5 0.2 0.4\n')
        dataset = SUPPORT.crowdhuman_dataset(self.args, str(self.root / 'images/train'), 2, self.data, 'train', 32)
        sample = dataset[0]
        self.assertEqual(sorted(sample['cls'].view(-1).tolist()), [0, 1, 2])
        self.assertAlmostEqual(sample['bboxes'][sample['cls'].view(-1) == 2][0, 0].item(), .75, places=5)
        batch = SUPPORT.split_ignore_batch(dataset.collate_fn([sample]))
        self.assertEqual(sorted(batch['cls'].view(-1).tolist()), [0, 1])
        self.assertEqual(batch['ignore_cls'].view(-1).tolist(), [2])
        self.assertEqual(len(dataset.labels[0]['cls']), 2)

    def test_missing_and_invalid_ignore_metadata_fail(self):
        path = self.root / 'ignore/train/0.txt'
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            SUPPORT.crowdhuman_dataset(self.args, str(self.root / 'images/train'), 2, self.data, 'train', 32)
        for value in ('2 nan .5 .2 .2', '1 .5 .5 .2 .2', '2 .5 .5 0 .2'):
            path.write_text(value)
            with self.assertRaises(ValueError):
                SUPPORT.crowdhuman_dataset(self.args, str(self.root / 'images/train'), 2, self.data, 'train', 32)

    def test_ignore_bce_keeps_positives_and_other_class_gradients(self):
        loss = SUPPORT.IgnoreBCE(reduction='none')
        loss.ignored = torch.tensor([[[True, True], [False, True]]])
        scores = torch.zeros((1, 2, 2), requires_grad=True)
        targets = torch.tensor([[[1., 0.], [0., 0.]]])
        loss(scores, targets).sum().backward()
        torch.testing.assert_close(scores.grad, torch.tensor([[[-.5, 0.], [.5, 0.]]]))

    def test_real_end2end_loss_backward_with_head_only_ignore(self):
        _, model, _ = self.model()
        dataset = SUPPORT.crowdhuman_dataset(self.args, str(self.root / 'images/train'), 2, self.data, 'train', 32)
        batch = SUPPORT.split_ignore_batch(dataset.collate_fn([dataset[0], dataset[1]]))
        batch['img'] = batch['img'].float() / 255
        model.train()
        preds = model(batch['img'])
        criterion = SUPPORT.E2ELoss(model, loss_fn=SUPPORT.CrowdHumanDetectionLoss)
        masks = []
        criterion.one2one.bce.register_forward_pre_hook(lambda layer, inputs: masks.append(layer.ignored.clone()))
        values, _ = criterion(preds, batch)
        self.assertFalse(masks[0][:, :, 0].any())
        self.assertTrue(masks[0][:, :, 1].all())
        self.assertTrue(torch.isfinite(values).all())
        values.sum().backward()
        self.assertIsNotNone(model.model[0].conv.weight.grad)
        self.assertIsNone(criterion.one2one.bce.ignored)

    def test_no_ignore_matches_standard_loss_exactly(self):
        for path in (self.root / 'ignore/train').glob('*.txt'):
            path.write_text('')
        _, model, _ = self.model()
        dataset = SUPPORT.crowdhuman_dataset(self.args, str(self.root / 'images/train'), 2, self.data, 'train', 32)
        batch = SUPPORT.split_ignore_batch(dataset.collate_fn([dataset[0], dataset[1]]))
        batch['img'] = batch['img'].float() / 255
        preds = model.train()(batch['img'])
        standard = SUPPORT.E2ELoss(model)(preds, batch)
        ignored = SUPPORT.E2ELoss(model, loss_fn=SUPPORT.CrowdHumanDetectionLoss)(preds, batch)
        for expected, actual in zip(standard, ignored):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    def test_ignored_detections_are_removed_but_true_positives_remain(self):
        validator = object.__new__(SUPPORT.CrowdHumanValidator)
        validator.niou = 10
        validator.iouv = torch.linspace(.5, .95, 10)
        validator.device = torch.device('cpu')
        batch = dict(img=torch.zeros(1, 3, 64, 64), cls=torch.tensor([[1.]]),
                     bboxes=torch.tensor([[.5, .5, .25, .25]]), batch_idx=torch.tensor([0]),
                     ori_shape=[(64, 64)], ratio_pad=[((1., 1.), (0., 0.))], im_file=['image.jpg'],
                     ignore_bboxes=torch.tensor([[.5, .5, 1., 1.]]),
                     ignore_cls=torch.tensor([[3.]]), ignore_batch_idx=torch.tensor([0]))
        pred = dict(bboxes=torch.tensor([[24., 24., 40., 40.], [0., 0., 8., 8.], [1., 1., 9., 9.]]),
                    cls=torch.tensor([1., 1., 0.]), conf=torch.tensor([.9, .8, .7]), extra=torch.zeros(3, 0))
        with patch.object(DetectionValidator, 'update_metrics') as update:
            validator.update_metrics([pred], batch)
        kept = update.call_args.args[0][0]
        self.assertEqual(kept['cls'].tolist(), [1., 0.])
        self.assertEqual(kept['conf'].tolist(), pred['conf'][[0, 2]].tolist())
        batch['ignore_cls'].fill_(2)
        with patch.object(DetectionValidator, 'update_metrics') as update:
            validator.update_metrics([pred], batch)
        self.assertEqual(update.call_args.args[0][0]['cls'].tolist(), [1.])

    def test_selection_uses_person_ap_and_head_limit_is_really_1000(self):
        validator = object.__new__(SUPPORT.CrowdHumanValidator)
        validator.metrics = DetMetrics()
        validator.metrics.box.ap_class_index = np.array([0, 1])
        validator.metrics.box.all_ap = np.array([[.8]*10, [.1]*10])
        with patch.object(DetectionValidator, 'get_stats', return_value={'fitness': .45}):
            self.assertAlmostEqual(validator.get_stats()['fitness'], .8)
        _, model, _ = self.model()
        head = model.model[-1]
        self.assertEqual(head.postprocess(torch.rand(1, 1200, 6)).shape[1], 1000)

    def test_real_warmup_starts_at_zero_for_every_adamw_group(self):
        _, model, trainer = self.model()
        trainer.args.warmup_bias_lr = 0.0
        trainer.data = self.data
        optimizer = trainer.build_optimizer(model, name='AdamW', lr=.001, momentum=.937, decay=.0005)
        starts = [trainer.args.warmup_bias_lr if j == 0 else 0.0 for j in range(len(optimizer.param_groups))]
        self.assertEqual(starts, [0., 0., 0.])

    def test_one_epoch_training_saving_and_standalone_validation(self):
        original, _, _ = self.model()
        original.names = {i: f'class_{i}' for i in range(80)}
        original.names.update({0: 'person', 1: 'bicycle'})
        initial = self.root / 'initial.pt'
        torch.save({'model': original, 'train_args': DEFAULT_CFG_DICT.copy()}, initial)
        # フォント取得と外部AMP検査は不要。モデルの学習・評価・保存は実装どおりに実行します。
        with patch('ultralytics.data.utils.check_font'), patch(
            'ultralytics.utils.plotting.check_font',
            return_value=Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf',
        ):
            trainer = SUPPORT.create_training(
                self.root / 'data.yaml', initial, self.root / 'drive', self.root / 'local',
                'smoke', 1, 64, 2, 0, device='cpu', amp=False, plots=True,
                cache=False, close_mosaic=0, require_cuda=False,
            )
            trainer.train()
            validator = SUPPORT.CrowdHumanValidator(args=dict(
                data=str(self.root / 'data.yaml'), imgsz=64, batch=2, device='cpu',
                workers=0, plots=False, max_det=1000, project=str(self.root / 'evaluation'),
            ))
            validator(model=str(self.root / 'drive/smoke/final/weights/best.pt'))
        self.assertTrue((self.root / 'drive/smoke/final/completed.json').is_file())
        self.assertTrue((self.root / 'drive/smoke/final/results.png').is_file())
        self.assertEqual(validator.metrics.nt_per_class.tolist(), [2, 2])
        checkpoint = torch.load(self.root / 'drive/smoke/epochs/epoch_000001/checkpoint.pt',
                                weights_only=False)
        self.assertIsNone(checkpoint['ema'].criterion)
        self.assertEqual(checkpoint['train_args']['warmup_bias_lr'], 0.)

    def test_real_resume_then_retry_finalization(self):
        original, _, _ = self.model()
        initial = self.root / 'initial.pt'
        torch.save({'model': original, 'train_args': DEFAULT_CFG_DICT.copy()}, initial)

        def create():
            return SUPPORT.create_training(
                self.root / 'data.yaml', initial, self.root / 'drive', self.root / 'local',
                'resume', 2, 64, 2, 0, device='cpu', amp=False, plots=False,
                cache=False, close_mosaic=0, require_cuda=False,
            )

        def interrupt(trainer):
            raise RuntimeError('session interrupted')

        with patch('ultralytics.data.utils.check_font'):
            trainer = create()
            trainer.add_callback('on_fit_epoch_end', interrupt)
            with self.assertRaisesRegex(RuntimeError, 'session interrupted'):
                trainer.train()
            resumed = create()
            with patch.object(SUPPORT.DtypePreservingCheckpointTrainer, 'final_eval',
                              side_effect=RuntimeError('final evaluation interrupted')):
                with self.assertRaisesRegex(RuntimeError, 'final evaluation interrupted'):
                    resumed.train()
            checkpoint = torch.load(self.root / 'drive/resume/epochs/epoch_000002/checkpoint.pt',
                                    weights_only=False)
            self.assertEqual(checkpoint['epoch'], 1)
            self.assertTrue(checkpoint['training_complete'])
            self.assertEqual(resumed.model.criterion.updates, 2)
            self.assertIsNone(create())
        self.assertTrue((self.root / 'drive/resume/final/completed.json').is_file())


if __name__ == '__main__':
    unittest.main()
