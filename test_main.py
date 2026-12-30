from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import os
import shutil
from main import fixture, run, review, parse, read
from detector import predict, train, evaluate
from adapter import check_names


class Workflow(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir='.')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()/'data'
        fixture(self.root)
        self.stage = self.root/'staging'
        self.target = self.root/'labels/s12.txt'

    def decide(self,action='accept',name='s12.png'):
        return review(self.root,name,action)

    def test_split(self):
        r = run(self.root)
        self.assertEqual(len(r['train']),10)
        self.assertEqual(len(r['validation']),2)
        self.assertFalse(set(r['train']) & set(r['validation']))
        self.assertEqual(r['metrics']['tp'],4)
        self.assertEqual(r['metrics']['matched_iou'],1)
        other = self.root.parent/'other'
        fixture(other)
        self.assertEqual(run(other)['validation'],r['validation'])

    def test_learning(self):
        p = self.root/'images/s00.png'
        boxes = parse((self.root/'labels/s00.txt').read_text(),['a','b'])
        fit = train([(p,boxes)],['a','b'])
        self.assertEqual(predict(p,fit)[0][0][0],0)
        for box in boxes:
            box[0] = 1-box[0]
        self.assertEqual(predict(p,train([(p,boxes)],['a','b']))[0][0][0],1)

    def test_queue(self):
        rows = run(self.root)['queue']
        self.assertEqual([r['status'] for r in rows],['error','empty','low','check','check'])
        self.assertFalse(self.target.exists())
        self.assertTrue((self.stage/'s13.preview.png').exists())

    def test_accept(self):
        run(self.root)
        self.decide()
        self.assertEqual([len(s.split()) for s in self.target.read_text().splitlines()],[5,5])
        self.target.write_text('later correction')
        self.assertNotEqual(self.target.read_bytes(),(self.stage/'s12.txt').read_bytes())
        with self.assertRaises(ValueError):
            self.decide('recover')

    def test_reject(self):
        run(self.root)
        self.decide('reject')
        with self.assertRaises(FileExistsError):
            self.decide()
        self.assertFalse(self.target.exists())

    def test_recover(self):
        run(self.root)
        link = os.link
        def interrupt(a,b):
            if b==self.target:
                raise OSError('simulated interruption')
            link(a,b)
        with mock.patch('os.link',side_effect=interrupt), self.assertRaises(OSError):
            self.decide()
        self.assertFalse(self.target.exists())
        self.decide('recover')
        self.assertTrue(self.target.exists())

    def test_new_manual(self):
        run(self.root)
        self.target.touch()
        with self.assertRaises(ValueError):
            self.decide()
        self.assertEqual(self.target.stat().st_size,0)

    def test_existing(self):
        self.target.touch()
        r = run(self.root)
        self.assertNotIn('s12.png',r['train']+r['validation']+[q['image'] for q in r['queue']])

    def test_seed_copy(self):
        shutil.copyfile(self.root/'images/s00.png',self.root/'images/copy.png')
        self.assertEqual(run(self.root)['skipped'],['copy.png'])

    def test_validation_guard(self):
        r = run(self.root)
        for name in r['validation']+['s14.png','broken.png','../s12.png']:
            with self.assertRaises(ValueError):
                self.decide(name=name)

    def test_class_change(self):
        run(self.root)
        (self.root/'classes.txt').write_text('ocean\ncoral')
        with self.assertRaises(ValueError):
            self.decide()

    def test_order_adapter(self):
        with self.assertRaises(ValueError):
            check_names({0:'b',1:'a'},['a','b'])

    def test_changed_image(self):
        run(self.root)
        (self.root/'images/s12.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.decide()

    def test_changed_prediction(self):
        run(self.root)
        (self.stage/'s12.txt').write_text('0 .5 .5 .1 .1')
        with self.assertRaises(ValueError):
            self.decide()

    def test_invalid_rows(self):
        for row in ['0 .5 .5 .2 .2 .8','0 nan .5 .1 .1','2 .5 .5 .2 .2','0 .1 .1 .8 .8']:
            with self.assertRaises(ValueError):
                parse(row,['a','b'])

    def test_no_rerun(self):
        run(self.root)
        with self.assertRaises(FileExistsError):
            run(self.root)

    def test_double_prediction(self):
        b = [0,.5,.5,.1,.1]
        self.assertEqual(evaluate([(None,[b])],lambda p:[(b,.8),(b,.9)])['precision'],.5)

    def test_same_stem(self):
        (self.root/'images/s12.jpg').touch()
        with self.assertRaises(ValueError):
            run(self.root)
