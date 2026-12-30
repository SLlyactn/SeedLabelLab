"""Optional only. Requires an isolated, offline Ultralytics installation."""
import json
import os
import shutil


def check_names(mapping, expected):
    if mapping != dict(enumerate(expected)):
        raise ValueError('trained model class order mismatch')


def backend(stage, weights, fit, val, names):
    weights = weights.resolve(strict=True)
    if not weights.is_file() or weights.suffix != '.pt':
        raise ValueError('trusted local detection .pt required')
    work = stage/'yolo'
    work.mkdir()
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false',
                      YOLO_CONFIG_DIR=str(work), MPLBACKEND='Agg',
                      WANDB_MODE='disabled')
    from ultralytics import YOLO
    import ultralytics

    for split, samples in [('train',fit),('val',val)]:
        for sub in ('images','labels'):
            (work/sub/split).mkdir(parents=True)
        for p,boxes in samples:
            shutil.copyfile(p,work/'images'/split/p.name)
            (work/'labels'/split/(p.stem+'.txt')).write_text(
                ''.join(' '.join(map(str,b))+'\n' for b in boxes),encoding='ascii')
    config = work/'data.yaml'
    config.write_text(json.dumps(dict(path=work.as_posix(),train='images/train',
                                      val='images/val',names=names)),encoding='utf8')
    trainer = YOLO(str(weights))
    if trainer.task != 'detect':
        raise ValueError('detection only')
    trainer.train(data=str(config), device='cpu', epochs=5, workers=0, batch=2,
                  imgsz=320, project=str(work), name='fit', seed=42, amp=False,
                  plots=False, show=False, save=True)
    best = trainer.trainer.best.resolve(strict=True)
    detector = YOLO(str(best))
    check_names(detector.names,names)

    def infer(path):
        result = detector.predict(source=str(path),device='cpu',conf=.1,
                                  verbose=False,show=False,save=False)[0]
        check_names(result.names,names)
        return [([int(c),*xywh],float(s)) for c,xywh,s in zip(
            result.boxes.cls.tolist(),result.boxes.xywhn.tolist(),result.boxes.conf.tolist())]

    import hashlib
    return dict(names=names,version=ultralytics.__version__,best=str(best),
                sha256=hashlib.sha256(best.read_bytes()).hexdigest()),infer
