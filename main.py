import argparse
import hashlib
import json

import os
from pathlib import Path
import random
import tempfile
from datetime import datetime, timezone

from PIL import Image, ImageDraw
from detector import fixture, train, predict, evaluate, rect


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def create(p, data):
    # Publish only complete files. Hard link creation fails if destination exists.
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(json.dumps(data, ensure_ascii=False, indent=2).encode())
    try:
        os.link(tmp,p)
    finally:
        tmp.unlink()


def parse(text, names):
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        c,x,y,w,h = line.split()
        c = int(c)
        x,y,w,h = map(float,(x,y,w,h))
        require(0 <= c < len(names) and 0 < w <= 1 and 0 < h <= 1 and
                w/2-1e-7 <= x <= 1-w/2+1e-7 and h/2-1e-7 <= y <= 1-h/2+1e-7,
                'invalid YOLO box')
        boxes.append([c,x,y,w,h])
    return boxes


def classes(root):
    names = (root/'classes.txt').read_text(encoding='utf-8-sig').splitlines()
    require(names and len(set(names))==len(names) and all(n.strip()==n and n for n in names),
            'invalid classes')
    return names


def inventory(root):
    for sub in ('images','labels','staging'):
        directory = root/sub
        require(directory.resolve()==directory.absolute(),'linked directory refused')
    require((root/'labels').is_dir(),'missing labels directory')
    files = {}
    for p in sorted((root/'images').iterdir()):
        if p.suffix.lower() not in ('.png','.jpg','.jpeg','.bmp'):
            continue
        require(p.is_file() and not p.is_symlink() and p.stem.casefold() not in files,
                'invalid or duplicate image stem')
        files[p.stem.casefold()] = p
    return files


def label(root,p):
    return root/'labels'/(p.stem+'.txt')


def run(root, weights=None):
    names = classes(root)
    files = inventory(root)
    seeds = (root/'seed.txt').read_text(encoding='utf-8-sig').splitlines()
    require(len(seeds)>=3 and len(set(seeds))==len(seeds), 'need >=3 distinct seed filenames')
    samples, reserved, pool = {}, {}, []
    for p in files.values():
        target = label(root,p)
        if target.exists():
            sha = digest(p)
            if p.name in seeds:
                require(sha not in samples,'duplicate seed bytes')
                samples[sha] = (p,parse(target.read_text(encoding='utf-8-sig'),names))
            reserved[sha] = p.name
        elif p.name not in seeds:
            pool.append(p)
    require(len(samples)==len(seeds),'missing seed image/label')
    items = sorted(samples.values(),key=lambda pair:pair[0].name)
    random.Random(42).shuffle(items)
    cut = max(1,len(items)//5)
    val,fit = items[:cut],items[cut:]
    stage = root/'staging'
    stage.mkdir()
    if weights:
        from adapter import backend
        model,infer = backend(stage,weights,fit,val,names)
    else:
        model = train(fit,names)
        infer = lambda p: predict(p,model)
    require(model['names']==names,'class order mismatch')
    create(stage/'model.json',model)
    report = dict(classes=names, seed=42, model=digest(stage/'model.json'),
                  train=[p.name for p,_ in fit], validation=[p.name for p,_ in val],
                  metrics=evaluate(val,infer), queue=[], skipped=[])
    for p in pool:
        sha = digest(p)
        if sha in reserved:
            report['skipped'].append(p.name)
            continue
        row = dict(image=p.name, sha=sha, scores=[], status='error', source=report['model'])
        try:
            detections = infer(p)
            text = ''.join(' '.join(map(str,box))+'\n' for box,_ in detections)
            boxes = parse(text,names)
            scores = [float(s) for _,s in detections]
            require(all(0<=s<=1 for s in scores),'invalid score')
            with Image.open(p) as im:
                preview = im.convert('RGB')
            draw = ImageDraw.Draw(preview)
            for box,s in zip(boxes,scores):
                l,t,r,b = rect(box,*preview.size)
                draw.rectangle((l,t,r-1,b-1),outline='yellow')
                draw.text((l,max(0,t-11)),f'{box[0]} {s:.2f}',fill='black',stroke_width=1,stroke_fill='white')
            preview.save(stage/(p.stem+'.preview.png'))
            txt = stage/(p.stem+'.txt')
            txt.write_text(text,encoding='ascii')
            require(sha==digest(p),'image changed')
            row.update(scores=scores, label=digest(txt),
                       status='empty' if not scores else 'low' if min(scores)<.75 else 'check')
        except Exception as error:
            row['reason'] = str(error)
        report['queue'].append(row)
    report['queue'].sort(key=lambda q: (['error','empty','low','check'].index(q['status']),
                                         min(q['scores'],default=0)))
    create(stage/'report.json',report)
    return report


def review(root, filename, action):
    stage = root/'staging'
    report = read(stage/'report.json')
    p = next((p for p in inventory(root).values() if p.name==filename),None)
    row = next((r for r in report['queue'] if r['image']==filename),None)
    require(p and row and action in ('accept','reject','recover'),'unknown request')
    journal = stage/(p.stem+'.decision.json')
    done = stage/(p.stem+'.done.json')
    target = label(root,p)
    require(not done.exists(),'already reviewed')
    if action == 'reject':
        create(journal,dict(action=action,row=row,time=datetime.now(timezone.utc).isoformat()))
        return 'rejected'
    require(row['status'] in ('low','check'),'needs manual labeling')
    names = classes(root)
    require(names==report['classes']==read(stage/'model.json')['names'] and
            report['model']==digest(stage/'model.json')==row['source'],'model or classes changed')
    require(filename not in report['train']+report['validation'] and
            filename not in (root/'seed.txt').read_text(encoding='utf-8-sig').splitlines(),
            'protected seed')
    txt = stage/(p.stem+'.txt')
    require(digest(p)==row['sha'] and digest(txt)==row['label'],'image or prediction changed')
    require(parse(txt.read_text(encoding='ascii'),names),'empty label')
    if action=='accept':
        require(not target.exists(),'existing label protected')
        create(journal,dict(action=action,row=row,time=datetime.now(timezone.utc).isoformat()))
    decision = read(journal)
    require(decision['action']=='accept' and decision['row']==row,'decision conflict')
    if not target.exists():
        # Copy to a separate inode so editing the final label cannot mutate evidence.
        with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as f:
            tmp = Path(f.name)
            f.write(txt.read_bytes())
        try:
            require(digest(tmp)==row['label'],'changed prediction')
            os.link(tmp,target)
        finally:
            tmp.unlink()
    else:
        require(action=='recover' and digest(target)==row['label'],'existing label protected')
    create(done,dict(label=row['label'],time=datetime.now(timezone.utc).isoformat()))
    return 'accepted'


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('action',choices=['demo','run','accept','reject','recover'])
    cli.add_argument('root',type=Path)
    cli.add_argument('image',nargs='?')
    cli.add_argument('--weights',type=Path)
    a = cli.parse_args()
    root = a.root.resolve()
    try:
        if a.action=='demo':
            fixture(root)
        if a.action in ('demo','run'):
            report = run(root,a.weights)
            print(json.dumps(report['metrics']))
            for row in report['queue']:
                print(row['status'],row['image'],row['scores'])
            print(root/'staging'/'report.json')
        else:
            print(review(root,a.image,a.action))
    except (ValueError,OSError,KeyError) as exc:
        cli.error(str(exc))
