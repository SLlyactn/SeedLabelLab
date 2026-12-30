"""CPU baseline for isolated solid colour objects."""
from statistics import mean
import math
import numpy as np
from PIL import Image, ImageDraw


def pixels(path):
    with Image.open(path) as im:
        if im.width * im.height > 4_000_000:
            raise ValueError('CPU prototype limit: 4 MP')
        return np.array(im.convert('RGB'), dtype=np.float32)


def rect(box, w, h):
    c, x, y, a, b = box
    return (round((x-a/2)*w), round((y-b/2)*h),
            round((x+a/2)*w), round((y+b/2)*h))


def train(samples, names):
    groups = [[] for _ in names] + [[]]
    for path, boxes in samples:
        im = pixels(path)
        h, w = im.shape[:2]
        bg = np.ones((h,w), bool)
        for box in boxes:
            l,t,r,b = rect(box,w,h)
            if l >= r or t >= b:
                raise ValueError('subpixel seed')
            groups[box[0]].append(np.median(im[t:b,l:r], axis=(0,1)))
            bg[t:b,l:r] = False
        if bg.any():
            groups[-1].append(np.median(im[bg], axis=0))
    if not all(groups):
        raise ValueError('training split must cover all classes and background')
    return dict(names=names, centers=[np.mean(g,axis=0).tolist() for g in groups])


def predict(path, model):
    im = pixels(path)
    h,w = im.shape[:2]
    best = np.full((h,w), np.inf)
    mask = np.full((h,w), -1)
    for i, center in enumerate(model['centers']):
        distance = np.linalg.norm(im - np.array(center,dtype='f'), axis=2)
        closer = distance <= best
        mask[closer] = i
        best[closer] = distance[closer]
    out = []
    for y,x in zip(*np.where(mask < len(model['names']))):
        c = int(mask[y,x])
        if c < 0:
            continue
        stack = [(int(y), int(x))]
        mask[y,x] = -1
        l = r = int(x)
        t = b = int(y)
        n = total = 0
        while stack:
            j,k = stack.pop()
            l,r,t,b = min(l,k),max(r,k),min(t,j),max(b,j)
            n += 1
            total += float(best[j,k])
            for v,u in ((j-1,k),(j+1,k),(j,k-1),(j,k+1)):
                if 0 <= v < h and 0 <= u < w and mask[v,u] == c:
                    mask[v,u] = -1
                    stack.append((v,u))
        if n >= 6:
            box = [c,(l+r+1)/(2*w),(t+b+1)/(2*h),(r-l+1)/w,(b-t+1)/h]
            out.append((box, math.exp(-total/n/90)))
            if len(out) > 200:
                raise ValueError('too many components')
    return out


def iou(a,b):
    def edges(q):
        _,x,y,w,h = q
        return x-w/2,y-h/2,x+w/2,y+h/2
    l,t,r,d = edges(a)
    L,T,R,D = edges(b)
    area = max(0,min(r,R)-max(l,L))*max(0,min(d,D)-max(t,T))
    return min(1.0,area/(a[3]*a[4]+b[3]*b[4]-area))


def evaluate(samples, infer):
    tp = count = actual = 0
    overlaps = []
    for path, truth in samples:
        left = list(truth)
        actual += len(left)
        for box,score in sorted(infer(path),key=lambda x:-x[1]):
            count += 1
            hits = [(iou(box,q),q) for q in left if q[0]==box[0]]
            if hits and max(hits)[0] >= .5:
                overlap,q = max(hits)
                left.remove(q)
                tp += 1
                overlaps.append(overlap)
    return dict(tp=tp, predicted=count, truth=actual, precision=tp/count if count else None,
                recall=tp/actual if actual else None, matched_iou=mean(overlaps) if tp else None)


def fixture(root):
    root.mkdir()
    for sub in ('images','labels'):
        (root/sub).mkdir()
    (root/'classes.txt').write_text('coral\nocean\n')
    for i in range(16):
        im = Image.new('RGB',(96,64),(240,240,240))
        rows = []
        for c,color in enumerate([(205+i,36,40),(25,75+i,200)]):
            if i==14:
                break
            x,y = 3+i+c*44, 4+(i*7+c*5)%30
            if i==13 and c==0:
                color = (148,104,70)
            ImageDraw.Draw(im).rectangle((x,y,x+15,y+19),fill=color)
            rows.append(f'{c} {(x+8)/96} {(y+10)/64} {16/96} {20/64}')
        im.save(root/'images'/f's{i:02}.png')
        if i<12:
            (root/'labels'/f's{i:02}.txt').write_text('\n'.join(rows))
    (root/'images'/'broken.png').write_bytes(b'invalid fixture')
    (root/"seed.txt").write_text("".join(f"s{i:02}.png\n" for i in range(12)))
