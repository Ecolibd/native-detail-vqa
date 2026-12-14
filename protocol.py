"""Image construction, response parsing and proposal mapping for locally held benchmarks."""
from hashlib import sha256
import io
import json
import math
import random
import re

from PIL import Image
from box_shift import policies

VERSION = "pn-expanded-v1"


ABSTENTION = "ABSTAIN"


def clip(box, size):
    if len(box) != 4 or not all(math.isfinite(x) for x in box):
        return None
    w, h = size
    x0, y0, x1, y1 = box
    out = max(0, math.floor(x0)), max(0, math.floor(y0)), min(w, math.ceil(x1)), min(h, math.ceil(y1))
    return out if min(out[2] - out[0], out[3] - out[1]) > 1 else None


def candidate_boxes(evidence, size):
    l, t, r, b = evidence
    w, h = r-l, b-t
    cx, cy = (size[0]-w)//2, (size[1]-h)//2
    pad = max(8, math.ceil(max(w, h) * .25))
    return {
        "evidence": evidence,
        "context": clip((l-pad, t-pad, r+pad, b+pad), size),
        "center": (cx, cy, cx+w, cy+h),
    }


def vstar_rows(directory):
    for path in sorted(p for section in ("direct_attributes", "relative_position")
                       for p in (directory / section).glob("*.json")):
        annotation = json.loads(path.read_text(encoding="utf8"))
        images = [p for p in path.parent.glob(path.stem + ".*") if p != path]
        if len(images) != 1:
            raise ValueError(f"Expected one image for {path}")
        source = images[0]
        blob = source.read_bytes()
        with Image.open(io.BytesIO(blob)) as image:
            size = image.size
        boxes = [clip((x, y, x+w, y+h), size) for x, y, w, h in annotation["bbox"]]
        boxes = [b for b in boxes if b is not None]
        if len(boxes) != len(annotation["bbox"]) or not boxes:
            yield None
            continue
        evidence = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                    max(b[2] for b in boxes), max(b[3] for b in boxes))
        options = annotation["options"]
        qid = f"vstar:{path.parent.name}:{path.stem}"
        indices = list(range(len(options)))
        random.Random(f"{VERSION}|{qid}").shuffle(indices)
        labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(indices)]
        choices = "\n".join(f"{label}. {options[i]}" for label, i in zip(labels, indices))
        yield {
            "id": qid, "dataset": "vstar", "task": path.parent.name, "kind": "choice",
            "question": annotation["question"] + "\n" + choices, "allowed": labels,
            "answers": [labels[indices.index(0)]], "size": size,
            "boxes": candidate_boxes(evidence, size), "target_boxes": boxes,
            "locator": source.relative_to(directory).as_posix(), "source_sha256": sha256(blob).hexdigest(),
        }


def zoom_records(path, columns):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2, columns=columns, use_threads=False):
        yield from batch.to_pylist()


def zoom_rows(path):
    columns = ("id", "query", "response", "bbox", "question_type", "image")
    for index, row in enumerate(zoom_records(path, columns)):
        blob = row["image"]["bytes"]
        with Image.open(io.BytesIO(blob)) as image:
            size = image.size
        box = clip(row["bbox"], size)
        question = row["query"].replace("<image>", "").strip()
        answer = row["response"].strip()
        labels = "".join(re.findall(r"(?m)^\s*([A-H])[.)]\s+", question))
        choice = row["question_type"].casefold() == "mcq"
        if box is None or not answer or (choice and (len(labels) < 2 or answer.upper() not in labels)):
            yield None
            continue
        yield {
            "id": f"zoom:{row['id']}", "dataset": "zoom", "task": row["question_type"],
            "kind": "choice" if choice else "short", "question": question,
            "allowed": labels if choice else "", "answers": [answer.upper() if choice else answer],
            "size": size, "boxes": candidate_boxes(box, size), "target_boxes": [box],
            "locator": index, "source_sha256": sha256(blob).hexdigest(),
        }


def size_at(image, edge, downsample_only=False):
    scale = edge / max(image.size)
    if downsample_only and scale >= 1:
        return image
    return image.resize(tuple(max(1, round(v*scale)) for v in image.size), Image.Resampling.BICUBIC)


def reconstruct(image, edge):
    preview = size_at(image, edge, downsample_only=True)
    return preview.resize(image.size, Image.Resampling.BICUBIC) if preview.size != image.size else image


def make_view(image, box, path, edge):
    source = reconstruct(image, edge) if path.startswith("P") else image
    return size_at(source.crop(box), 672)


def build_prompt(row, text_only=False):
    if text_only:
        intro = "No image is provided. If the question alone is insufficient, reply ABSTAIN."
    else:
        intro = "Answer using the visible image. If the visual evidence is insufficient, reply ABSTAIN."
    style = (
        f"Reply with exactly one option letter ({', '.join(row['allowed'])}) or ABSTAIN."
        if row["kind"] == "choice" else "Reply with a short answer or exactly ABSTAIN."
    )
    return f"{intro} {style}\n\n{row['question']}"


def parse(raw, allowed=""):
    answer = raw.strip()
    if re.fullmatch(r"(?:abstain|insufficient evidence|cannot determine|unanswerable)[.!]?", answer, re.I):
        return "abstain", ""
    if not answer or "\n" in answer or len(answer) > 160:
        return "invalid", ""
    if allowed:
        candidate = re.fullmatch(r"\(?([A-Z])\)?[.)]?", answer, re.I)
        if not candidate or candidate[1].upper() not in allowed:
            return "invalid", ""
        return "answer", candidate[1].upper()
    return "answer", answer


TEMPLATE="""Locate the visual evidence needed to answer the following question. Do not answer it.
Question: {question}
Return a single tight bounding box around the target object. If the question compares objects, enclose both in one box. Use absolute pixel coordinates in this {w} by {h} image, with origin at the upper left. Output only [x_min, y_min, x_max, y_max] or [] if you cannot locate the evidence."""


GRAMMAR=r'''root ::= "[" (int ", " int ", " int ", " int)? "]"
int ::= "0" | [1-9] [0-9]? [0-9]? [0-9]?'''


def grid(w,h):
    return min(((28*x,28*y) for x in range(1,100) for y in range(1,100) if 1024<=x*y<=1152),
        key=lambda xy:abs(math.log((xy[0]*h)/(xy[1]*w)))+0.12*abs(math.log(xy[0]*xy[1]/(784*1088))))


def scene(im):
    return im.resize(grid(*im.size),Image.Resampling.BICUBIC)


def mapbox(raw,shape,size):
    try: pts=json.loads(raw)
    except ValueError: return None,'malformed'
    if pts==[]:return None,'empty'
    if type(pts)!=list or len(pts)!=4 or any(type(v)!=int for v in pts):return None,'malformed'
    x,y,r,b=pts
    w,h=shape
    if x>=r or y>=b:return None,'degenerate'
    if min(x,y)<0 or r>w or b>h:return None,'outside'
    a,c=size
    return [math.floor(x*a/w),math.floor(y*c/h),math.ceil(r*a/w),math.ceil(b*c/h)],'valid'


CASES=['base','focus','offset','A224','B224','A896','B896']


def geometry(row,size):
    boxes=policies(row)
    W,H=size
    sw,sh=row['size']
    x,y,r,b=boxes['evidence']
    w=max(1,round((r-x)*W/sw))
    h=max(1,round((b-y)*H/sh))
    def project(rect):
        u,v=rect[:2]
        l=min(W-w,round(u*W/sw))
        t=min(H-h,round(v*H/sh))
        return l,t,l+w,t+h
    return [project(boxes[k]) for k in ('evidence','shift20')]


def views(row, directory):
    path=directory/row['locator']
    blob=path.read_bytes()
    assert sha256(blob).hexdigest()==row['source_sha256']
    source=Image.open(io.BytesIO(blob)).convert('RGB')
    assert list(source.size)==row['size']
    boxes=policies(row)
    high=size_at(source,896)
    low=size_at(source,224).resize(high.size,Image.Resampling.BICUBIC)
    a,b=geometry(row,high.size)
    out={'base':(low,None)}
    for name,box in [('focus',a),('offset',b)]:
        frame=low.copy()
        frame.paste(high.crop(box),box)
        out[name]=(frame,box)
    for edge in (224,896):
        rec=reconstruct(source,edge)
        for label,key in [('A','evidence'),('B','shift20')]:
            out[label+str(edge)]=(make_view(rec,boxes[key],'N',0),boxes[key])
    assert list(out)==CASES
    return out

def matched_crops(source, box):
    """Return native and 448-preview crops at matching display size."""
    return make_view(source, box, "N", 0), make_view(source, box, "P", 448)


def localization_input(image, question_stem):
    """Provide only the full image and question stem to a separate localizer call."""
    if "\nA. " in question_stem:
        raise ValueError("Pass the question stem without options")
    canvas = scene(image)
    return canvas, TEMPLATE.format(question=question_stem, w=canvas.width, h=canvas.height)


def score(row, raw):
    status, value = parse(raw, row["allowed"])
    normalize = lambda s: " ".join(s.strip().casefold().split())
    return int(status == "answer" and normalize(value) in {normalize(a) for a in row["answers"]})
