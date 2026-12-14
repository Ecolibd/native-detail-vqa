"""Locked geometry for the annotation-offset sensitivity experiment."""
from hashlib import sha256


def key(label):
    return sha256(("box-shift-v1|" + label).encode()).digest()


def choose(rows, dataset):
    if dataset == "vstar":
        return rows
    selected = set()
    for kind, n in (("choice", 132), ("short", 48)):
        ranked = sorted((r for r in rows if r["kind"] == kind), key=lambda r: key(r["id"]))
        if len(ranked) < n:
            raise ValueError("Insufficient eligible ZoomBench questions")
        selected.update(r["id"] for r in ranked[:n])
    return [r for r in rows if r["id"] in selected]


def iou(a, b):
    w = max(0, min(a[2],b[2])-max(a[0],b[0]))
    h = max(0, min(a[3],b[3])-max(a[1],b[1]))
    intersection = w*h
    total = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])
    return intersection/(total-intersection)


def policies(row):
    l,t,r,b = box = tuple(row["boxes"]["evidence"])
    width,height = row["size"]
    directions = [(-1,0,l,r-l),(1,0,width-r,r-l),(0,-1,t,b-t),(0,1,height-b,b-t)]
    ranked = sorted(directions, key=lambda d: key(f"{row['id']}|{d[0]}|{d[1]}"))
    dx,dy,room,extent = next(
        (d for d in ranked if d[2] >= round(2*d[3]/3)),
        max(ranked,key=lambda d: d[2]/d[3]),
    )
    result={"evidence":box}
    for name,fraction in (("shift50",1/3),("shift20",2/3)):
        distance=min(room,round(extent*fraction))
        result[name]=(l+dx*distance,t+dy*distance,r+dx*distance,b+dy*distance)
    return result
