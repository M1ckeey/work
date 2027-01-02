"""Fixed-budget egocentric rendering. Map x is east, positive yaw turns left."""
import json
from math import cos, sin, radians
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK = "#152e43"
MUTED = "#506b80"
ACTIVE = "#ce530c"
BLUE = "#0068c5"


def ego(xy, pose):
    x, y, yaw = pose
    dx, dy = xy[0]-x, xy[1]-y
    c, s = cos(radians(yaw)), sin(radians(yaw))
    return dx*s-dy*c, -dx*c-dy*s


def font(px):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", px)
    except OSError:
        return ImageFont.load_default()


def render(data, visuals):
    nodes = data["nodes"]
    pose = nodes[-1]["pose"]
    im = Image.new("RGB", (1024, 768), "#f2f6fa")
    d = ImageDraw.Draw(im)
    small, normal = font(14), font(16)

    def text(x, y, label, color=INK, face=normal):
        d.text((x, y), label, fill=color, font=face)

    d.rectangle((690, 0, 1024, 768), fill=INK)
    local = [ego(n["pose"], pose) for n in nodes]
    scale = min(95, 278/max([1]+[max(abs(a), abs(b)) for a,b in local]))

    def screen(pt):
        return (round(345+pt[0]*scale), round(380+pt[1]*scale))

    coords = [screen(p) for p in local]
    # The raw trail never affects the projection or the edge geometry.
    for e in sorted(data["edges"], key=lambda e: e["task"] == data["owner"]):
        a, b = coords[e["node"]], coords[e["end"]]
        dx, dy = b[0]-a[0], b[1]-a[1]
        length = (dx*dx+dy*dy)**0.5
        if not length:
            continue
        hot = e["task"] == data["owner"]
        d.line([a, b], fill=ACTIVE if hot else "#91a6b8", width=6 if hot else 3)
        if hot and length >= 48:
            x, y = a[0]+dx*0.45, a[1]+dy*0.45
            u, v = dx/length, dy/length
            d.polygon([(x+6*u,y+6*v),(x-6*u+6*v,y-6*v-6*u),
                       (x-6*u-6*v,y-6*v+6*u)], fill=ACTIVE)

    def label(i):
        return f"W{nodes[i]['waypoint']}"

    def point(i):
        return coords[i]

    cards = data["cards"]
    chosen = {c["node"] for c in cards}
    occupied = [(320,350,370,410)]
    priority = sorted(range(len(nodes)), key=lambda i: (
        i not in chosen, i != len(nodes)-1, i != data["start"],
        not nodes[i]["junction"], nodes[i]["lod"], -i))
    displayed = set()
    for i in priority:
        n = nodes[i]
        if n["lod"] == 2 and i not in chosen:
            continue
        if n["place"] in displayed:
            continue
        displayed.add(n["place"])
        x, y = point(i)
        color = ACTIVE if n["active"] else MUTED
        r = 8 if n["lod"] == 0 else 5
        d.ellipse((x-r,y-r,x+r,y+r),fill=color,outline="white",width=2)
        if i == data["start"]:
            d.ellipse((x-12,y-12,x+12,y+12),outline=ACTIVE,width=2)
        group = [k for k, other in enumerate(nodes) if other["place"] == n["place"]]
        # Keep evidence IDs visible even on repeated visits.
        names = [label(k) for k in group if k in chosen]
        names += [label(group[-1]), label(group[0])]
        name = "/".join(list(dict.fromkeys(names))[:3])
        width = 12*len(name)+10
        for u,v in [(x+28,y-31),(x-width-28,y-31)] if i == len(nodes)-1 else [(x+14,y-14),(x-width-14,y-14),(x+10,y+20),
                    (x+10,y-45),(x+10,y+44),(x-width-10,y-45)]:
            if u < 2 or u+width > 685 or v < 48 or v+25 > 700:
                continue
            if any(u < c and u+width > a and v < h and v+25 > b
                   for a,b,c,h in occupied):
                continue
            occupied.append((u,v,u+width,v+25))
            d.rounded_rectangle(occupied[-1],5,fill="white")
            text(u+5,v+3,name,color)
            break

    d.polygon([(345,359),(330,395),(345,389),(360,395)],fill=BLUE,outline="white")
    metres = next((x for x in (1,2,5,10,20,50) if x*scale >= 45),50)
    d.line((510,733,510+metres*scale,733),fill=INK,width=3)
    text(510,705,f"{metres} m",INK,small)
    if not cards:
        text(712,80,"No previous view", "white")
    for j,card in enumerate(cards):
        i = card["node"]
        y = 24+j*246
        edge = data["edges"][i]
        view = edge["direction"] if card["key"] == "direction" else "arrival"
        text(706,y,f"{label(i)}   {card['role']}   {view}", "#ffbf79",small)
        raw = visuals[i][card["key"]].convert("RGB")
        thumb = raw.copy()
        thumb.thumbnail((300,176))
        im.paste(thumb,(857-thumb.width//2,y+24+(176-thumb.height)//2))
        text(706,y+202,edge["goal"][:31], "white",small)
    return im


def replay(path):
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf8"))
    images = {}
    for card in data["cards"]:
        with Image.open(path.parent / card["file"]) as image:
            images[card["node"]] = {card["key"]: image.convert("RGB")}
    # Older snapshots retained popped visits. Rebuild their W-only chain.
    keep = [i for i,n in enumerate(data["nodes"]) if "waypoint" in n]
    if len(keep) != len(data["nodes"]):
        ids = {old: new for new, old in enumerate(keep)}
        data["nodes"] = [data["nodes"][i] for i in keep]
        data["edges"] = [dict(data["edges"][i], node=j, end=j+1)
                         for j,i in enumerate(keep[:-1])]
        data["start"] = next(j for j,i in enumerate(keep) if i >= data["start"])
        data["cards"] = [dict(c, node=ids[c["node"]]) for c in data["cards"]
                         if c["node"] in ids]
        images = {ids[i]: view for i,view in images.items() if i in ids}
    return render(data, images)
