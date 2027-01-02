"""Fixed-budget egocentric rendering. Map x is east, positive yaw turns left."""
import json
from functools import lru_cache
from math import cos, sin, radians
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PAPER = "#f4f8f8"
RULE = "#d4e2e4"
BADGES = {"LAST MOVE": "#00796e", "TASK START": "#7148ac", "JUNCTION": "#945408"}
INK = "#132f3b"
MUTED = "#506b80"
ACTIVE = "#ce530c"
BLUE = "#0068c5"


def ego(xy, pose):
    x, y, yaw = pose
    dx, dy = xy[0]-x, xy[1]-y
    c, s = cos(radians(yaw)), sin(radians(yaw))
    return dx*s-dy*c, -dx*c-dy*s


@lru_cache(maxsize=16)
def font(px):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", px)
    except OSError:
        return ImageFont.load_default()


def _label_box(x, y, width, occupied, paths):
    # Try nearby positions first. Expand the search instead of dropping an ID.
    fallback = None
    for gap in (14, 26, 42, 62, 88, 120):
        for u, v in [(x+gap, y-13), (x-width-gap, y-13),
                     (x-width//2, y-25-gap), (x-width//2, y+gap),
                     (x+gap, y-25-gap), (x-width-gap, y-25-gap),
                     (x+gap, y+gap), (x-width-gap, y+gap)]:
            box = (u, v, u+width, v+25)
            if u < 3 or u+width > 685 or v < 5 or v+25 > 700:
                continue
            if any(u < c+2 and u+width > a-2 and v < h+2 and v+25 > b-2
                   for a,b,c,h in occupied):
                continue
            if not paths.crop(box).getbbox():
                return box
            if fallback is None:
                fallback = box
        if gap >= 42 and fallback:
            return fallback
    if fallback:
        return fallback
    # Nearest free slot on exceptionally crowded maps.
    for v in sorted(range(6, 675, 29), key=lambda t: abs(t+12-y)):
        for u in sorted(range(4, 686-width, 12), key=lambda t: abs(t+width//2-x)):
            if not any(u < c+2 and u+width > a-2 and v < h+2 and v+25 > b-2
                       for a,b,c,h in occupied):
                return u,v,u+width,v+25
    raise ValueError("Waypoint labels exceed the fixed map canvas")


def _draw_cards(im, d, data, visuals, width):
    cards = data["cards"]
    if not cards:
        d.text((856,380), "No previous view", MUTED, font=font(15), anchor="mm")
        return
    d.line((width, 24, width, 744), RULE, 2)
    height = [0, 344, 344, 234][len(cards)]
    gap = 14
    top = (768 - len(cards)*(height+gap) + gap)//2
    for j, card in enumerate(cards):
        y = top+j*(height+gap)
        x = width+16
        i = card["node"]
        edge = data["edges"][i]
        tag = "W"+str(data["nodes"][i]["waypoint"])
        role = card["role"]
        direction = edge.get("direction") if card["key"] == "direction" else "arrival"
        d.rounded_rectangle((x,y,1008,y+height), 16, fill="white", outline=RULE, width=2)
        d.rounded_rectangle((x+12,y+9,x+74,y+39), 8, fill=BADGES.get(role, MUTED))
        d.text((x+43,y+24), tag, "white", font=font(18), anchor="mm")
        d.text((x+84,y+24), role.title(), INK, font=font(15), anchor="lm")
        d.text((994,y+24), (direction or "").upper(), MUTED, font=font(13), anchor="rm")
        # Fit the stored caption without dropping the last word.
        goal = " ".join(edge.get("goal", "").split())
        for size in range(16, 9, -1):
            f = font(size)
            lines = [""]
            for word in goal.split():
                candidate = (lines[-1]+" "+word).strip()
                if d.textlength(candidate, font=f) <= 980-x:
                    lines[-1] = candidate
                else:
                    if lines[-1]:
                        lines.append("")
                    for ch in word:
                        if d.textlength(lines[-1]+ch, font=f) > 980-x:
                            lines.append("")
                        lines[-1] += ch
            if len(lines) <= 2:
                break
        caption = y+height-10-len(lines)*20
        img = visuals[i][card["key"]].convert("RGB")
        img.thumbnail((980-x, caption-y-54), Image.Resampling.LANCZOS)
        im.paste(img, ((x+1008-img.width)//2, (y+48+caption-6-img.height)//2))
        for row, line in enumerate(lines):
            d.text((x+14,caption+20*row), line, INK, font=f, anchor="lt")


def render(data, visuals):
    nodes = data["nodes"]
    pose = nodes[-1]["pose"]
    im = Image.new("RGB", (1024, 768), PAPER)
    d = ImageDraw.Draw(im)
    small, normal = font(14), font(16)

    def text(x, y, label, color=INK, face=normal):
        d.text((x, y), label, fill=color, font=face)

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

    cards = data["cards"]
    badges = {c["node"]: BADGES.get(c["role"], MUTED) for c in cards}
    chosen = set(badges)
    occupied = [(322,356,368,399)]
    paths = Image.new("L", (690,768))
    pen = ImageDraw.Draw(paths)
    for edge in data["edges"]:
        pen.line([coords[edge["node"]],coords[edge["end"]]], 255, 10)

    # Draw every measured vertex, even when several visits share a place.
    groups = {}
    for i, n in enumerate(nodes):
        groups.setdefault(n["place"], []).append(i)
        x,y = coords[i]
        r = 8 if n["active"] else 6
        color = ACTIVE if n["active"] else MUTED
        d.ellipse((x-r,y-r,x+r,y+r),fill=color if n["active"] else PAPER,
                  outline="white" if n["active"] else color,width=2)
        occupied.append((x-r,y-r,x+r,y+r))
    x,y = coords[data["start"]]
    d.ellipse((x-12,y-12,x+12,y+12),outline=ACTIVE,width=2)
    occupied.append((x-12,y-12,x+12,y+12))

    def priority(group):
        return (len(nodes)-1 not in group, chosen.isdisjoint(group),
                data["start"] not in group, -group[-1])

    for group in sorted(groups.values(), key=priority):
        # Nearby visits share a label. Keep all IDs, including older card IDs.
        x,y = coords[group[-1]]
        color = ACTIVE if any(nodes[i]["active"] for i in group) else MUTED
        for offset in range(0,len(group),5):
            name = "/".join(label(i) for i in group[offset:offset+5])
            width = round(d.textlength(name, font=normal))+12
            box = _label_box(x,y,width,occupied,paths)
            occupied.append(box)
            # Only highlight the chunk containing the card's waypoint ID.
            badge = next((badges[i] for i in group[offset:offset+5] if i in badges), None)
            d.rounded_rectangle(box, 7, fill=badge or "white", outline=badge or RULE)
            d.text(((box[0]+box[2])//2, box[1]+12), name, fill="white" if badge else color,
                   font=normal, anchor="mm")

    d.polygon([(345,359),(330,395),(345,389),(360,395)],fill=BLUE,outline="white")
    metres = next((x for x in (1,2,5,10,20,50) if x*scale >= 45),50)
    end = 510 + round(metres*scale)
    d.line([(510,726),(510,733),(end,733),(end,726)], fill=INK, width=3)
    text(end+10,722,f"{metres} m",MUTED,small)
    _draw_cards(im, d, data, visuals, 690)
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
