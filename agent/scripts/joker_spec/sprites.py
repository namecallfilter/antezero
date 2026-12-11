"""Pack the game's sprite for every spec entity into one sheet + JSON offsets, for the spec page's table and graph.

    python3 sprites.py --out DIR [--game ~/claude_playground/balatro-game/game]
        -> DIR/sprites.png, DIR/sprites.json  {"w": sheet_w, "h": sheet_h, "s": {key: [x, y, w, h]}}

Positions come from game.lua (P_CENTERS / P_TAGS / P_BLINDS / P_CARDS / P_STAKES `pos`, plus `soul_pos` overlays for
the legendaries, Hologram and The Soul) and the atlas table (Jokers.png, Tarots.png, Vouchers.png, boosters.png,
Enhancers.png, 8BitDeck.png, tags.png, BlindChips.png frame 0, chips.png). Playing cards and seals are drawn on the
base card, as the game does; editions are the plain Joker tinted per edition (the game uses shaders). Native 1x pixels,
no resampling. The art is Balatro's (LocalThunk / Playstack): the output is for private research use, not for release,
so it is regenerated from a local game install rather than committed.
"""
import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageChops, ImageOps

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "sim" / "data"
GAME = Path.home() / "claude_playground" / "balatro-game" / "game"
FAMILIES = ("joker", "card_mod", "card", "tarot", "spectral", "planet", "voucher", "boss", "tag", "booster", "deck",
            "stake")
CARD = (71, 95)
ATLAS = {  # game.lua asset_atli: name -> (file, cell size)
    "Joker": ("Jokers.png", CARD), "Tarot": ("Tarots.png", CARD), "Voucher": ("Vouchers.png", CARD),
    "Booster": ("boosters.png", CARD), "centers": ("Enhancers.png", CARD), "cards": ("8BitDeck.png", CARD),
    "tags": ("tags.png", (34, 34)), "blind_chips": ("BlindChips.png", (34, 34)), "chips": ("chips.png", (29, 29)),
}
SET_ATLAS = {"Joker": "Joker", "Tarot": "Tarot", "Planet": "Tarot", "Spectral": "Tarot", "Voucher": "Voucher",
             "Booster": "Booster", "Back": "centers", "Enhanced": "centers", "Default": "centers", "Tag": "tags",
             "Stake": "chips", "Blind": "blind_chips"}
SEAL_POS = {"s_gold": (2, 0), "s_purple": (4, 4), "s_red": (5, 4), "s_blue": (6, 4)}      # game.lua shared_seals
EDITION_TINT = {"e_foil": (90, 150, 255), "e_holo": (255, 90, 110), "e_negative": None, "e_polychrome": "rainbow"}
RANK_KEY = {"10": "T"}   # game.lua P_CARDS keys: H_2 .. H_9, H_T, H_J, H_Q, H_K, H_A
ENTRY = re.compile(r"^\s*([A-Za-z_][\w]*)\s*=\s*\{(.*)\}\s*,?\s*$")
POS = r"%s\s*=\s*\{\s*x\s*=\s*(\d+)\s*,\s*y\s*=\s*(\d+)\s*\}"


def game_entries(game):
    """key -> {pos, soul_pos, set, atlas} for every one-line table entry in game.lua that has a pos."""
    out = {}
    for line in (game / "game.lua").read_text(encoding="utf-8", errors="replace").splitlines():
        m = ENTRY.match(line)
        if not m:
            continue
        body = m.group(2)
        p = re.search(r"(?<!soul_)" + POS % "pos", body)
        if not p:
            continue
        sp = re.search(POS % "soul_pos", body)
        st = re.search(r"set\s*=\s*['\"](\w+)['\"]", body)
        at = re.search(r"atlas\s*=\s*['\"](\w+)['\"]", body)
        out.setdefault(m.group(1), {"pos": (int(p[1]), int(p[2])), "soul_pos": (int(sp[1]), int(sp[2])) if sp else None,
                                    "set": st[1] if st else None, "atlas": at[1] if at else None})
    return out


class Atlases:
    def __init__(self, game):
        self.dir = game / "resources" / "textures" / "1x"
        self.img = {}

    def cell(self, atlas, pos):
        f, (w, h) = ATLAS[atlas]
        if f not in self.img:
            self.img[f] = Image.open(self.dir / f).convert("RGBA")
        x, y = pos
        return self.img[f].crop((x * w, y * h, (x + 1) * w, (y + 1) * h))


def tint(im, spec):
    rgb, a = im.convert("RGB"), im.getchannel("A")
    if spec is None:                                  # negative: inverted colours
        out = ImageOps.invert(rgb)
    elif spec == "rainbow":
        grad = Image.linear_gradient("L").resize(im.size).rotate(45, expand=False)
        hue = Image.merge("HSV", (grad, Image.new("L", im.size, 170), Image.new("L", im.size, 255))).convert("RGB")
        out = ImageChops.blend(rgb, ImageChops.multiply(rgb, hue), 0.6)
    else:
        out = ImageChops.blend(rgb, ImageChops.multiply(rgb, Image.new("RGB", im.size, spec)), 0.55)
    out = out.convert("RGBA")
    out.putalpha(a)
    return out


def sprite(key, fam, e, G, A):
    """The entity's image, or None when the game has no sprite for it."""
    base = lambda: A.cell("centers", G["c_base"]["pos"])
    if fam == "card":
        g = G.get(f"{e['suit'][0]}_{RANK_KEY.get(e['rank'], e['rank'])}")
        if not g:
            return None
        im = base()
        im.alpha_composite(A.cell("cards", g["pos"]))
        return im
    if fam == "card_mod" and key.startswith("s_"):
        im = base()
        if key in SEAL_POS:
            im.alpha_composite(A.cell("centers", SEAL_POS[key]))
        return im
    if fam == "card_mod" and key.startswith("e_"):
        im = A.cell("Joker", G["j_joker"]["pos"])
        return tint(im, EDITION_TINT[key]) if key in EDITION_TINT else im
    g = G.get("c_base" if key == "m_base" else key)
    if not g:
        return None
    if fam == "boss":
        return A.cell("blind_chips", (0, g["pos"][1]))
    atlas = g["atlas"] if g["atlas"] in ATLAS else SET_ATLAS.get(g["set"] or "", None)
    if fam == "tag":
        atlas = "tags"
    elif fam == "stake":
        atlas = "chips"
    if atlas is None:
        return None
    im = A.cell(atlas, g["pos"])
    if key == "c_soul":
        im.alpha_composite(A.cell("centers", G["soul"]["pos"]))
    elif g["soul_pos"]:
        im.alpha_composite(A.cell(atlas, g["soul_pos"]))
    return im


def build(game, out):
    G = game_entries(game)
    A = Atlases(game)
    ims, missing = {}, []
    for f in FAMILIES:
        for k, e in json.loads((DATA / f"{f}_spec.json").read_text())["entries"].items():
            im = sprite(k, f, e, G, A)
            (ims.__setitem__(k, im) if im is not None else missing.append(k))
    cols = 24
    cw, ch = CARD
    sheet = Image.new("RGBA", (cols * cw, -(-len(ims) // cols) * ch), (0, 0, 0, 0))
    offs = {}
    for i, (k, im) in enumerate(ims.items()):
        x, y = (i % cols) * cw, (i // cols) * ch
        sheet.alpha_composite(im, (x, y))
        offs[k] = [x, y, im.width, im.height]
    out.mkdir(parents=True, exist_ok=True)
    sheet.save(out / "sprites.png", optimize=True)
    (out / "sprites.json").write_text(json.dumps({"w": sheet.width, "h": sheet.height, "s": offs},
                                                 separators=(",", ":")))
    return len(ims), missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--game", type=Path, default=GAME, help="the game's unpacked source (has game.lua, resources/)")
    a = ap.parse_args()
    n, missing = build(a.game, a.out)
    print(f"sprites: {n} entities -> {a.out / 'sprites.png'}; no sprite: {', '.join(missing) or 'none'}")


if __name__ == "__main__":
    main()
