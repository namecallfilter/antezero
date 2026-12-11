"""Readers for the facts the joker spec takes automatically: the sim's Rust sources (sim/src) and, optionally, the
real game's center table (game.lua) and English locale (en-us.lua).

The Rust readers parse rustfmt-formatted `match` arms of specific functions (order_role, card_possible, hand_joker,
PASSIVE, stored, JOKER_DEFS). They fail loudly if a function they expect is missing, so a refactor of those
functions shows up as an error in `gen_spec.py --check` instead of silently dropping facts."""
import re
from pathlib import Path

SIM = Path(__file__).resolve().parents[3] / "sim" / "src"


def _camel_to_variants(text):
    return re.findall(r"J::([A-Za-z0-9]+)", text)


def _fn_body(path, header):
    """The text of the item starting at the first line that contains `header`, up to its closing brace at column 0."""
    lines = (SIM / path).read_text().splitlines()
    for i, ln in enumerate(lines):
        if header in ln:
            out = []
            for ln2 in lines[i:]:
                out.append(ln2)
                if ln2.startswith("}") or ln2.startswith("];"):
                    return "\n".join(out)
            break
    raise SystemExit(f"sources: {header!r} not found in {path}")


def _arms(body):
    """(variants, rhs) of each `J::A | J::B => rhs` arm of a match body (rhs up to the next arm)."""
    # Split at arm starts: a line whose stripped text starts with "J::" or "| J::" begins / continues a pattern.
    arms, pat, rhs, in_pat = [], [], [], False
    for ln in body.splitlines():
        s = ln.strip()
        if s.startswith("J::") or s.startswith("| J::"):
            if rhs and not in_pat:
                arms.append((pat, "\n".join(rhs)))
                pat, rhs = [], []
            in_pat = True
            if "=>" in s:
                left, right = s.split("=>", 1)
                pat += _camel_to_variants(left)
                rhs.append(right)
                in_pat = False
            else:
                pat += _camel_to_variants(s)
        elif in_pat and "=>" in s:
            left, right = s.split("=>", 1)
            pat += _camel_to_variants(left)
            rhs.append(right)
            in_pat = False
        elif pat:
            rhs.append(s)
    if pat:
        arms.append((pat, "\n".join(rhs)))
    return arms


def joker_variants():
    """[(variant, discriminant)] of `enum Joker` (sim/src/data_gen.rs), in discriminant order."""
    body = _fn_body("data_gen.rs", "pub enum Joker {")
    return [(m.group(1), int(m.group(2))) for m in re.finditer(r"^\s*([A-Za-z0-9]+) = (\d+),", body, re.M)]


def joker_defs():
    """{key: {variant, name, rarity, cost, perishable_compat, eternal_compat, enhancement_gate}} from JOKER_DEFS, which
    is in enum order (checked against the enum)."""
    body = _fn_body("data_gen.rs", "pub const JOKER_DEFS")
    defs = re.findall(r"JokerDef \{(.*?)\n\t\},", body, re.S)
    variants = joker_variants()
    if len(defs) != len(variants):
        raise SystemExit(f"sources: {len(defs)} JokerDefs vs {len(variants)} Joker variants")
    out = {}
    for (var, disc), d in zip(variants, defs):
        g = lambda k: re.search(rf"{k}: (.*?),\n", d + "\n").group(1)
        key = g("key").strip('"')
        out[key] = {"variant": var, "discriminant": disc, "name": g("name").strip('"'),
                    "rarity": g("rarity").split("::")[-1].lower(), "cost": int(g("cost")),
                    "perishable_compat": g("perishable_compat") == "true",
                    "eternal_compat": g("eternal_compat") == "true",
                    "enhancement_gate": None if g("enhancement_gate") == "None"
                    else re.search(r"Enhancement::(\w+)", g("enhancement_gate")).group(1).lower()}
    return out


def order_roles():
    """{variant: {"pass": played|held|main|None, "op": add|mul|None, "special", "money", "at_blind"}}."""
    body = _fn_body("joker/order_role.rs", "pub(crate) const fn order_role")
    out = {}
    for pat, rhs in _arms(body):
        role = {"pass": None, "op": None, "special": None, "money": None, "at_blind": None}
        m = re.search(r"OrderRole::mult\((\w+), (\w+)\)", rhs)
        if m:
            role["pass"], role["op"] = m.group(1).lower(), m.group(2).lower()
        for field, rx in (("special", r"Special::(\w+)"), ("money", r"Money::(\w+)"), ("at_blind", r"BlindAct::(\w+)")):
            mm = re.search(rx, rhs)
            if mm:
                role[field] = mm.group(1)
        for v in pat:
            out[v] = role
    return out


def passive():
    body = _fn_body("joker/trigger.rs", "pub const PASSIVE")
    return set(re.findall(r"Joker::(\w+)", body))


def stored():
    """{variant: ability field} of trigger.rs `stored` (the jokers that keep a scaling value)."""
    body = _fn_body("joker/trigger.rs", "pub fn stored(")
    out = {}
    for pat, rhs in _arms(body):
        m = re.search(r"ab\.(\w+)", rhs)
        if m:
            for v in pat:
                out[v] = m.group(1)
    return out


def hand_jokers():
    """{variant: (hand, pays_itself)} of joker_filter/play.rs `hand_joker`."""
    body = _fn_body("balatro/joker_filter/play.rs", "pub(super) fn hand_joker")
    out = {}
    for pat, rhs in _arms(body):
        m = re.search(r"\(H::(\w+), (true|false)\)", rhs)
        if m:
            for v in pat:
                out[v] = (m.group(1), m.group(2) == "true")
    return out


_SUITS = ["Spades", "Hearts", "Clubs", "Diamonds"]   # Suit::ALL order (data/primitives.rs)


def card_conditions():
    """{variant: (cond_kind, cond_value)} of joker_filter/possible.rs `card_possible`: the per-card condition of the
    jokers that act on a played card."""
    body = _fn_body("balatro/joker_filter/possible.rs", "fn card_possible(")
    out = {}
    for pat, rhs in _arms(body):
        r = rhs.strip().rstrip(",")
        if r.startswith("masks.suit["):
            kv = ("card_suit", [_SUITS[int(r[len("masks.suit["):-1])]])
        elif "masks.face" in r and "gold" not in r:
            kv = ("card_rankclass", ["face"])
        elif r.startswith("masks.ancient"):
            kv = ("card_suit", ["live:ancient_suit"])
        elif r.startswith("masks.idol"):
            kv = ("card_rank_suit", ["live:idol_card"])
        elif "masks.lucky" in r:
            kv = ("card_enhancement", ["lucky"])
        elif "masks.gold" in r:
            kv = ("card_enhancement", ["gold"])
        elif "rank(" in r:
            ranks = [int(x) for x in re.findall(r"rank\((\d+)\)", r)]
            kv = ("card_rank", [_RANK_NAME[x] for x in ranks])
        else:
            continue
        for v in pat:
            if v not in out:   # (the first arm wins: Ticket's `if midas` arm is a special case)
                out[v] = kv
    return out


_RANK_NAME = {2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "10", 11: "J", 12: "Q", 13: "K",
              14: "A"}


def game_centers(game_lua):
    """{key: {"config": lua text, "blueprint_compat": bool, "rarity": int, "cost": int}} of the jokers in game.lua's
    P_CENTERS (None if the file is missing)."""
    p = Path(game_lua)
    if not p.exists():
        return None
    out = {}
    for ln in p.read_text(errors="replace").splitlines():
        m = re.match(r"\s*(j_\w+)=\s*\{(.*)\},?\s*$", ln)
        if not m or "set = " not in ln:
            continue
        rest = m.group(2)
        c = rest.find("config = {")
        cfg = None
        if c >= 0:
            i, depth = c + len("config = "), 0
            for k in range(i, len(rest)):
                depth += rest[k] == "{"
                depth -= rest[k] == "}"
                if depth == 0:
                    cfg = rest[i:k + 1]
                    break
        g = lambda k: (re.search(rf"\b{k} = (\w+)", rest) or [None, None])[1]
        out[m.group(1)] = {"config": cfg, "blueprint_compat": g("blueprint_compat") == "true",
                           "rarity": int(g("rarity")), "cost": int(g("cost"))}
    return out


def config_numbers(cfg):
    """{name: number} of a game.lua config text (nested tables flattened, names by their innermost key)."""
    if not cfg:
        return {}
    return {k: float(v) for k, v in re.findall(r"(\w+)\s*=\s*(-?[\d.]+)", cfg)}


def locale(en_us_lua):
    """{key: description lines} of the jokers in en-us.lua's descriptions.Joker (None if missing)."""
    p = Path(en_us_lua)
    if not p.exists():
        return None
    txt = p.read_text(errors="replace")
    out = {}
    for m in re.finditer(r"\n\s*(j_\w+)=\{\s*\n\s*name=\"([^\"]*)\",\s*\n\s*text=\{(.*?)\n\s*\},", txt, re.S):
        lines = re.findall(r"\"((?:[^\"\\]|\\.)*)\"", m.group(3))
        clean = [re.sub(r"\{[^}]*\}", "", s) for s in lines]
        out.setdefault(m.group(1), {"name": m.group(2), "text": " ".join(clean)})
    return out


def _defs_block(name):
    body = _fn_body("data_gen.rs", f"pub const {name}")
    return re.findall(r"Def \{(.*?)\n\t\},", body, re.S)


def _field(d, k):
    return re.search(rf"{k}: (.*?),\n", d + "\n").group(1)


def consumable_defs(name):
    """[{key, name, cost, max_highlighted, min_highlighted, index}] of TAROT_DEFS / PLANET_DEFS / SPECTRAL_DEFS, in
    enum order (the index is the `inject_cons` card number)."""
    out = []
    for i, d in enumerate(_defs_block(name)):
        opt = lambda k: None if _field(d, k) == "None" else int(re.search(r"Some\((\d+)\)", _field(d, k)).group(1))
        out.append({"key": _field(d, "key").strip('"'), "name": _field(d, "name").strip('"'),
                    "cost": int(_field(d, "cost")), "max_highlighted": opt("max_highlighted"),
                    "min_highlighted": opt("min_highlighted"), "index": i})
    return out


def voucher_defs():
    """[{key, name, cost, requires (key or None), extra, index}] of VOUCHER_DEFS, in enum order."""
    body = _fn_body("data_gen.rs", "pub enum Voucher {")
    variants = re.findall(r"^\s*([A-Za-z0-9]+) = \d+,", body, re.M)
    defs = _defs_block("VOUCHER_DEFS")
    keys = [_field(d, "key").strip('"') for d in defs]
    var_key = dict(zip(variants, keys))
    out = []
    for i, d in enumerate(defs):
        req = re.search(r"Voucher::(\w+)", _field(d, "requires"))
        out.append({"key": keys[i], "name": _field(d, "name").strip('"'), "cost": int(_field(d, "cost")),
                    "requires": var_key[req.group(1)] if req else None, "extra": float(_field(d, "extra")),
                    "index": i})
    return out


def game_hand_levels(game_lua):
    """{hand name: (l_chips, l_mult)} of game.lua's G.GAME.hands."""
    p = Path(game_lua)
    if not p.exists():
        return None
    return {m.group(1): (int(m.group(3)), int(m.group(2)))
            for m in re.finditer(r'\["([A-Za-z ]+)"\] = .*?l_mult = (\d+), l_chips = (\d+)', p.read_text())}


def game_any_centers(game_lua, prefix):
    """{key: {"config", "cost", "requires"}} of game.lua centers whose key starts with `prefix` (c_, v_, m_, e_)."""
    p = Path(game_lua)
    if not p.exists():
        return None
    out = {}
    for ln in p.read_text(errors="replace").splitlines():
        m = re.match(rf"\s*({prefix}\w+)\s*=\s*\{{(.*)\}},?\s*$", ln)
        if not m or "set = " not in ln:
            continue
        rest = m.group(2)
        c = rest.find("config = {")
        cfg = None
        if c >= 0:
            i, depth = c + len("config = "), 0
            for k in range(i, len(rest)):
                depth += rest[k] == "{"
                depth -= rest[k] == "}"
                if depth == 0:
                    cfg = rest[i:k + 1]
                    break
        req = re.search(r"requires = \{'(\w+)'\}", rest)
        cost = re.search(r"\bcost = (\d+)", rest)
        out[m.group(1)] = {"config": cfg, "cost": int(cost.group(1)) if cost else None,
                           "requires": req.group(1) if req else None}
    return out


def config_strings(cfg):
    """{name: string} of the quoted values of a game.lua config text."""
    return dict(re.findall(r"(\w+) = '(\w[\w ]*)'", cfg or ""))


def locale_any(en_us_lua, prefix):
    """{key: {name, text}} of every locale description whose key starts with `prefix`."""
    p = Path(en_us_lua)
    if not p.exists():
        return None
    txt = p.read_text(errors="replace")
    out = {}
    for m in re.finditer(rf"\n\s*({prefix}\w+)=\{{\s*\n\s*name=\"([^\"]*)\",\s*\n\s*text=\{{(.*?)\n\s*\}},", txt, re.S):
        lines = re.findall(r"\"((?:[^\"\\]|\\.)*)\"", m.group(3))
        out.setdefault(m.group(1), {"name": m.group(2), "text": " ".join(re.sub(r"\{[^}]*\}", "", s)
                                                                       for s in lines)})
    return out


def blind_defs():
    out = []
    for d in _defs_block("BLIND_DEFS"):
        b = _field(d, "boss")
        m = re.search(r"min_ante: (\d+)", b)
        out.append({"key": _field(d, "key").strip('"'), "name": _field(d, "name").strip('"'),
                    "dollars": int(_field(d, "dollars")), "mult": float(_field(d, "mult")),
                    "boss": None if b == "None" else ("showdown" if "Showdown" in b else "regular"),
                    "min_ante": int(m.group(1)) if m else None})
    return out


def tag_defs():
    out = []
    for d in _defs_block("TAG_DEFS"):
        m = re.search(r"Some\((-?\d+)\)", _field(d, "min_ante"))
        out.append({"key": _field(d, "key").strip('"'), "name": _field(d, "name").strip('"'),
                    "min_ante": int(m.group(1)) if m else None})
    return out


def booster_defs():
    return [{"key": _field(d, "key").strip('"'), "name": _field(d, "name").strip('"'),
             "pack_kind": _field(d, "kind").split("::")[-1].lower(), "cost": int(_field(d, "cost")),
             "weight": float(_field(d, "weight")), "extra": int(_field(d, "extra")), "choose": int(_field(d, "choose"))}
            for d in _defs_block("BOOSTER_DEFS")]


def back_defs():
    return [{"key": _field(d, "key").strip('"'), "name": _field(d, "name").strip('"')} for d in _defs_block("BACK_DEFS")]


def game_lines(game_lua, prefix):
    """{key: raw line} of game.lua table entries whose key starts with `prefix` (bl_, tag_, b_, stake_)."""
    p = Path(game_lua)
    if not p.exists():
        return None
    out = {}
    for ln in p.read_text(errors="replace").splitlines():
        m = re.match(rf"\s*({prefix}\w+)\s*=\s*\{{(.*)", ln)
        if m and m.group(1) not in out:
            out[m.group(1)] = m.group(2)
    return out
