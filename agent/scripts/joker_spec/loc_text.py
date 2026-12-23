"""Fill the #1#, #2#, ... placeholders of the game texts with the values the game shows in the collection.

The game builds each text's vars in a `loc_vars = {...}` (or `loc_args = {...}`) line keyed on the center's name
(card.lua for jokers, functions/common_events.lua for consumables, vouchers, card mods and packs, tag.lua, back.lua).
Those Lua expressions are evaluated here against the center's game.lua config, with a new run's state: probabilities
normal = 1, counters 0, hand levels 1. A var that cannot be evaluated keeps its #n# placeholder.

    filled = fill_texts(specs)     # {key: text}
"""
import math
import re
from pathlib import Path

DUMP = Path(__file__).resolve().parents[4] / ("backups/balatro_profiles_20261204-080655/steam_AppData_Roaming_Balatro/"
                                              "Mods/lovely/dump")
FILES = {"joker": ["card.lua"], "tag": ["tag.lua"], "deck": ["back.lua"]}
DEFAULT_FILES = ["functions/common_events.lua", "card.lua", "tag.lua", "back.lua", "blind.lua"]


class NS:
    """Attribute access over a dict; a missing attribute is None (Lua nil)."""

    def __init__(self, d):
        self.__dict__["_d"] = d

    def __getattr__(self, k):
        v = self._d.get(k)
        return NS(v) if isinstance(v, dict) else v

    def __getitem__(self, k):
        return getattr(self, k)


class Game(NS):
    """G.GAME of a new run: unknown counters are 0."""

    def __getattr__(self, k):
        v = self._d.get(k, 0)
        return NS(v) if isinstance(v, dict) else v


def _split_top(s, sep=","):
    out, depth, cur, q = [], 0, "", None
    for ch in s:
        if q:
            cur += ch
            q = None if ch == q else q
            continue
        if ch in "'\"":
            q = ch
        depth += ch in "({["
        depth -= ch in ")}]"
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return out


def _balanced(s, i):
    """s[i] == '{': the text up to its matching '}' (inclusive)."""
    depth = 0
    for k in range(i, len(s)):
        depth += s[k] == "{"
        depth -= s[k] == "}"
        if depth == 0:
            return s[i:k + 1]
    return None


def lua_table(s):
    """A Lua table literal -> dict (keyed fields) with positional items under 1, 2, ...; values that are not
    numbers, strings, booleans or tables become None."""
    out, pos = {}, 1
    for item in _split_top(s.strip()[1:-1]):
        m = re.match(r"\s*(\w+)\s*=\s*(.*)$", item, re.S)
        k, v = (m.group(1), m.group(2)) if m and not item.strip().startswith(("'", '"')) else (pos, item)
        if k == pos:
            pos += 1
        out[k] = _lua_value(v.strip())
    return out


def _lua_value(v):
    if v.startswith("{"):
        return lua_table(v)
    if v in ("true", "false"):
        return v == "true"
    if re.fullmatch(r"'[^']*'|\"[^\"]*\"", v):
        return v[1:-1]
    if re.fullmatch(r"[-\d.\s/*+()]+", v):
        try:
            return eval(v, {"__builtins__": {}})
        except Exception:
            return None
    return None


def game_centers(game_lua):
    """{key: {"name", "config", "vars", "set"}} of every game.lua table entry with a name."""
    out = {}
    for ln in Path(game_lua).read_text(errors="replace").splitlines():
        m = re.match(r"\s*(\w+)\s*=\s*(\{.*\}),?\s*$", ln)
        if not m or "name = " not in ln:
            continue
        body = _balanced(m.group(2), 0)
        if not body:
            continue
        t = lua_table(body)
        if isinstance(t.get("name"), str):
            out.setdefault(m.group(1), {"name": t["name"], "config": t.get("config") or {}, "vars": t.get("vars"),
                                        "set": t.get("set"), "effect": t.get("effect")})
    return out


def loc_blocks(path):
    """{name: (vars expression text, preamble text)} of every `loc_vars = {` / `loc_args = {` keyed on a name test."""
    text = Path(path).read_text(errors="replace")
    out = {}
    for m in re.finditer(r"\b(loc_vars|loc_args)\s*=\s*(?:\w+\s+or\s+)?\{", text):
        expr = _balanced(text, m.end() - 1)
        start = max(text.rfind("\n        if ", 0, m.start()), text.rfind("elseif ", 0, m.start()),
                    text.rfind(" if ", 0, m.start()))
        head = text[start:m.start()]
        names = re.findall(r"(?:name|name_to_check|effect)\s*==\s*['\"]([^'\"]+)['\"]", head)
        for n in names:
            out[n] = (expr, head)          # the description block comes after the unlock-text block
    return out


def _env(cfg, key_names):
    ability = {"mult": 0, "x_mult": 1, "h_size": 0, "d_size": 0, "t_mult": 0, "t_chips": 0, "h_mult": 0,
               "h_x_mult": 0, "p_dollars": 0, "h_dollars": 0, "extra_value": 0, "bonus": 0, "perma_bonus": 0}
    ability.update(cfg)
    if "Xmult" in cfg:
        ability["x_mult"] = cfg["Xmult"]
    ability.update({k: v for k, v in cfg.items() if k not in ability})
    hands = NS({})

    def localize(*a, **kw):
        if a and isinstance(a[0], dict):
            return key_names.get(a[0].get("key"))
        if a and isinstance(a[0], str):
            return a[0]
        return None

    def prob_vars(card, num, den, *_):
        return num, den

    smods = NS({"get_probability_vars": prob_vars, "signed": lambda x: x, "signed_dollars": lambda x: x})
    return {"A": NS(ability), "C": NS(cfg), "G": NS({"GAME": Game({"probabilities": {"normal": 1}, "hands": hands, "starting_deck_size": 52})}),
            "math": NS({"max": max, "min": min, "floor": math.floor, "ceil": math.ceil}), "localize": localize,
            "SMODS": smods, "None": None, "card": None, "self": None, "tostring": str, "__builtins__": {}}


def _py(expr):
    e = expr
    e = re.sub(r"localize\s*\{(.*?)\}", lambda m: "localize(" + _lua_kw(m.group(1)) + ")", e)
    for a, b in (("self.ability.", "A."), ("card.ability.", "A."), ("self.config.", "C."), ("_c.config.", "C."),
                 ("effect_config.", "C."), ("cfg.", "C."), ("~=", "!="), ("nil", "None")):
        e = e.replace(a, b)
    e = re.sub(r"(['\"][^'\"]*['\"])\s*\.\.\s*[\w.\[\]]+", r"\1", e)   # Lua string concat: only seeds use it
    return e


def _lua_kw(s):
    return "{" + ",".join(f"'{k}':{v}" for k, v in re.findall(r"(\w+)\s*=\s*('[^']*'|\"[^\"]*\"|[\w.]+)", s)) + "}"


def _eval(expr, env):
    try:
        v = eval(_py(expr), env)
    except Exception:
        return None
    return None if isinstance(v, (NS, dict)) else v


def _fmt(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else f"{v:g}"
    return str(v)


def vars_for(fam, key, name, center, blocks, key_names, planet=None):
    """The list of display values (str or None) of one entity."""
    if fam == "planet" and planet:
        return [_fmt(1), planet.get("hand"), _fmt(planet.get("level_mult")), _fmt(planet.get("level_chips"))]
    cfg = (center or {}).get("config") or {}
    if fam == "boss":
        v = (center or {}).get("vars") or {}
        return [_fmt(v.get(i)) for i in range(1, 6)]
    effect = (center or {}).get("effect")
    for f in FILES.get(fam, []) + DEFAULT_FILES:
        b = blocks.get(f, {}).get(name) or (effect and blocks.get(f, {}).get(effect))
        if b:
            expr, head = b
            env = _env(cfg, key_names)
            for lhs, rhs in re.findall(r"local\s+([\w\s,]+?)\s*=\s*(SMODS\.get_probability_vars\([^)]*\))", head):
                vals = _eval(rhs, env) or ()
                for n, x in zip([x.strip() for x in lhs.split(",")], vals):
                    env[n] = _eval(x, env) if isinstance(x, str) else x
            items = [x for x in _split_top(expr.strip()[1:-1]) if not re.match(r"\s*\w+\s*=", x)]
            out = []
            for it in items:
                v = _eval(it, env)
                out += [_fmt(x) for x in v] if isinstance(v, tuple) else [_fmt(v)]
            return out
    nums = [v for v in cfg.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return [_fmt(nums[0])] if len(nums) == 1 else []      # editions: the one config number


def fill_texts(specs, dump=DUMP):
    """{key: text with the placeholders filled} for every entry of `specs` ({family: {key: entry}})."""
    if not (dump / "game.lua").exists():
        return {}
    centers = game_centers(dump / "game.lua")
    blocks = {f: loc_blocks(dump / f) for f in set(DEFAULT_FILES) if (dump / f).exists()}
    key_names = {k: e.get("name", k) for es in specs.values() for k, e in es.items()}
    out = {}
    for fam, es in specs.items():
        for k, e in es.items():
            t = e.get("text") or ""
            if "#" not in t:
                continue
            c = centers.get(k)
            name = (c or {}).get("name") or e.get("name", k)
            planet = None
            if fam == "planet":
                hand = next((v for cl in e.get("clauses", []) for v in cl["cond_value"] if isinstance(v, str)), None)
                planet = {"hand": hand, "level_mult": e.get("level_mult"), "level_chips": e.get("level_chips")}
            vals = vars_for(fam, k, name, c, blocks, key_names, planet)
            out[k] = re.sub(r"#(\d+)#", lambda m: (vals[int(m[1]) - 1] if int(m[1]) <= len(vals)
                                                    and vals[int(m[1]) - 1] is not None else m[0]), t)
    return out
