"""How many structures a neutral formula permits, by enumeration (level 2c).

Level 2c = "structure follows from the formula": the formula permits a single structure, shown by enumeration, on a
pair already at 4a. Never by judgement: a formula whose enumeration gives two or more structures stays at its
level, whatever chemistry one of them would win on (that is level 3 at best). This module is the enumeration.

The rules (a closed list, versioned by ENUM_RULES; every structure that passes them counts):

1. Closed-shell neutral molecules, no charges: each atom's bond orders sum to one of its valences (VALENCE). H and F
   are monovalent end atoms; every other atom is a node of the molecular graph. Bond orders 1-3 between nodes.
2. The molecule is connected.
3. A halogen node (Cl, Br, I) above valence 1 (a hypervalent halogen: iodic, chloric acid ...) bonds only O and F.
   N, P and S take their higher valences with any neighbours (nitro and sulfonyl groups, phosphates): an
   enumeration that over-counts can only withhold 2c, never grant it.
4. No O-O bond (peroxides), unless the formula permits no structure without one (H2O2): then the peroxide
   structures are counted. A peroxide isomer next to a peroxide-free structure is NOT counted (this rule is what
   makes the plain examples, H2SO4 and HIO3, single: HOOS(O)OH is a valence-correct isomer of H2SO4).
5. Structures are counted up to graph isomorphism (atoms of one element are interchangeable); stereoisomers and
   conformers are one structure.

A formula with more than MAX_NODES nodes, an element outside VALENCE, a labelled atom other than 15N, or more than
MAX_COUNT structures is reported as such and never makes 2c. Pure Python, no chemistry toolkit.
"""
from __future__ import annotations

import functools
import itertools

__version__ = "0.1.0"
ENUM_RULES = "enum-rules 1 (valences, connected, hypervalent halogen on O/F only, no O-O unless none without)"

VALENCE = {"C": (4,), "N": (3, 5), "O": (2,), "S": (2, 4, 6), "P": (3, 5), "Si": (4,), "B": (3,),
           "Cl": (1, 3, 5, 7), "Br": (1, 3, 5, 7), "I": (1, 3, 5, 7), "H": (1,), "F": (1,)}
END_ATOMS = ("H", "F")
HALOGENS = frozenset({"Cl", "Br", "I"})
MAX_NODES = 6
MAX_COUNT = 50
#: isotope labels read as their element (a 15N label changes no structure)
LABELS = {"^N": "N"}


def _counts(formula) -> dict | None:
    from peaky.assignment.levels.routes import fcounts
    c = fcounts(formula) if isinstance(formula, str) else None
    if not c:
        return None
    out: dict = {}
    for el, n in dict(c).items():
        el = LABELS.get(el, el)
        if n:
            out[el] = out.get(el, 0) + int(n)
    return out


def _canon(elements: list, bonds: dict, att: list) -> tuple:
    """A canonical key of a structure: the smallest (per-node element and end atoms, bond list) over the
    permutations of interchangeable nodes."""
    n = len(elements)
    groups: dict = {}
    for i in range(n):
        groups.setdefault((elements[i], att[i]), []).append(i)
    keys = sorted(groups)
    best = None
    for perms in itertools.product(*[itertools.permutations(groups[k]) for k in keys]):
        order = [i for p in perms for i in p]
        pos = {old: new for new, old in enumerate(order)}
        b = tuple(sorted((min(pos[i], pos[j]), max(pos[i], pos[j]), o) for (i, j), o in bonds.items()))
        key = (tuple((elements[i], att[i]) for i in order), b)
        if best is None or key < best:
            best = key
    return best


def _connected(n: int, bonds: dict) -> bool:
    if n <= 1:
        return True
    adj = {i: set() for i in range(n)}
    for (i, j) in bonds:
        adj[i].add(j)
        adj[j].add(i)
    seen, todo = {0}, [0]
    while todo:
        x = todo.pop()
        for y in adj[x] - seen:
            seen.add(y)
            todo.append(y)
    return len(seen) == n


def _structures(c: dict, allow_peroxide: bool, cap: int) -> set:
    nodes = sorted([el for el, k in c.items() if el not in END_ATOMS for _ in range(k)])
    nH, nF = c.get("H", 0), c.get("F", 0)
    n = len(nodes)
    found: set = set()
    if n == 0:
        # end atoms only: one bond between two of them (H2, HF, F2)
        return {("end", nH, nF)} if nH + nF == 2 else set()
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    for vals in itertools.product(*[VALENCE[el] for el in nodes]):
        if sum(vals) % 2 != (nH + nF) % 2:
            continue
        cap_left = list(vals)
        bonds: dict = {}

        def place_ends(bonds=bonds):
            rest = cap_left
            if sum(rest) != nH + nF:
                return
            # F end atoms on nodes: every way to split nF over the nodes within their free valence
            def split(k, i, acc):
                if i == n:
                    if k == 0:
                        yield list(acc)
                    return
                for f in range(min(k, rest[i]) + 1):
                    acc.append(f)
                    yield from split(k - f, i + 1, acc)
                    acc.pop()
            for fs in split(nF, 0, []):
                att = [(rest[i] - fs[i], fs[i]) for i in range(n)]      # (H, F) per node
                ok = True
                for i, el in enumerate(nodes):
                    if el in HALOGENS and vals[i] > 1:                   # rule 3
                        if att[i][0] or any(nodes[j if i == a else a] != "O"
                                            for (a, j) in bonds if i in (a, j)):
                            ok = False
                            break
                if not ok:
                    continue
                found.add(_canon(nodes, dict(bonds), att))
                if len(found) > cap:
                    return

        def rec(k):
            if len(found) > cap:
                return
            if k == len(pairs):
                if _connected(n, bonds):
                    place_ends()
                return
            i, j = pairs[k]
            rec(k + 1)                                                   # no bond
            if not allow_peroxide and nodes[i] == "O" and nodes[j] == "O":
                return
            for o in (1, 2, 3):
                if cap_left[i] < o or cap_left[j] < o:
                    break
                cap_left[i] -= o
                cap_left[j] -= o
                bonds[(i, j)] = o
                rec(k + 1)
                del bonds[(i, j)]
                cap_left[i] += o
                cap_left[j] += o

        rec(0)
        if len(found) > cap:
            break
    return found


@functools.lru_cache(maxsize=4096)
def count_structures(formula, cap: int = MAX_COUNT) -> dict:
    """{'n': structures (None = not enumerated), 'capped': n > cap, 'peroxide': counted with O-O bonds, 'why': text}.
    ``n`` is exact up to ``cap``; above it the count reads cap + 1 and 'capped' is set."""
    c = _counts(formula)
    if not c:
        return dict(n=None, capped=False, peroxide=False, why="no element counts")
    bad = sorted(el for el in c if el not in VALENCE)
    if bad:
        return dict(n=None, capped=False, peroxide=False, why=f"element(s) outside the enumeration: {','.join(bad)}")
    nn = sum(k for el, k in c.items() if el not in END_ATOMS)
    if nn > MAX_NODES:
        return dict(n=None, capped=False, peroxide=False, why=f"{nn} non-terminal atoms > {MAX_NODES}: not enumerated")
    s = _structures(c, False, cap)
    perox = False
    if not s:
        s = _structures(c, True, cap)
        perox = True
    n = len(s)
    return dict(n=n, capped=n > cap, peroxide=perox, why="")


def single_structure(formula) -> bool:
    """Does the formula permit exactly one structure (ENUM_RULES)?"""
    return count_structures(formula, cap=1)["n"] == 1


def structures_text(formula) -> str:
    """The record's text: '1 structure (enumeration)', '>= 2 structures (enumeration)' or why not enumerated."""
    r = count_structures(formula, cap=1)
    if r["n"] is None:
        return r["why"]
    if r["n"] == 0:
        return "no closed-shell structure (enumeration)"
    return "1 structure (enumeration" + (", a peroxide: none without O-O" if r["peroxide"] else "") + ")" \
        if r["n"] == 1 else ">= 2 structures (enumeration)"
