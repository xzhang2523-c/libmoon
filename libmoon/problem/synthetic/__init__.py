"""Synthetic benchmark registry. Family names are case-insensitive in get_problem."""

from .vlmop import VLMOP1, VLMOP2
from .zdt import ZDT1, ZDT2, ZDT3, ZDT4, ZDT5, ZDT6
from .dtlz import DTLZ1, DTLZ2, DTLZ3, DTLZ4, DTLZ5, DTLZ6, DTLZ7
from .maf import MAF1, MAF2, MAF3, MAF4, MAF5, MAF6, MAF7, MAF8, MAF9, MAF10, MAF11, MAF12, MAF13, MAF14, MAF15
from .wfg import WFG1, WFG2, WFG3, WFG4, WFG5, WFG6, WFG7, WFG8, WFG9
from .uf import UF1, UF2, UF3, UF4, UF5, UF6, UF7, UF8, UF9, UF10

SYNTHETIC_PROBLEMS = {cls.__name__: cls for cls in (
    VLMOP1, VLMOP2,
    ZDT1, ZDT2, ZDT3, ZDT4, ZDT5, ZDT6,
    DTLZ1, DTLZ2, DTLZ3, DTLZ4, DTLZ5, DTLZ6, DTLZ7,
    MAF1, MAF2, MAF3, MAF4, MAF5, MAF6, MAF7, MAF8, MAF9, MAF10, MAF11, MAF12, MAF13, MAF14, MAF15,
    WFG1, WFG2, WFG3, WFG4, WFG5, WFG6, WFG7, WFG8, WFG9,
    UF1, UF2, UF3, UF4, UF5, UF6, UF7, UF8, UF9, UF10,
)}

SCALABLE_PROBLEMS = {name: cls for name, cls in SYNTHETIC_PROBLEMS.items()
                     if name.startswith(("DTLZ", "MAF", "WFG"))}
