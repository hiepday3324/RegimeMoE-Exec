
"""Report queries with explicit matched-cell and subgroup keys."""
import csv
from functools import lru_cache
from math import fsum

from audit60_io import TABLES, require

SCENARIOS=("single","double","triple")
B="Binary-Immediate"
O="Oracle-Immediate"
G="G"
BG=f"{B} − {G}"
BO=f"{B} − {O}"
OG=f"{O} − {G}"
POLICIES=(G,B,O)
NAMES={G:"G",B:"Binary",O:"Oracle"}
PERFECT="Perfect observed predictions"
AFTER="Perfect predictions with ≥1 observed reversal"
TWO="Perfect predictions with a reversal and ≥2 observed decisions"
RESET_GROUPS=("BUY→F correct","BUY→A incorrect","SELL→A correct","SELL→F incorrect")


@lru_cache(maxsize=None)
def data(name):
    with (TABLES/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return tuple(csv.DictReader(f))


def find(name,sc,lots=60,**values):
    return [r for r in data(name) if r["inventory"]==str(lots) and r["scenario"]==sc
            and all(r[k]==str(v) for k,v in values.items())]


def pick(name,sc,lots=60,**values):
    selected=find(name,sc,lots,**values)
    require(len(selected)==1,f"Expected one report record for {name}/{lots}/{sc}/{values}, found {len(selected)}.")
    return selected[0]


def n(row,key):
    return int(row[key])


def v(row,key):
    return float(row[key]) if row[key] else None


def f(value,dec=3,signed=False):
    return (f"{float(value):{('+' if signed else '')}.{dec}f}" if value not in (None,"") else "—")


def qty(value):
    return f"{int(value):,}" if value not in (None,"") else "—"


def pc(value,dec=2):
    return f"{float(value):.{dec}%}" if value not in (None,"") else "—"


def pair(row):
    return f"{f(row['mean'],4,True)} [{f(row['ci_low'],4,True)}, {f(row['ci_high'],4,True)}]"


def aggregate(rows,key,nkey):
    good=[r for r in rows if r[nkey] and r[key]]
    return fsum(n(r,nkey)*v(r,key) for r in good)/sum(n(r,nkey) for r in good)


def outcomes(sc,group,tag=BG):
    return pick("classifier_error_reward_association",sc,group=group,contrast=tag)


def initial(sc):
    return pick("initial_regime_confusion",sc)


def revision(sc,side):
    return pick("sell_error_persistence",sc,reversal_direction=side)


def execution(sc,p,group="All seeds",lots=60):
    return pick("first_5s_execution_comparison",sc,lots,group=group,policy=p)


def dif(sc,field,group="All seeds"):
    return pick("divergence_summary",sc,reset_stratum=group,field=field)


def window(sc,second,tag=BG,group="All seeds"):
    return pick("cumulative_reward_gap",sc,group=group,nominal_clock_s=second,contrast=tag)


def table(headers,rows):
    def line(x):
        return "| "+" | ".join(str(i) for i in x)+" |"
    return "\n".join([line(headers),line(["---"]*len(headers)),*(line(r) for r in rows)])
