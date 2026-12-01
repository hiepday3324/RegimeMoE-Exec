"""Store the inherited native tape layout with single-policy stationary checks."""
from contextlib import contextmanager
import csv

import numpy as np

from st_io import (BATCH, CLOCK, DUAL, HORIZON, LOTS, MATCHES, OWNER, PROTOCOL, SCENARIO, SEEDS,
                   SOURCES, bind, read, require, sha, verified)
from st_native import stationary_metadata
from st_sources import RESET_INDEX
import df_store as final
from dc_store import episode_arrays, samebytes

ARRAYS = final.ARRAYS
ticks, offsets = final.ticks, final.offsets
atomic = contextmanager(bind(final.atomic.__wrapped__, dict(final.atomic.__wrapped__.__globals__, OWNER=OWNER)))
pack = bind(final.pack, dict(final.pack.__globals__, POLICIES=(DUAL,)))


def writer(stream, fields):
    w = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
    w.writeheader()
    return w


def table(path, rows):
    require(bool(rows), f"Empty table: {path.name}.")
    with atomic(path, text=True) as stream:
        writer(stream, rows[0]).writerows(rows)


def entries():
    assignment = read(SEEDS)["cohorts"]
    config = sha(PROTOCOL)
    for lot in LOTS:
        seeds = assignment[str(lot)]["seeds"]
        for start in range(0, MATCHES, BATCH):
            h = dict(inventory=lot, scenario=SCENARIO, offset=start, seeds=seeds[start:start+BATCH],
                     protocol_sha256=config, policies=[DUAL])
            yield h, OWNER / "decisions" / f"{lot}_{start:05d}.npz"


class HistoricalResets:
    def __init__(self):
        idx = read(verified(RESET_INDEX.parent, RESET_INDEX.name, read(SOURCES)["reset_index_sha256"]))["inventories"]
        self.archive = {}
        by_lot = read(SEEDS)["cohorts"]
        for lot in LOTS:
            k = str(lot)
            self.archive[lot] = dict(zip(by_lot[k]["seeds"],
                                         zip(idx[k]["initial_buy"], idx[k]["observation_sha256"], strict=True), strict=True))

    def compare(self, lot, seeds, direction, hashes):
        for seed, y, h in zip(seeds, direction, hashes, strict=True):
            expected = self.archive[lot][seed]
            found = bool(y), h.decode("ascii") if isinstance(h, bytes) else h
            require(found == expected, f"Historical reset observation or direction differs for Strategic{lot}/{seed}.")

    def partition(self, meta, data):
        e = data["episodes"]
        self.compare(meta["inventory"], meta["seeds"], e["initial_buy"], e["reset_sha256"])


def validate(meta, data):
    require(set(data) == set(ARRAYS) and all(data[k].dtype == dt for k, dt in ARRAYS.items()),
            "The frozen native tape layout changed.")
    lot, seeds = meta["inventory"], meta["seeds"]
    e,d,x,r,events,f,orders,calls,bid,state,static = (data[k] for k in ARRAYS)
    starts, size, ep, tick = episode_arrays(e)
    require(meta["scenario"] == SCENARIO and lot in LOTS and len(e) == len(seeds)
            and np.array_equal(e["seed"], seeds) and (e["policy"] == 0).all()
            and np.array_equal(starts, np.r_[0, np.cumsum(size[:-1])])
            and (size > 0).all() and (size <= HORIZON // CLOCK).all()
            and len(d) == len(ep) and x.shape == (len(d), 27 + 2 * lot) and np.isfinite(x).all()
            and state.shape == (len(e), 5) and (state != b"").all()
            and bid.shape == (len(e),) and np.isfinite(bid).all() and static.shape == (len(e), 3),
            "Stationary archive shape, scope or seed ordering changed.")
    y = e["initial_buy"]
    require(len(events) == 0 and (e["executed_reversals"] == 0).all()
            and np.array_equal(e["final_buy"], y) and np.array_equal(d["buy"], y[ep])
            and np.array_equal(r["buy"], y[r["episode"]])
            and (d["recent_reversal"] == -1).all() and (r["last_reversal"] == -1).all()
            and np.array_equal(e["schedule_sha256"],
                               np.array([stationary_metadata(s).record()["sha256"] for s in seeds], dtype="S64")),
            "A Stationary episode left its original constant regime.")
    end = e["completion_seconds"]
    terminal = e["native_terminal_liquidation"]
    final_row = starts + size - 1
    prev = np.flatnonzero(tick > 0) - 1
    require(np.array_equal(d["time"], CLOCK * tick)
            and np.array_equal(x[:, 0], (d["time"] / HORIZON).astype("<f4"))
            and np.array_equal(x[:, 1], (d["volume_before"] / lot).astype("<f4"))
            and (d["volume_before"] > 0).all() and (d["volume_before"][starts] == lot).all()
            and (d["volume_after"] <= d["volume_before"]).all()
            and np.array_equal(d["time"][tick > 0], d["next_time"][prev])
            and np.array_equal(d["volume_before"][tick > 0], d["volume_after"][prev])
            and ((d["time"] <= d["next_time"]) & (d["next_time"] <= d["time"] + CLOCK)).all()
            and np.array_equal(d["next_time"][final_row], end) and np.array_equal(end == HORIZON, terminal)
            and (e["terminal_inventory"] == 0).all() and (d["volume_after"][final_row] == 0).all()
            and np.array_equal(ticks(d["cumulative_reward"][final_row], lot), ticks(e["reward"], lot))
            and np.array_equal(ticks(np.add.reduceat(d["reward"], starts), lot), ticks(e["reward"], lot))
            and np.isfinite(d["action"]).all() and (d["action"] >= 0).all()
            and np.allclose(d["action"].sum(axis=1), 1, atol=1e-6, rtol=0),
            "Stationary expert timing, action, inventory or reward changed.")
    ticks_present = (np.arange(0, HORIZON, 5)[None, :] <= end[:, None]).sum(axis=1)
    rp = r["episode"]
    boundary = r["boundary"]
    match = starts[rp] + r["time"] // CLOCK
    p = r["p_buy"][boundary]
    require(np.array_equal(rp, np.repeat(np.arange(len(e)), ticks_present))
            and np.array_equal(r["time"], 5 * (np.arange(len(r)) - offsets(rp, len(e))[rp]))
            and np.array_equal(boundary, r["time"] % CLOCK == 0)
            and (r["latest_native_log_time"] <= r["time"]).all() and (r["remaining"] > 0).all()
            and (r["remaining"] <= lot).all() and np.isfinite(r["compact_obs"]).all()
            and np.isfinite(r["temporal_features"]).all()
            and np.array_equal(r["compact_obs"][:, 0], (r["time"] / HORIZON).astype("<f4"))
            and np.array_equal(r["compact_obs"][:, 1], (r["remaining"] / lot).astype("<f4"))
            and np.array_equal(r["remaining"][boundary], d["volume_before"])
            and np.array_equal(match[boundary], np.arange(len(d)))
            and np.array_equal(r["activation_time"], d["time"][match])
            and np.array_equal(r["active_expert"], d["expert"][match])
            and np.isnan(r["p_buy"][~boundary]).all() and (r["nomination"][~boundary] == -1).all()
            and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
            and np.array_equal(d["probability_buy"], p) and np.array_equal(d["expert"], np.where(p >= .5, 1, 2))
            and np.array_equal(d["nomination"], d["expert"]) and np.array_equal(r["nomination"][boundary], d["expert"])
            and (d["pending"] == -1).all() and (d["pending_count"] == 0).all()
            and samebytes(r["compact_obs"][boundary][:, [0,1,4,5]], x[:, [0,1,5,3]])
            and samebytes(static, final.static_features(x[starts])),
            "The finalized Static, 5s Temporal history, or boundary-only expert selection changed.")
    cp = calls["episode"]
    require(np.array_equal(cp, np.repeat(np.arange(len(e)), size + terminal))
            and np.array_equal(calls["time"], CLOCK * (np.arange(len(calls)) - offsets(cp, len(e))[cp]))
            and np.array_equal(calls["liquidation"], calls["time"] == HORIZON)
            and (orders["time"] % CLOCK == 0).all() and (orders["time"] <= end[orders["episode"]]).all(),
            "An observation-only tick triggered execution or an order change.")
    fp = f["episode"]
    step = starts[fp] + f["decision"]
    q = f["lots"]
    require((f["decision"] < size[fp]).all() and (q > 0).all() and np.isfinite(f["price"]).all()
            and np.isin(f["mode"], (0, 1)).all() and (f["time"] >= d["time"][step]).all()
            and (f["time"] <= d["next_time"][step]).all()
            and np.array_equal(np.bincount(step, weights=q, minlength=len(d)), d["volume_before"] - d["volume_after"])
            and np.array_equal(np.bincount(step, weights=q * (f["price"] - bid[fp]), minlength=len(d)), ticks(d["reward"], lot))
            and np.array_equal(f["liquidation"], (f["time"] == HORIZON) & (f["mode"] == 0))
            and np.array_equal(np.bincount(fp, weights=q * f["liquidation"], minlength=len(e)) > 0, terminal)
            and np.allclose(np.bincount(fp, weights=q * (f["mode"] == 1), minlength=len(e)) / lot,
                            e["passive_fill_share"], atol=1e-15, rtol=0),
            "Native filled lots, cash, terminal liquidation or reward do not reconcile.")
    return len(e)


write = bind(final.write, dict(final.write.__globals__, atomic=atomic, validate=validate))
load = bind(final.load, dict(final.load.__globals__, validate=validate))
