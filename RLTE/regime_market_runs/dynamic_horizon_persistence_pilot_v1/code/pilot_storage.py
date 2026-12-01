"""Exclusive partition storage and independent native trajectory validation."""
from contextlib import contextmanager
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from pilot_io import BATCH, CELLS, INTERVAL, OWNER, POLICIES, PROTOCOL, SCENARIOS, SEEDS, bind, read, require, sha
from pilot_native import RESET_HASH_FIELDS, STEP, original
from audit_data import ticks
from binary_native import FILL
from oracle_native import EVENT
from oracle_storage import array_hash, file_data
import reward10k_protocol as archive

ARRAYS = dict(episodes=original.EPISODE, decisions=STEP, observations=np.dtype("<f4"), events=EVENT,
              fills=FILL, reference_bid=np.dtype("<f8"), reset_features=np.dtype("<f4"),
              reset_state=np.dtype("S64"), pre_reversal_inventory=np.dtype("u1"))
atomic = contextmanager(bind(archive.atomic_file.__wrapped__,
                            dict(archive.atomic_file.__wrapped__.__globals__, OWNER=OWNER)))


def partition_entries():
    seeds = read(SEEDS)["seed_blocks"]["pilot_common"]["seeds"]
    for lot, scenario in CELLS:
        for offset in range(0, len(seeds), BATCH):
            head = dict(inventory=lot, scenario=scenario, index=offset, seeds=seeds[offset:offset + BATCH],
                        protocol_sha256=sha(PROTOCOL), policies=list(POLICIES))
            yield head, OWNER / "decisions" / f"native_{lot}_{scenario}_{offset:03d}.npz"


def decision_index(e):
    length = e["decisions"].astype(int)
    start = e["first_decision"].astype(int)
    episode = np.repeat(np.arange(len(e)), length)
    return start, length, episode, np.arange(length.sum()) - start[episode]


def validate_market(head, data):
    lot = head["inventory"]
    horizon, turns = SCENARIOS[head["scenario"]]
    seeds = head["seeds"]
    require(set(data) == set(ARRAYS) and all(data[k].dtype == v for k, v in ARRAYS.items()),
            "Unexpected native array schema.")
    e, d, obs, events, fills, bids, features, state, tap = (data[k] for k in ARRAYS)
    pol = len(POLICIES)
    start, length, ep, index = decision_index(e)
    require(e.shape == (pol*len(seeds),) and np.array_equal(e["seed"], np.repeat(seeds, pol))
            and np.array_equal(e["policy"], np.tile(np.arange(pol), len(seeds)))
            and np.array_equal(start, np.r_[0, np.cumsum(length[:-1])])
            and len(d) == length.sum() and ((1 <= length) & (length <= horizon // INTERVAL)).all(),
            "Native paired seed, policy or decision length differs.")
    require(obs.shape == (len(d), 27+2*lot) and np.isfinite(obs).all()
            and state.shape == (len(e), len(RESET_HASH_FIELDS)+1)
            and features.shape == (len(e), 3) and np.isfinite(features).all()
            and len(bids) == len(e) and np.isfinite(bids).all(), "Native observation or reset evidence layout differs.")
    first, final = d[start], d[start + length - 1]
    continuation = np.flatnonzero(index > 0)
    completion = e["completion_seconds"]
    same = first.reshape(-1, pol)
    retained = e.reshape(-1, pol)
    require(all((retained[k] == retained[k][:, :1]).all() for k in ("initial_buy", "schedule_sha256", "reset_sha256"))
            and (state.reshape(-1, pol, state.shape[1]) == state[::pol, None]).all()
            and (obs[start].reshape(-1, pol, obs.shape[1]) == obs[start[::pol], None]).all()
            and np.array_equal(features.reshape(-1, pol, 3), np.broadcast_to(features[::pol,None], (len(seeds),pol,3)))
            and (features[:, 2] == 0).all() and (np.abs(features[:, 0]) <= 1).all(),
            "Matched policies did not share the same audited pre-action reset.")
    require(np.array_equal(d["time"], index*INTERVAL) and np.array_equal(obs[:,0], (d["time"]/horizon).astype("f4"))
            and np.array_equal(obs[:,1], (d["volume_before"]/lot).astype("f4"))
            and (first["volume_before"] == lot).all() and (final["volume_after"] == 0).all()
            and (e["terminal_inventory"] == 0).all() and (d["volume_before"] > 0).all()
            and (d["volume_before"] >= d["volume_after"]).all()
            and np.array_equal(d["volume_before"][continuation], d["volume_after"][continuation-1])
            and (d["next_time"] >= d["time"]).all() and (d["next_time"] <= d["time"]+INTERVAL).all()
            and np.array_equal(final["next_time"], completion)
            and np.array_equal(e["native_terminal_liquidation"], completion == horizon),
            "Clock, inventory or native terminal invariant failed.")
    require(np.array_equal(d["next_time"][continuation-1], d["time"][continuation])
            and np.array_equal(ticks(np.add.reduceat(d["reward"], start), lot), ticks(e["reward"], lot))
            and np.array_equal(ticks(final["cumulative_reward"], lot), ticks(e["reward"], lot))
            and ((d["action"] >= 0) & np.isfinite(d["action"])).all()
            and np.allclose(d["action"].sum(axis=1), 1., atol=1e-6, rtol=0),
            "Native decision continuity, reward or simplex differs.")
    for column in (3, 4, 5):
        comparator = same[np.arange(len(seeds)), same[:, column]["expert"]]
        for key in ("action", "volume_after", "reward", "next_time"):
            require(np.array_equal(same[:, column][key], comparator[key]), f"Same reset expert gave a different first {key}.")
    require(np.array_equal(same[:, 3]["probability_buy"], same[:, 4]["probability_buy"]),
            "Practical routers disagree on the same Static-Old input.")
    verify_routing(e, d, ep, index)
    validate_fills(lot, horizon, e, d, start, length, fills, bids)
    validate_events(turns, e, d, ep, events, fills, tap)
    return len(e)


def verify_routing(e, d, ep, index):
    policy = e["policy"][ep]
    practical = (policy == 3) | (policy == 4)
    p = d["probability_buy"]
    require(np.isfinite(p[practical]).all() and ((0 <= p[practical]) & (p[practical] <= 1)).all()
            and np.isnan(p[~practical]).all(), "Classifier probabilities leaked to an unrelated policy.")
    nominees = np.where(policy == 3, np.where(p <= .20, 2, np.where(p >= .60, 1, 0)),
                       np.where(policy == 4, np.where(p >= .5, 1, 2),
                                np.where(policy == 5, np.where(d["buy"], 1, 2), -1)))
    previous = np.r_[0, d["expert"][:-1]]
    pending = np.r_[-1, d["pending"][:-1]]
    wait = (policy == 3) & (index > 0) & (previous != nominees) & (pending != nominees)
    expert = np.where(policy < 3, policy, np.where(wait, previous, nominees))
    require(np.array_equal(d["nomination"], nominees) and np.array_equal(d["expert"], expert)
            and np.array_equal(d["pending"], np.where(wait, nominees, -1)) and np.array_equal(d["pending_count"], wait),
            "Frozen nomination, Oracle activation or Hybrid confirmation semantics differ.")


def validate_fills(lot, horizon, e, d, start, length, f, bids):
    ep, decision = f["episode"], f["decision"]
    require((ep < len(e)).all() and (decision < length[ep]).all() and (f["quantity"] > 0).all()
            and np.isfinite(f["execution_price"]).all() and np.isin(f["mode"], (0,1)).all(), "Invalid priced fill.")
    slot = start[ep]+decision
    time, q = f["native_event_seconds"], f["quantity"]
    require((slot[1:] >= slot[:-1]).all() and (time >= d["time"][slot]).all()
            and (time <= d["next_time"][slot]).all()
            and np.array_equal(f["native_terminal_liquidation"], (time == horizon) & (f["mode"] == 0)),
            "Native priced fill left its interval or liquidation clock.")
    require(np.array_equal(np.bincount(slot, weights=q, minlength=len(d)), d["volume_before"]-d["volume_after"])
            and np.array_equal(np.bincount(slot, weights=q*(f["execution_price"]-bids[ep]), minlength=len(d)),
                               ticks(d["reward"], lot))
            and np.array_equal(np.bincount(ep, weights=q*f["native_terminal_liquidation"], minlength=len(e)) > 0,
                               e["native_terminal_liquidation"])
            and np.allclose(np.bincount(ep, weights=q*(f["mode"]==1), minlength=len(e))/lot, e["passive_fill_share"],
                            atol=1e-15, rtol=0), "Native fill quantity, exact reward ticks or passive fraction did not reconcile.")


def validate_events(turns, e, d, ep, events, fills, tap):
    count = e["executed_reversals"].astype(int)
    event_episode = np.repeat(np.arange(len(e)), count)
    plan = np.array(turns)
    ordinal = np.arange(len(event_episode))-np.repeat(np.r_[0, np.cumsum(count)[:-1]], count)
    require(len(tap) == len(events) == len(event_episode) and np.array_equal(event_episode, events["episode"])
            and np.array_equal(events["seed"], e["seed"][event_episode])
            and np.array_equal(events["policy"], e["policy"][event_episode])
            and np.array_equal(events["effective_seconds"], plan[ordinal])
            and np.array_equal(events["requested_seconds"], plan[ordinal])
            and np.array_equal(events["before_buy"], e["initial_buy"][event_episode] ^ (ordinal%2==1))
            and np.array_equal(events["after_buy"], ~events["before_buy"])
            and np.array_equal(e["final_buy"], e["initial_buy"] ^ (count%2==1)), "Actual reversal prefix or direction differs.")
    hit = np.arange(len(plan))[None,:] < count[:,None]
    completion = e["completion_seconds"][:,None]
    require((hit | (plan >= completion)).all() and (~hit | (plan <= completion)).all(),
            "Actual native event is incompatible with completion time.")
    shown = ((plan < d["time"][:,None]) & hit[ep]).sum(axis=1)
    require(np.array_equal(d["buy"], e["initial_buy"][ep] ^ (shown%2==1))
            and np.array_equal(d["recent_reversal"], np.r_[-1,plan][shown]), "Pre-action direction anticipates a reversal event.")
    for event, inventory in zip(events, tap, strict=True):
        t = event["effective_seconds"]
        slot = event["episode"]
        f = fills[np.searchsorted(fills["episode"], slot):np.searchsorted(fills["episode"], slot, side="right")]
        parent = int(d["volume_before"][e["first_decision"][slot]])
        before = parent-int(f["quantity"][f["native_event_seconds"] < t].sum())
        after = parent-int(f["quantity"][f["native_event_seconds"] <= t].sum())
        require(0 < inventory <= before and after <= inventory, "Pre-reversal inventory disagrees with the true timestamp fill tape.")


def publish(path, head, data):
    validate_market(head, data)
    meta = dict(head, array_sha256={name: array_hash(ar) for name, ar in data.items()})
    with atomic(path) as stream:
        with ZipFile(stream, "w", ZIP_DEFLATED, compresslevel=1) as f:
            f.writestr("identity.json", json.dumps(meta, separators=(",", ":"), allow_nan=False))
            for name, ar in data.items():
                with f.open(name+".npy", "w", force_zip64=True) as entry:
                    np.lib.format.write_array(entry, ar, allow_pickle=False)


def load(path, head):
    meta, data = file_data(path, ARRAYS)
    require(meta == head, f"Unexpected archive ownership or cohort in {path.name}.")
    validate_market(head, data)
    return data


class ResetComparison:
    """Audit same-lot reset bytes across scenarios and cross-lot market state only."""

    def __init__(self):
        self.local = {}
        self.market = {}
        self.cross_lot_checked = set()

    def update(self, head, data):
        e, raw = data["episodes"], data["reset_state"]
        lot = head["inventory"]
        for row, state in zip(e[::len(POLICIES)], raw[::len(POLICIES)], strict=True):
            seed = int(row["seed"])
            physical = (bool(row["initial_buy"]), *[h.decode() for h in state[:-1]])
            same_lot = (physical, state[-1].decode(), row["reset_sha256"].decode())
            require(self.local.setdefault((lot, seed), same_lot) == same_lot,
                    f"Unplanned within-inventory reset drift for {lot}, seed {seed}, {head['scenario']}.")
            require(self.market.setdefault(seed, physical) == physical,
                    f"Cross-inventory reset market or RNG differs for seed {seed}.")
            if (20,seed) in self.local and (60,seed) in self.local:
                self.cross_lot_checked.add(seed)

