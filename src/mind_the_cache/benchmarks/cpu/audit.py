"""CPU verification against an independent dense, teacher-forced attention calculation."""
import argparse
import json
import numpy as np
from mind_the_cache.cache.layouts import Cache, CELLS, read_attention, unpack
from mind_the_cache.cache.schedule import load_groups, schedule_summary, steps


def attention(q, k, v, mask=None):
    a = (q @ k.swapaxes(-1, -2)) / np.sqrt(q.shape[-1])
    if mask is not None:
        a = np.where(mask, a, -np.inf)
    a = np.exp(a - a.max(axis=-1, keepdims=True))
    return (a / a.sum(axis=-1, keepdims=True)) @ v


def audit(groups, seed, batch=2, heads=2, dim=8):
    rng = np.random.default_rng(seed)
    ctx_sizes = [1, *groups[:-1]]
    ctx_group = np.repeat(np.arange(len(groups)), ctx_sizes)
    qry_group = np.repeat(np.arange(len(groups)), groups)
    full_group = np.concatenate((ctx_group, qry_group))
    context = np.arange(len(full_group)) < len(ctx_group)
    # Dense all-at-once teacher-forcing oracle. All permanent rows come first.
    ctx_keys = context[None, :] & (full_group[None, :] <= full_group[:, None])
    peer_queries = (~context[:, None]) & (~context[None, :]) & (full_group[:, None] == full_group[None, :])
    allowed = ctx_keys | peer_queries
    q, k, v = rng.normal(size=(3, batch, heads, len(full_group), dim))
    ref = attention(q, k, v, allowed)
    max_err, max_cache = 0., 0.
    checks = 0
    for cell in CELLS:
        writer, reader, kind = unpack(cell)
        cache = Cache(lambda size: np.full(size, np.nan), batch, heads,
                      1 + sum(groups), dim, writer, reader)
        for i, step in enumerate(steps(groups)):
            idx = np.r_[np.flatnonzero(ctx_group == i), len(ctx_group) + np.flatnonzero(qry_group == i)]
            q_now, k_now, v_now = (np.take(a, idx, axis=2) for a in (q, k, v))
            cache.append(step, k_now, v_now)
            vis_k, vis_v = cache.visible(step)
            mask = np.ones((len(idx), step.end), dtype=bool)
            mask[:step.added, step.live:] = False
            got = read_attention(attention, np.concatenate, kind, q_now, vis_k, vis_v, step, mask)
            want = np.take(ref, idx, axis=2)
            np.testing.assert_allclose(got, want, atol=1e-12, rtol=1e-12)
            max_err = max(max_err, float(np.abs(got - want).max()))
            for actual, expected in zip((vis_k, vis_v), (k, v)):
                prefix = expected[:, :, :step.live]
                np.testing.assert_array_equal(actual[:, :, :step.live], prefix)
                max_cache = max(max_cache, float(np.abs(actual[:, :, :step.live] - prefix).max()))
            checks += 1
    return dict(cells=len(CELLS), steps_checked=checks, max_attention_error=max_err,
                max_live_cache_error=max_cache)


def controls():
    # If the current query is allowed to leak to context, a deterministic signal appears.
    q = np.zeros((1, 1, 2, 1))
    k = q.copy()
    v = np.array([[[[0.], [2.]]]])
    masked = attention(q, k, v, np.array([[True, False], [True, True]]))
    unmasked = attention(q, k, v)
    leak_error = float(unmasked[0, 0, 0, 0] - masked[0, 0, 0, 0])
    # At the second step stale query KV == 2 would survive if the replacement were skipped.
    first, second = steps([1, 1])
    cache = Cache(np.zeros, 1, 1, 3, 1, "N", "H")
    cache.append(first, k, v)
    stale = float(cache.read[1][0, 0, second.past, 0])
    fresh_values = np.array([[[[-3.], [4.]]]])
    cache.append(second, k, fresh_values)
    overwrite_error = abs(stale - float(cache.read[1][0, 0, second.past, 0]))
    visible_keys, correct_values = cache.visible(second)
    stale_values = correct_values.copy()
    stale_values[:, :, second.past] = stale
    visibility = np.array([[True,True,False], [True,True,True]])
    good = attention(q, visible_keys, correct_values, visibility)
    faulty = attention(q, visible_keys, stale_values, visibility)
    later_error = float(np.abs(good - faulty).max())
    assert leak_error == 1. and overwrite_error == 5. and later_error == 2.5
    return dict(context_sees_queries_error=leak_error, stale_query_as_context_error=overwrite_error,
                next_step_attention_error_from_stale_query=later_error)


def check_query_table(groups, seed=409):
    """Check table addressing through the actual schedule, including both CFG branches."""
    rng = np.random.default_rng(seed)
    batch, width, positions = 3, 32, sum(groups)
    table_pos = rng.normal(size=(positions, width))
    mask_token = rng.normal(size=width)
    weights = rng.normal(size=(width, 3*width)) / np.sqrt(width)
    bias = rng.normal(size=3*width)
    norms = [(rng.normal(size=width), rng.normal(size=width)) for _ in range(2)]
    def project(raw):
        x = raw
        for gain, shift in norms:
            x = (x - x.mean(axis=-1, keepdims=True)) / np.sqrt(x.var(axis=-1, keepdims=True)+1e-6)
            x = x * gain + shift
        return x @ weights + bias
    table = project(mask_token + table_pos)
    orders = np.array([rng.permutation(positions) for _ in range(batch)])
    maximum = 0.
    for st in steps(groups):
        idx = orders[:, st.live-1:st.end-1]
        raw_q = np.concatenate([table_pos[idx]+mask_token]*2, axis=0)
        raw_c = rng.normal(size=(2*batch, st.added, width))
        normal = project(np.concatenate((raw_c,raw_q),axis=1))
        lookup = np.concatenate((project(raw_c), np.concatenate([table[idx]]*2,axis=0)),axis=1)
        maximum = max(maximum,float(np.abs(normal-lookup).max()))
        np.testing.assert_allclose(lookup,normal,rtol=1e-12,atol=1e-12)
    return dict(batch=batch, cfg_branches=2, width=width, steps=len(groups),
                max_abs_error=maximum, table_bytes_lpd_l_bf16=positions*3*1024*2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lookup", help="group-size lookup JSON (default: the packaged copy)")
    opts = ap.parse_args(argv)
    result = {"dtype": "float64", "seed": 20261119, "units": "logical token visits",
              "note": "Synthetic QKV, two independent batch rows, two heads. No hardware timing."}
    for resolution, count in [(256, 20), (256, 32), (512, 48)]:
        group = load_groups(resolution, count, opts.lookup)
        row = schedule_summary(group)
        if resolution == 256:
            row["attention_audit"] = audit(group, 20261119)
            row["first_layer_qkv_table"] = check_query_table(group)
        result[f"{resolution}px_{count}steps"] = row
    result["singleton"] = audit([1], 17, batch=1)
    result["uneven"] = audit([3, 1, 4, 2], 29, batch=3)
    result["negative_controls"] = controls()
    print(json.dumps(result, indent=2))
