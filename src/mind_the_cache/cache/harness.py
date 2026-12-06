"""Install a cache implementation into an LPD model for one request at a time.

:func:`install` replaces each block's ``enable_kv_cache``, ``disable_kv_cache`` and
``forward_inference`` with a scheduled implementation for the chosen cell, and restores
the originals on exit, also after an error. :func:`parity` replays the released path and
a candidate with the same sampled tokens and compares logits and cache rows.
"""
from contextlib import ExitStack, contextmanager
import inspect

from mind_the_cache.cache.layouts import Cache, read_attention, unpack

TABLE_CELL = "HH-masked-table"
FLEX_CELL = "HH-flex"
CELL_CONTROLS = {
    "HH-indexed": dict(cell="HH-masked", indexed_write=True),
    "HH-unified-fixed": dict(cell="HH-masked", unified_reader=True),
    "NN-unified-fixed": dict(cell="NN-masked", unified_reader=True),
}
MODEL_VARIANTS = {
    "shared-projection": {"first_mode": "projection"},
    "shared-attention": {"first_mode": "shared_attention"},
    "last-queries": {"last_queries": True},
    "shared-attention-last": {"first_mode": "shared_attention", "last_queries": True},
}


def variant_options(name):
    if name in CELL_CONTROLS:
        return dict(CELL_CONTROLS[name])
    if name in MODEL_VARIANTS:
        return dict(cell="HH-masked", **MODEL_VARIANTS[name])
    return dict(cell=name)


def bind_request(model, orders, guided, shared_histories=True):
    """Bind spatial identities, not linear cache positions, to this request."""
    binder = getattr(model, "_lpd_bind_request", None)
    if binder is not None:
        binder(orders, guided, shared_histories)


def override(stack, obj, name, value):
    """Restore inherited methods as inherited methods, even after an exception."""
    if name in vars(obj):
        stack.callback(setattr, obj, name, vars(obj)[name])
    else:
        stack.callback(delattr, obj, name)
    setattr(obj, name, value)


def candidate_attention(torch, attn, plan, masks, cell, observe, table=None, orders=None,
                        flex=None, validate_table=None, request=None, first_mode=None,
                        query_only=False, reader_plan=None, indexed_write=False, registered_reader=None,
                        cache_writer=None):
    writer, reader, kind = unpack(cell)
    cache = None
    cursor = 0
    shape_key = None
    positions = {}
    active = False
    request_number = -1
    current_orders = None
    sharing = False

    def enable(bs, max_seq_len, device, dtype):
        nonlocal cache, cursor, shape_key, active, request_number, current_orders, sharing
        if bs < 1 or max_seq_len < max(s.end for s in plan):
            raise ValueError("Cache batch/capacity cannot hold the supplied schedule")
        if validate_table is not None:
            validate_table(device, dtype)
        if table is not None or first_mode is not None:
            if request is None or request.get("number", 0) == request_number or not request.get("number"):
                raise ValueError("Bind the actual spatial order before every optimized request")
            request_number = request["number"]
            current_orders = request["orders"]
            expected = current_orders.shape[0] * (2 if request["guided"] else 1)
            if bs != expected:
                raise ValueError("Request binding and enabled guidance batch disagree")
            sharing = first_mode in ("projection", "shared_attention") and request["guided"] and request["shared_histories"]
        key = (bs, max_seq_len, str(device), dtype)
        if shape_key != key:
            make = lambda shape: torch.empty(shape, device=device, dtype=dtype)
            cache = Cache(make, bs, attn.num_heads, max_seq_len, attn.head_dim, writer, reader)
            shape_key = key
        cursor = 0
        active = True

    def disable():
        nonlocal active
        if cursor != len(plan):
            raise RuntimeError(f"LPD completed {cursor} of {len(plan)} scheduled steps")
        active = False

    def forward(x, input_pos, attn_mask=None, num_new_ctx=None, num_query_tokens=None, cache_start=None):
        nonlocal cursor
        if not active or cursor >= len(plan):
            raise RuntimeError("Enable the cache before a request and follow its scheduled steps")
        step = plan[cursor]
        if cache_start is not None and (type(cache_start) is not int or cache_start != step.past):
            raise ValueError(f"Step {cursor}: cache_start={cache_start!r}, expected {step.past}")
        b, n, width = x.shape
        if n != step.added + step.queries:
            raise RuntimeError(f"Step {cursor} expects {step.added + step.queries} rows, found {n}")
        # Check both boundaries: swapping c and g can leave the total row count unchanged.
        for name, supplied, expected in (("num_new_ctx", num_new_ctx, step.added),
                                         ("num_query_tokens", num_query_tokens, step.queries)):
            if supplied is not None and (type(supplied) is not int or supplied != expected):
                raise ValueError(f"Step {cursor}: {name}={supplied!r}, expected {expected}")
        if input_pos.ndim != 1 or input_pos.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"Step {cursor}: input_pos must be a one-dimensional integer tensor")
        pos_key = (cursor, str(input_pos.device), input_pos.dtype)
        if pos_key not in positions:
            positions[pos_key] = torch.arange(step.past, step.end, device=input_pos.device,
                                               dtype=input_pos.dtype)
        if not torch.equal(input_pos, positions[pos_key]):
            raise ValueError(f"Step {cursor}: expected consecutive positions [{step.past}, {step.end})")
        if b != shape_key[0] or x.device != cache.read[0].device:
            raise ValueError(f"Step {cursor}: input batch/device differs from enabled cache")
        if sharing:
            from mind_the_cache.cache.reductions import project_shared
            projected = project_shared(attn, x, step, current_orders.shape[0])
        elif table is None:
            projected = attn.qkv(x)
        else:
            # Every request pays for its positional gather. Only the weight-dependent
            # table itself is prepared once. Context still uses its ordinary projection.
            pos = current_orders[:, step.live-1:step.end-1]
            queries = table[pos]
            if b != current_orders.shape[0]:
                if b != 2 * current_orders.shape[0]:
                    raise ValueError("Unexpected classifier-free guidance batch")
                queries = torch.cat((queries, queries), dim=0)
            projected = torch.cat((attn.qkv(x[:, :step.added]), queries), dim=1)
        qkv = projected.reshape(b, n, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = attn.q_norm(q), attn.k_norm(k)
        if indexed_write:
            # Match the two writes per tensor used by Cache.append, changing only the index.
            for dest, src in zip(cache.read, (k, v)):
                dest[:, :, input_pos[:step.added]] = src[:, :, :step.added]
                dest[:, :, input_pos[step.added:]] = src[:, :, step.added:]
        elif cache_writer is not None:
            cache_writer(cache, step, k, v)
        else:
            cache.append(step, k, v)
        k, v = cache.visible(step)
        if sharing and first_mode == "shared_attention":
            from mind_the_cache.cache.reductions import shared_attention
            out = shared_attention(q, k, v, step, masks[cursor], current_orders.shape[0], query_only)
        elif query_only:
            out = torch.nn.functional.scaled_dot_product_attention(q[:, :, step.added:], k, v)
        elif registered_reader is not None:
            out = registered_reader(q, k, v, attn_mask=masks[cursor], dropout_p=0.0,
                                    num_new_ctx=step.added, num_query_tokens=step.queries)
        elif flex is not None:
            op, block_masks = flex
            out = op(q,k,v,block_mask=block_masks[cursor])
        else:
            method = reader_plan[cursor] if reader_plan is not None else kind
            out = read_attention(torch.nn.functional.scaled_dot_product_attention, torch.cat, method,
                                 q, k, v, step, masks[cursor])
        if observe:
            observe(cursor, step, k, v)
        cursor += 1
        return attn.proj_drop(attn.proj(out.transpose(1, 2).reshape(b, step.queries if query_only else n, width)))
    return enable, disable, forward


@contextmanager
def install(torch, model, plan, masks, cell, observer=None, orders=None, flex_options=None,
            observe_all=False, first_mode=None, last_queries=False, reader_plan=None,
            indexed_write=False, unified_reader=False, cache_writer=None):
    if not plan or len(masks) != len(plan):
        raise ValueError("One attention mask is required per scheduled step")
    if first_mode not in (None, "lookup", "projection", "shared_attention"):
        raise ValueError("Unsupported first-block reduction")
    if (first_mode or last_queries or cell == TABLE_CELL) and model.training:
        raise ValueError("First/last-block reductions require an evaluation-mode model")
    if reader_plan is not None:
        reader_plan = tuple(reader_plan)
        if len(reader_plan) != len(plan) or any(k not in ("masked", "two") for k in reader_plan) or cell[:1] != cell[1:2]:
            raise ValueError("Reader plan requires a fixed native layout and one method per step")
        if sum(a != b for a, b in zip(reader_plan, reader_plan[1:])) > 1:
            raise ValueError("Reader plan may switch at most once per request")
    if cell == "released" and (first_mode or last_queries or reader_plan is not None):
        raise ValueError("Use a native extension comparator for model reductions")
    if indexed_write and cell != "HH-masked":
        raise ValueError("The indexed-write control requires native head-major storage")
    registered_reader = None
    if unified_reader:
        from mind_the_cache.attention.registry import HAS_TRITON, get_attn_fn
        if not HAS_TRITON or not masks[0].is_cuda:
            raise ValueError("The unified reader requires CUDA and Triton")
        registered_reader = get_attn_fn("split_cq_qq_unified_fixed")
    with ExitStack() as stack:
        request = {"number": 0}
        def bind(orders, guided, shared_histories):
            if type(guided) is not bool or type(shared_histories) is not bool:
                raise ValueError("Request guidance/history contracts must be booleans")
            if orders is None or orders.ndim != 2 or orders.dtype != torch.long or orders.shape[1] != model.seq_len:
                raise ValueError("Request orders must contain one complete spatial permutation per image")
            expected = torch.arange(model.seq_len, device=orders.device).expand_as(orders)
            if not torch.equal(orders.sort(dim=1).values, expected):
                raise ValueError("Request orders are not spatial permutations")
            request.update(number=request["number"] + 1, orders=orders, guided=guided,
                           shared_histories=shared_histories)
        override(stack, model, "_lpd_bind_request", bind)
        original_sample = model.sample_tokens
        sample_signature = inspect.signature(original_sample)
        def sample_request(*args, **kwargs):
            supplied = sample_signature.bind(*args, **kwargs)
            supplied.apply_defaults()
            bind(supplied.arguments["orders"], supplied.arguments["cfg"] != 1.0, True)
            return original_sample(*args, **kwargs)
        override(stack, model, "sample_tokens", sample_request)
        table = None
        flex = None
        validate_table = None
        if cell == FLEX_CELL:
            if flex_options is None:
                raise ValueError("FlexAttention masks and reader must be prepared")
            flex, cell = flex_options, "HH-masked"
        if cell == TABLE_CELL or first_mode == "lookup":
            first_mode = "lookup"
            positions = model.mask_token + model.pos_embed[:, 1:]
            first = model.blocks[0]
            table = first.attn.qkv(first.norm1(model.z_proj_ln(positions)))[0]
            def signature():
                current = (model.mask_token, model.pos_embed, *model.z_proj_ln.parameters(),
                           *first.norm1.parameters(), *first.attn.qkv.parameters())
                if any(p.is_inference() for p in current):
                    raise ValueError("Positional QKV table is stale or unversioned; create parameters outside inference_mode and reinstall")
                return tuple((id(p), p._version, tuple(p.shape), p.dtype, str(p.device)) for p in current)
            table_key = signature()
            def validate_table(device, dtype):
                if signature() != table_key or table.dtype != dtype or table.device != torch.device(device):
                    raise ValueError("Positional QKV table is stale; reinstall after weight, grid, dtype or device changes")
            cell = "HH-masked"
        for index, block in enumerate(model.blocks):
            attn = block.attn
            watch = None
            if observer and (observe_all or index in (0, len(model.blocks)-1)):
                def watch(i, s, k, v, layer=index):
                    observer(layer, i, s, k, v)
            if cell == "released":
                if watch:
                    def trace(orig, layer_attn, callback):
                        cursor = 0
                        def enable(original, *args, **kwargs):
                            nonlocal cursor
                            cursor = 0
                            return original(*args, **kwargs)
                        def call(*args, **kwargs):
                            nonlocal cursor
                            out = orig(*args, **kwargs)
                            st = plan[cursor]
                            callback(cursor, st, layer_attn.k_cache, layer_attn.v_cache)
                            cursor += 1
                            return out
                        original_enable = layer_attn.enable_kv_cache
                        override(stack, layer_attn, "enable_kv_cache",
                                 lambda *args, **kwargs: enable(original_enable, *args, **kwargs))
                        return call
                    override(stack, attn, "forward_inference", trace(attn.forward_inference, attn, watch))
            else:
                funcs = candidate_attention(torch, attn, plan, masks, cell, watch,
                                            table if index == 0 else None, orders, flex,
                                            validate_table if index == 0 else None,
                                            request, first_mode if index == 0 else None,
                                            last_queries and index == len(model.blocks)-1, reader_plan,
                                            indexed_write, registered_reader, cache_writer)
                for name, fn in zip(("enable_kv_cache","disable_kv_cache","forward_inference"), funcs):
                    override(stack, attn, name, fn)
                if last_queries and index == len(model.blocks)-1:
                    from mind_the_cache.cache.reductions import scheduled_last_block
                    override(stack, block, "forward_inference", scheduled_last_block(block))
        yield


def branch_rows(n, batch):
    rows = {0, batch-1}
    if n == 2*batch:
        rows.update({batch, n-1})
    return sorted(rows)


def parity(torch, module, model, plan, masks, orders, sample_tokens, cell, batch, ref=None,
           logit_atol=0.15, cache_atol=0.08, rtol=0.02, flex_options=None, install_options=None):
    data = {"tensors": {}, "tokens": []} if ref is None else ref
    errors = {"logits": 0.0, "cache": 0.0}
    failed = []
    visited = set()
    def compare(key, tensor, category):
        actual = tensor.detach().float().cpu()
        visited.add(key)
        if ref is None:
            if not torch.isfinite(actual).all():
                raise ValueError("Nonfinite reference tensor: " + str(key))
            data["tensors"][key] = actual
            return
        expected = data["tensors"][key]
        delta = (actual - expected).abs()
        maxerr = delta.max().item()
        if not torch.isfinite(delta).all():
            failed.append(str(key))
            return
        errors[category] = max(errors[category], maxerr)
        tol = logit_atol if category == "logits" else cache_atol
        if not torch.allclose(actual, expected, atol=tol, rtol=rtol):
            failed.append(str(key))

    def observer(layer, i, step, k, v):
        points = sorted({0, max(0,step.past-1), step.past, step.live-1})
        # Sample every head at the old/new cache boundary in both guidance branches.
        for name, a in (("k",k),("v",v)):
            view = a[branch_rows(a.shape[0], batch), :, :step.live, :]
            compare((layer,i,name), view[:, :, points], "cache")

    head_step = 0
    def logit_hook(_, inputs, logits):
        nonlocal head_step
        compare(("head",head_step), logits[branch_rows(logits.shape[0],batch)], "logits")
        head_step += 1
    sample = module.sample
    step_no = 0
    def force(logits, *args, **kwargs):
        nonlocal step_no
        compare(("guided", step_no), logits, "logits")
        if ref is None:
            ids, probs = sample(logits, *args, **kwargs)
            data["tokens"].append(ids.detach().cpu())
        else:
            ids, probs = data["tokens"][step_no].to(logits.device), None
        step_no += 1
        return ids, probs
    options = dict(variant_options(cell), **(install_options or {}))
    with install(torch, model, plan, masks, observer=observer, orders=orders, flex_options=flex_options,
                 observe_all=True, **options), ExitStack() as stack:
        stack.callback(model.head.register_forward_hook(logit_hook).remove)
        override(stack, module, "sample", force)
        sample_tokens()
    if step_no != len(plan) or head_step != len(plan) or (ref is not None and visited != set(ref["tensors"])):
        raise RuntimeError("Incomplete parity trace")
    return data, dict(passed=not failed, max_abs=errors, failed_checks=failed,
                      tensors_checked=len(visited), steps=step_no)
