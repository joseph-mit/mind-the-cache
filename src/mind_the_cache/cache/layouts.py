"""Physical cache layouts and the two attention readers compared in the cache study.

H is head-major storage ``[batch, heads, rows, dim]`` and N is token-major storage
``[batch, rows, heads, dim]``. Both are exposed as ``[batch, heads, rows, dim]`` views,
so readers never see the difference. A cell such as ``HN-masked`` names the writer
layout, the reader layout and the reader.
"""


def new_pair(make, batch, heads, capacity, dim, layout):
    if layout == "H":
        return tuple(make((batch, heads, capacity, dim)) for _ in range(2))
    if layout == "N":
        return tuple(make((batch, capacity, heads, dim)).swapaxes(1, 2) for _ in range(2))
    raise ValueError(f"Unknown layout {layout}")


class Cache:
    def __init__(self, make, batch, heads, capacity, dim, writer, reader):
        self.write = new_pair(make, batch, heads, capacity, dim, writer)
        self.read = self.write if reader == writer else new_pair(make, batch, heads, capacity, dim, reader)

    def append(self, step, k, v):
        # A mismatch materializes only the newly committed rows in the reader layout.
        for dest, src in zip(self.write, (k, v)):
            dest[:, :, step.past:step.live] = src[:, :, :step.added]
        if self.read is not self.write:
            self.adapt(step)
        for dest, src in zip(self.read, (k, v)):
            dest[:, :, step.live:step.end] = src[:, :, step.added:]

    def adapt(self, step):
        for dest, src in zip(self.read, self.write):
            dest[:, :, step.past:step.live] = src[:, :, step.past:step.live]

    def visible(self, step):
        return tuple(arr[:, :, :step.end] for arr in self.read)


def read_attention(attend, cat, kind, q, k, v, step, mask):
    if kind == "masked":
        return attend(q, k, v, mask)
    if kind != "two":
        raise ValueError(f"Unknown attention reader {kind}")
    ctx = attend(q[:, :, :step.added], k[:, :, :step.live], v[:, :, :step.live], None)
    pos = attend(q[:, :, step.added:], k, v, None)
    return cat((ctx, pos), 2)


NATIVE = tuple(layout + layout + "-" + kind for kind in ("masked", "two") for layout in "HN")
CELLS = tuple(w + r + "-" + kind for kind in ("masked", "two") for w in "HN" for r in "HN")


def unpack(cell):
    if cell not in CELLS:
        raise ValueError(f"Expected one of {CELLS}")
    return cell[0], cell[1], cell[3:]
