# Einsum on sparse latticed tensors, a restricted case

A sparse latticed tensor keeps a small dense tensor, `physical`, and places its entries on a lattice of a larger virtual tensor: `virtual_index = basis @ physical_index + offset`. The idea is proposed in [subclass_zoo#54](https://github.com/albanD/subclass_zoo/issues/54). This page computes the einsum of two such tensors on the physical data, for one case only: each row of `basis` has exactly one nonzero entry. It is a prototype, not a general implementation.

Save the two modules at the end of the page as `lattice.py` and `boxes.py`.

## Step 1: a diagonal matrix times a dense one

A diagonal matrix needs only its four values: both virtual axes follow the same physical axis.

```python
import torch
from lattice import Lattice, einsum

d = Lattice(torch.tensor([1.0, 2.0, 3.0, 4.0]), [[1], [1]], [0, 0], (4, 4))
m = Lattice.from_dense(torch.arange(1.0, 13.0).reshape(4, 3))
r = einsum("ij,jk->ik", d, m)
print(torch.equal(r.to_dense(), d.to_dense() @ m.to_dense()), tuple(r.physical.shape))
```

It prints `True (4, 3)`.

## Step 2: two lattices with different steps

The first diagonal has entries every 2 positions, the second every 3. Their product can only have entries every 6.

```python
import torch
from lattice import Lattice, einsum

a = Lattice(torch.arange(1.0, 7.0), [[2], [2]], [0, 0], (12, 12))
b = Lattice(torch.arange(1.0, 5.0), [[3], [3]], [0, 0], (12, 12))
r = einsum("ij,jk->ik", a, b)
print(r.basis.tolist(), r.physical.tolist())
```

It prints `[[6], [6]] [1.0, 12.0]`: two values instead of a 12 by 12 matrix.

## Step 3: a repeated letter in the output

A lattice can express an output such as `iik`, which `torch.einsum` does not accept.

```python
import torch
from lattice import Lattice, einsum

a = Lattice.from_dense(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
b = Lattice.from_dense(torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
r = einsum("ij,jk->iik", a, b)
print(tuple(r.physical.shape), r.basis.tolist())
```

It prints `(2, 2) [[1, 0], [1, 0], [0, 1]]`.

## Step 4: elementwise product of strided blocks

For two blocks with positive steps, the common positions can be computed without listing them, with a greatest common divisor and a modular inverse.

```python
import torch
from boxes import StridedBox, multiply

a = StridedBox(0, 2, 0, 2, torch.full((3, 3), 5.0))
b = StridedBox(0, 3, 0, 3, torch.full((2, 2), 2.0))
p = multiply(a, b)
print(p.r0, p.rs, p.data.tolist())
```

It prints `0 6 [[10.0]]`.

## Tests

Each result was compared with the dense computation, `torch` 2.12 on CPU.

| Test | Cases | Differences |
|---|---:|---:|
| `einsum`, random lattices that rarely meet | 20,000 | 0 |
| `einsum`, random lattices that often meet (15,698 with a result that is not zero) | 20,000 | 0 |
| `multiply`, random pairs of strided blocks | 20,000 | 0 |

The random equations include a scalar output, a shared letter kept in the output, a repeated output letter and steps of either sign.

## Details

### How `einsum` works

Every letter that appears in both inputs is one equation `b1*x + o1 = b2*y + o2` between a physical axis of each operand. Positions outside the virtual shape are dropped first. Axes linked by equations form a group, and the solutions of a group are equally spaced, so each group becomes one physical axis of the result. The two physical tensors are indexed by these solutions and passed to `torch.einsum`. When nothing meets, the result has size zero and its dense form is all zeros.

### Limits

- Each row of `basis` must have exactly one nonzero entry, and each column at least one. The block diagonal matrix of the proposal, with `basis = [[2, 1, 0], [2, 0, 1]]`, is rejected with `ValueError`: it needs the solution of a system of integer equations.
- A letter cannot be repeated inside one input.
- Two operands only.
- `einsum` lists the positions of each physical axis, so its cost grows with the physical sizes, and it copies the selected entries.
- Time and memory against the dense computation are not measured. GPU and autograd are not tested.

### `lattice.py`

```python
"""Einsum of two lattice tensors, restricted to one nonzero per row of the basis."""
import torch


class Lattice:
    """A dense ``physical`` tensor placed at ``basis @ index + offset`` inside ``shape``.

    Every row of ``basis`` has exactly one nonzero entry and every column at
    least one, so each virtual axis follows one physical axis.
    """

    def __init__(self, physical, basis, offset, shape):
        self.physical = physical
        self.shape = tuple(shape)
        self.basis = torch.as_tensor(basis, dtype=torch.int64).reshape(len(self.shape), physical.ndim)
        self.offset = torch.as_tensor(offset, dtype=torch.int64).reshape(len(self.shape))
        nonzero = self.basis != 0
        if not (nonzero.sum(1) == 1).all() or not nonzero.any(0).all():
            raise ValueError("each row of basis needs one nonzero entry and each column at least one")

    @classmethod
    def from_dense(cls, t):
        return cls(t, torch.eye(t.ndim, dtype=torch.int64), [0] * t.ndim, t.shape)

    def row(self, r):
        p = int(self.basis[r].nonzero()[0, 0])
        return p, int(self.basis[r, p]), int(self.offset[r])

    def to_dense(self):
        if not self.shape:
            return self.physical.clone()
        out = torch.zeros(self.shape, dtype=self.physical.dtype)
        if self.physical.numel() == 0:
            return out
        grid = torch.cartesian_prod(*[torch.arange(s) for s in self.physical.shape])
        grid = grid.reshape(self.physical.numel(), self.physical.ndim)
        v = grid @ self.basis.T + self.offset
        ok = ((v >= 0) & (v < torch.tensor(self.shape))).all(1)
        out[tuple(v[ok].T)] = self.physical[tuple(grid[ok].T)]
        return out


def einsum(eq, t1, t2):
    """``torch.einsum`` on two ``Lattice`` operands, computed on the physical tensors.

    An output letter may be repeated. A letter may not be repeated inside one
    input.
    """
    lhs, rhs = eq.replace(" ", "").split("->")
    ins = lhs.split(",")
    ops = (t1, t2)
    size, uses, allowed = {}, {}, {}
    for k, (t, letters) in enumerate(zip(ops, ins)):
        if len(letters) != len(t.shape) or len(set(letters)) != len(letters):
            raise ValueError(f"bad subscripts {letters!r} for shape {t.shape}")
        for p in range(t.physical.ndim):
            allowed[k, p] = torch.arange(t.physical.shape[p])
        for r, c in enumerate(letters):
            if size.setdefault(c, t.shape[r]) != t.shape[r]:
                raise ValueError(f"size mismatch for {c!r}")
            p, b, o = t.row(r)
            uses.setdefault(c, []).append(((k, p), b, o))
            v = b * allowed[k, p] + o
            allowed[k, p] = allowed[k, p][(v >= 0) & (v < t.shape[r])]

    links = [u for u in uses.values() if len(u) == 2]
    comps, comp_of = [], {}
    for start in allowed:
        if start in comp_of:
            continue
        table = {start: allowed[start]}
        todo = list(links)
        while True:
            hit = next((l for l in todo if l[0][0] in table or l[1][0] in table), None)
            if hit is None:
                break
            todo.remove(hit)
            (u, bu, ou), (w, bw, ow) = hit if hit[0][0] in table else hit[::-1]
            v = bu * table[u] + ou
            if w in table:
                keep = v == bw * table[w] + ow
            else:
                x = torch.div(v - ow, bw, rounding_mode="floor")
                keep = (bw * x + ow == v) & torch.isin(x, allowed[w])
                table[w] = x
            table = {name: values[keep] for name, values in table.items()}
        links = todo
        for name in table:
            comp_of[name] = len(comps)
        comps.append(table)

    subs, parts = [], []
    for k, t in enumerate(ops):
        mine = list(dict.fromkeys(comp_of[k, p] for p in range(t.physical.ndim)))
        index = []
        for p in range(t.physical.ndim):
            shape = [1] * len(mine)
            shape[mine.index(comp_of[k, p])] = -1
            index.append(comps[comp_of[k, p]][k, p].reshape(shape))
        parts.append(t.physical[tuple(index)] if index else t.physical)
        subs.append(mine)

    out = list(dict.fromkeys(comp_of[uses[c][0][0]] for c in rhs))
    sym = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    word = lambda ids: "".join(sym[i] for i in ids)
    phys = torch.einsum(f"{word(subs[0])},{word(subs[1])}->{word(out)}", *parts)

    basis = torch.zeros(len(rhs), len(out), dtype=torch.int64)
    offset = [0] * len(rhs)
    for r, c in enumerate(rhs):
        name, b, o = uses[c][0]
        x = comps[comp_of[name]][name]
        step = int(x[1] - x[0]) if len(x) > 1 else 1
        basis[r, out.index(comp_of[name])] = b * step
        offset[r] = b * (int(x[0]) if len(x) else 0) + o
    return Lattice(phys, basis, offset, [size[c] for c in rhs])
```

### `boxes.py`

```python
"""Elementwise product of two strided 2D blocks, by modular arithmetic."""
import math

import torch


def intersect(b1, o1, n1, b2, o2, n2):
    """Where ``b1*i + o1 == b2*j + o2`` with positive strides, ``0 <= i < n1``, ``0 <= j < n2``."""
    g = math.gcd(b1, b2)
    diff = o2 - o1
    if diff % g:
        return None
    m1, m2 = b1 // g, b2 // g
    i0 = (diff // g) * pow(m1, -1, m2) % m2
    j0 = (b1 * i0 - diff) // b2
    lo = max(-(i0 // m2), -(j0 // m1))
    hi = min((n1 - 1 - i0) // m2, (n2 - 1 - j0) // m1)
    if lo > hi:
        return None
    count = hi - lo + 1
    i = torch.arange(count) * m2 + i0 + lo * m2
    j = torch.arange(count) * m1 + j0 + lo * m1
    return b1 * m2, b1 * int(i[0]) + o1, i, j


class StridedBox:
    """A block of values on rows ``r0 + k*rs`` and columns ``c0 + l*cs``."""

    def __init__(self, r0, rs, c0, cs, data):
        self.r0, self.rs, self.c0, self.cs, self.data = r0, rs, c0, cs, data

    def to_dense(self, shape):
        out = torch.zeros(shape, dtype=self.data.dtype)
        n, m = self.data.shape
        out[self.r0 : self.r0 + n * self.rs : self.rs, self.c0 : self.c0 + m * self.cs : self.cs] = self.data
        return out


def multiply(a, b):
    """The elementwise product as a ``StridedBox``, or ``None`` when the blocks do not meet."""
    r = intersect(a.rs, a.r0, a.data.shape[0], b.rs, b.r0, b.data.shape[0])
    c = intersect(a.cs, a.c0, a.data.shape[1], b.cs, b.c0, b.data.shape[1])
    if r is None or c is None:
        return None
    data = a.data[r[2]][:, c[2]] * b.data[r[3]][:, c[3]]
    return StridedBox(r[1], r[0], c[1], c[0], data)
```

### References

- Proposal "Sparse Latticed Tensors": <https://github.com/albanD/subclass_zoo/issues/54>
