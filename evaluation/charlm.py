# -*- coding: utf-8 -*-
"""Character n-gram language model with interpolated Kneser-Ney smoothing -- our own
implementation (training + querying), used for shallow fusion in CTC beam search.

Training is vectorised with numpy: every n-gram of order <= N is hashed into one int64 key
(base 256, one "digit" per character code), counted with np.unique, and turned into
interpolated-KN probabilities stored ARPA-style -- log P(w | h) for every kept n-gram and a log
back-off weight for every kept history. Querying walks from the longest context down:
    P(w | h) = P_n(w | h)                        if the n-gram (h, w) is stored
             = bow(h) * P(w | h[1:])             otherwise (bow = 1 if h is unseen)
Interpolated KN (Chen & Goodman 1999): the top order uses raw counts, lower orders use
continuation counts N1+(. g); one absolute discount per order, D = n1 / (n1 + 2 n2).

Lines are left-padded with N-1 <s> symbols, so the first characters of a line have context and
every lower-order n-gram has a left extension. Saved as .npz (plain arrays, no pickle).
"""

import functools
import math
import re
import unicodedata

import numpy as np

B = 256                      # key base: one byte per character code
DICT_MAX = 2_000_000         # tables up to this size become Python dicts (fast); larger stay arrays


class _Table:
    """key -> value lookup over sorted int64 keys: a dict for small tables, binary search else."""

    def __init__(self, keys, vals, as_dict):
        self.d = dict(zip(keys.tolist(), vals.tolist())) if as_dict else None
        self.k, self.v = keys, vals

    def get(self, key, default=None):
        if self.d is not None:
            return self.d.get(key, default)
        i = int(np.searchsorted(self.k, key))
        return float(self.v[i]) if i < len(self.k) and int(self.k[i]) == key else default

    def __len__(self):
        return len(self.k)
BOS = 255                    # <s> code; real characters are 1..len(alphabet)


# ---- text normalisation shared by training and decoding ------------------------------------
_MAP = str.maketrans({"״": '"', "׳": "'", "־": "-", "–": "-", "—": "-", "‒": "-", "―": "-",
                      "“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", " ": " "})
_NIQQUD = re.compile(r"[֑-ׇ]")


def normalize(text: str) -> str:
    """NFC, Hebrew points and cantillation removed, gershayim/geresh/maqaf/typographic quotes and
    dashes mapped to ASCII, whitespace collapsed."""
    t = _NIQQUD.sub("", unicodedata.normalize("NFC", text)).translate(_MAP)
    return re.sub(r"\s+", " ", t).strip()


class CharKN:
    def __init__(self, alphabet: str, order: int, logp: list, bow: list):
        self.alphabet, self.N = alphabet, order
        self.code = {c: i + 1 for i, c in enumerate(alphabet)}
        # per order n (index n-1): sorted keys + values (compact); small orders also as dicts
        self._arr_p = [(np.asarray(k, np.int64), np.asarray(v, np.float32)) for k, v in logp]
        self._arr_b = [(np.asarray(k, np.int64), np.asarray(v, np.float32)) for k, v in bow]
        self.logp = [_Table(k, v, as_dict=len(k) <= DICT_MAX) for k, v in self._arr_p]
        self.bow = [_Table(k, v, as_dict=len(k) <= DICT_MAX) for k, v in self._arr_b]
        # never-seen character: the unigram level's share for unseen symbols, spread uniformly
        self.unk = (float(self._arr_b[0][1][0]) if len(self._arr_b[0][1]) else 0.0) - math.log(max(1, len(alphabet)))

    # ---- querying ------------------------------------------------------------------------
    def logprob(self, context: str, char: str) -> float:
        """ln P(char | context); `context` is the text so far (any length)."""
        return self._lp(context[-(self.N - 1):] if self.N > 1 else "", char)

    @functools.lru_cache(maxsize=200_000)
    def _lp(self, ctx: str, char: str) -> float:
        w = self.code.get(char)
        if w is None:
            return self.unk
        codes = [self.code.get(c, 0) for c in ctx]
        if 0 in codes:                                   # unknown char: context restarts after it
            codes = codes[len(codes) - codes[::-1].index(0):]
        codes = [BOS] * (self.N - 1 - len(codes)) + codes
        acc = 0.0
        for n in range(self.N, 0, -1):                   # longest context first
            h = codes[len(codes) - (n - 1):] if n > 1 else []
            hk = 0
            for c in h:
                hk = hk * B + c
            gk = hk * B + w
            lp = self.logp[n - 1].get(gk)
            if lp is not None:
                return acc + lp
            if n > 1:
                acc += self.bow[n - 1].get(hk, 0.0)
        return acc + self.unk                            # acc already holds every bow on the way down

    # ---- persistence ---------------------------------------------------------------------
    def save(self, path):
        arrs = {"alphabet": np.array(self.alphabet), "order": np.array(self.N)}
        for n in range(self.N):
            for name, (k, v) in (("p", self._arr_p[n]), ("b", self._arr_b[n])):
                arrs[f"{name}{n+1}_k"], arrs[f"{name}{n+1}_v"] = k, v
        np.savez_compressed(path, **arrs)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        N = int(z["order"])
        return cls(str(z["alphabet"]), N,
                   [(z[f"p{n}_k"], z[f"p{n}_v"]) for n in range(1, N + 1)],
                   [(z[f"b{n}_k"], z[f"b{n}_v"]) for n in range(1, N + 1)])


# ---- training ------------------------------------------------------------------------------
def _encode(lines, code, N):
    """-> one int16 array: each line = (N-1) x <s> + its codes, lines separated by 0."""
    parts = []
    pad = [BOS] * (N - 1)
    for ln in lines:
        parts.append(np.array(pad + [code[c] for c in ln] + [0], np.int64))
    return np.concatenate(parts) if parts else np.zeros(0, np.int64)


def _count(arr, n):
    """Unique n-gram keys (no separator inside, not ending in <s>) with their counts."""
    L = len(arr) - n + 1
    if L <= 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    key = np.zeros(L, np.int64); ok = np.ones(L, bool)
    for j in range(n):
        seg = arr[j:j + L]
        key = key * B + seg; ok &= seg != 0
    ok &= arr[n - 1:n - 1 + L] != BOS                 # never predict <s>
    return np.unique(key[ok], return_counts=True)


def train(lines, alphabet: str, order: int = 6, prune_min=(1, 1, 1, 2, 2, 2), chunk_chars=8_000_000, log=print):
    code = {c: i + 1 for i, c in enumerate(alphabet)}
    assert len(alphabet) < BOS
    # 1. raw counts per order, chunked, merged
    raw = [None] * order
    buf, size = [], 0
    def flush():
        arr = _encode(buf, code, order)
        for n in range(1, order + 1):
            k, c = _count(arr, n)
            if raw[n - 1] is None:
                raw[n - 1] = (k, c)
            else:
                kk = np.concatenate([raw[n - 1][0], k]); cc = np.concatenate([raw[n - 1][1], c])
                u, inv = np.unique(kk, return_inverse=True)
                raw[n - 1] = (u, np.bincount(inv, weights=cc).astype(np.int64))
    for ln in lines:
        buf.append(ln); size += len(ln)
        if size >= chunk_chars:
            flush(); buf, size = [], 0; log(f"  counted ... {len(raw[-1][0]):,} distinct {order}-grams")
    if buf:
        flush()
    # 2. KN "counts": raw at the top order, continuation counts below
    a = [None] * order
    a[order - 1] = raw[order - 1]
    for n in range(order - 1, 0, -1):
        k_up = raw[n][0]                               # distinct (n+1)-grams
        suf = k_up % (B ** n)                           # drop their first character
        u, c = np.unique(suf, return_counts=True)
        a[n - 1] = (u, c.astype(np.int64))
    # 3. interpolated KN probabilities, lowest order first
    V = len(alphabet)
    logp, bow = [], []
    P_prev = None                                       # (sorted keys, probs) of order n-1
    for n in range(1, order + 1):
        k, c = a[n - 1]
        n1, n2 = int((c == 1).sum()), int((c == 2).sum())
        D = n1 / (n1 + 2 * n2) if n1 + 2 * n2 > 0 else 0.5
        hist = k // B
        hu, hinv = np.unique(hist, return_inverse=True)
        denom = np.bincount(hinv, weights=c)
        nfollow = np.bincount(hinv)
        bw = D * nfollow / denom                        # interpolation weight per history
        if n == 1:
            lower = np.full(len(k), 1.0 / V)
        else:
            idx = np.searchsorted(P_prev[0], k % (B ** (n - 1)))
            lower = P_prev[1][idx]
        p = np.maximum(c - D, 0) / denom[hinv] + bw[hinv] * lower
        P_prev = (k, p)
        keep = c >= prune_min[n - 1]
        logp.append((k[keep], np.log(p[keep]).astype(np.float32)))
        hk = hu if n > 1 else np.array([0], np.int64)
        bow.append((hk, np.log(bw).astype(np.float32) if n > 1 else np.log(bw[:1]).astype(np.float32)))
        log(f"  order {n}: D={D:.3f} | {len(k):,} n-grams ({int(keep.sum()):,} kept) | {len(hu):,} histories")
    return CharKN(alphabet, order, logp, bow)
