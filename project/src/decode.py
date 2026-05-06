import math
import random
import time

EPS = 1e-12
cache = None


def load_model():
    global cache
    if cache is not None:
        return cache

    with open("data/alphabet.csv", "r") as f:
        alphabet = f.read().strip("\n").split(",")

    with open("data/letter_probabilities.csv", "r") as f:
        P = [float(x) for x in f.read().strip().split(",")]

    with open("data/letter_transition_matrix.csv", "r") as f:
        M = []
        for line in f:
            line = line.strip()
            if line:
                M.append([float(x) for x in line.split(",")])

    index = {c: i for i, c in enumerate(alphabet)}
    m = len(alphabet)

    space = index.get(" ")
    period = index.get(".")
    letters = set(index[c] for c in alphabet if c not in {" ", "."})

    first = [math.log(max(P[i], EPS)) for i in range(m)]
    for i in range(m):
        if i not in letters:
            first[i] -= 25.0

    pair = [[0.0] * m for _ in range(m)]
    for prev in range(m):
        for curr in range(m):
            val = math.log(max(M[curr][prev], EPS))

            if prev == space and curr not in letters:
                val -= 25.0
            if prev == period and curr != space:
                val -= 25.0
            if curr == period and prev not in letters:
                val -= 25.0

            pair[prev][curr] = val

    cache = alphabet, index, first, pair
    return cache

def as_bool(x):
    return str(x).lower() == "true"


def random_perm(m, rng):
    perm = list(range(m))
    rng.shuffle(perm)
    return perm


def random_pair(m, rng):
    a = rng.randrange(m)
    b = rng.randrange(m - 1)
    if b >= a:
        b += 1
    return a, b


def make_positions(cipher_idx, m):
    positions = [[] for _ in range(m)]
    for i, c in enumerate(cipher_idx):
        positions[c].append(i)
    return positions


def decode_single_indices(cipher_idx, perm):
    return [perm[c] for c in cipher_idx]


def decode_break_indices(cipher_idx, perm1, perm2, b):
    return [perm1[c] if i < b else perm2[c] for i, c in enumerate(cipher_idx)]


def indices_to_text(decoded_idx, alphabet):
    return "".join(alphabet[i] for i in decoded_idx)


def score_indices(decoded_idx, first, pair):
    if not decoded_idx:
        return 0.0

    total = first[decoded_idx[0]]
    for i in range(1, len(decoded_idx)):
        total += pair[decoded_idx[i - 1]][decoded_idx[i]]
    return total


def local_delta(decoded, changed_positions, new_value, first, pair):
    n = len(decoded)
    changed = set(changed_positions)

    if not changed:
        return 0.0

    old_score = 0.0
    new_score = 0.0

    if 0 in changed:
        old_score += first[decoded[0]]
        new_score += first[new_value(0)]

    edges = set()
    for p in changed:
        if p > 0:
            edges.add(p)
        if p + 1 < n:
            edges.add(p + 1)

    for e in edges:
        old_score += pair[decoded[e - 1]][decoded[e]]
        new_score += pair[new_value(e - 1)][new_value(e)]

    return new_score - old_score


def accept(new_score, old_score, rng, temperature):
    if new_score >= old_score:
        return True
    return math.log(max(rng.random(), EPS)) < (new_score - old_score) / temperature


def single_iters(n):
    if n < 250:
        return 22000
    if n < 700:
        return 18000
    if n < 1300:
        return 15000
    return 12000


def joint_iters(n):
    if n < 250:
        return 30000
    if n < 700:
        return 25000
    if n < 1300:
        return 21000
    return 17000


def mcmc_single(cipher_idx, rng, iterations=None, initial_perm=None, deadline=None):
    alphabet, index, first, pair = load_model()
    m = len(alphabet)
    positions = make_positions(cipher_idx, m)

    if iterations is None:
        iterations = single_iters(len(cipher_idx))

    perm = initial_perm.copy() if initial_perm is not None else random_perm(m, rng)
    decoded = decode_single_indices(cipher_idx, perm)
    score = score_indices(decoded, first, pair)

    best_perm = perm.copy()
    best_score = score

    for t in range(iterations):
        if deadline is not None and (t & 1023) == 0 and time.perf_counter() > deadline:
            break

        a, b = random_pair(m, rng)
        old_a = perm[a]
        old_b = perm[b]
        changed = positions[a] + positions[b]

        def new_value(k):
            c = cipher_idx[k]
            if c == a:
                return old_b
            if c == b:
                return old_a
            return decoded[k]

        temperature = 1.7 if t < iterations // 4 else 1.0
        new_score = score + local_delta(decoded, changed, new_value, first, pair)

        if accept(new_score, score, rng, temperature):
            perm[a], perm[b] = perm[b], perm[a]

            for k in changed:
                decoded[k] = perm[cipher_idx[k]]

            score = new_score

            if score > best_score:
                best_score = score
                best_perm = perm.copy()

    return best_perm, best_score


def mcmc_single_restarts(cipher_idx, rng, deadline=None):
    alphabet, index, first, pair = load_model()
    n = len(cipher_idx)

    if n < 250:
        restarts = 4
    elif n < 900:
        restarts = 3
    else:
        restarts = 2

    best_perm = random_perm(len(alphabet), rng)
    best_score = score_indices(decode_single_indices(cipher_idx, best_perm), first, pair)

    base_iters = max(2500, single_iters(n) // restarts)

    for i in range(restarts):
        if deadline is not None and time.perf_counter() > deadline:
            break

        perm, score = mcmc_single(cipher_idx, rng, base_iters, deadline=deadline)

        if score > best_score:
            best_perm = perm
            best_score = score

    return best_perm, best_score


def propose_breakpoint(b, n, rng):
    if rng.random() < 0.86:
        radius = max(3, n // 45)
        delta = rng.randint(-radius, radius)
        if delta == 0:
            delta = 1
        return max(0, min(n, b + delta))

    return rng.randint(0, n)


def breakpoint_changed_positions(old_b, new_b):
    if old_b == new_b:
        return []
    lo = min(old_b, new_b)
    hi = max(old_b, new_b)
    return list(range(lo, hi))


def mcmc_joint_breakpoint(cipher_idx, rng, initial_perm=None, deadline=None):
    alphabet, index, first, pair = load_model()
    m = len(alphabet)
    n = len(cipher_idx)
    positions = make_positions(cipher_idx, m)

    if initial_perm is None:
        initial_perm = random_perm(m, rng)

    perm1 = initial_perm.copy()
    perm2 = initial_perm.copy()
    b = n // 2

    decoded = decode_break_indices(cipher_idx, perm1, perm2, b)
    score = score_indices(decoded, first, pair)

    best_perm1 = perm1.copy()
    best_perm2 = perm2.copy()
    best_b = b
    best_score = score

    iterations = joint_iters(n)

    for t in range(iterations):
        if deadline is not None and (t & 1023) == 0 and time.perf_counter() > deadline:
            break

        move = rng.random()
        b_new = b
        swap1 = None
        swap2 = None
        changed = []

        if move < 0.42 and b > 0:
            a, c = random_pair(m, rng)
            swap1 = (a, c)

            for k in positions[a]:
                if k < b:
                    changed.append(k)
            for k in positions[c]:
                if k < b:
                    changed.append(k)

        elif move < 0.84 and b < n:
            a, c = random_pair(m, rng)
            swap2 = (a, c)

            for k in positions[a]:
                if k >= b:
                    changed.append(k)
            for k in positions[c]:
                if k >= b:
                    changed.append(k)

        elif move < 0.94:
            b_new = propose_breakpoint(b, n, rng)
            changed.extend(breakpoint_changed_positions(b, b_new))

        else:
            b_new = propose_breakpoint(b, n, rng)
            changed.extend(breakpoint_changed_positions(b, b_new))

            if rng.random() < b_new / max(n, 1) and b_new > 0:
                a, c = random_pair(m, rng)
                swap1 = (a, c)

                for k in positions[a]:
                    if k < b_new:
                        changed.append(k)
                for k in positions[c]:
                    if k < b_new:
                        changed.append(k)

            elif b_new < n:
                a, c = random_pair(m, rng)
                swap2 = (a, c)

                for k in positions[a]:
                    if k >= b_new:
                        changed.append(k)
                for k in positions[c]:
                    if k >= b_new:
                        changed.append(k)

        def new_value(k):
            ci = cipher_idx[k]

            if k < b_new:
                if swap1 is not None:
                    a, c = swap1
                    if ci == a:
                        return perm1[c]
                    if ci == c:
                        return perm1[a]
                return perm1[ci]

            if swap2 is not None:
                a, c = swap2
                if ci == a:
                    return perm2[c]
                if ci == c:
                    return perm2[a]
            return perm2[ci]

        temperature = 1.8 if t < iterations // 4 else 1.0
        new_score = score + local_delta(decoded, changed, new_value, first, pair)

        if accept(new_score, score, rng, temperature):
            if swap1 is not None:
                a, c = swap1
                perm1[a], perm1[c] = perm1[c], perm1[a]

            if swap2 is not None:
                a, c = swap2
                perm2[a], perm2[c] = perm2[c], perm2[a]

            b = b_new

            for k in set(changed):
                ci = cipher_idx[k]
                if k < b:
                    decoded[k] = perm1[ci]
                else:
                    decoded[k] = perm2[ci]

            score = new_score

            if score > best_score:
                best_score = score
                best_perm1 = perm1.copy()
                best_perm2 = perm2.copy()
                best_b = b

    return best_perm1, best_perm2, best_b, best_score


def decode(ciphertext: str,
           has_breakpoint: bool = False,
           plain_text: str = None,
           show_plots: bool = False) -> str:
    alphabet, index, first, pair = load_model()

    if ciphertext == "":
        return ""

    rng = random.Random()
    cipher_idx = [index[c] for c in ciphertext]
    n = len(cipher_idx)

    start = time.perf_counter()
    deadline = start + (42.0 if as_bool(has_breakpoint) else 24.0)

    if not as_bool(has_breakpoint):
        best_perm, best_score = mcmc_single_restarts(cipher_idx, rng, deadline=deadline)
        return indices_to_text(decode_single_indices(cipher_idx, best_perm), alphabet)

    init_perm, init_score = mcmc_single(
        cipher_idx,
        rng,
        iterations=max(3000, single_iters(n) // 2),
        deadline=deadline
    )

    p1, p2, b, joint_score = mcmc_joint_breakpoint(
        cipher_idx,
        rng,
        initial_perm=init_perm,
        deadline=deadline
    )

    joint_decoded = decode_break_indices(cipher_idx, p1, p2, b)
    global_decoded = decode_single_indices(cipher_idx, init_perm)
    global_score = score_indices(global_decoded, first, pair)

    if global_score > joint_score:
        return indices_to_text(global_decoded, alphabet)

    return indices_to_text(joint_decoded, alphabet)
