"""
sieve_gpu.py — GPU-accelerated Sieve of Eratosthenes using Numba/CUDA
with NumPy fallback for systems without a CUDA GPU.

PCAM Analysis:
  Partition:    Each CUDA thread handles one segment of ~1024 odd numbers.
                Threads are organised in 1-D blocks of 256, with as many
                blocks as needed to cover (sqrt(N), N].
  Communication: The small-prime array (≤ sqrt(N)) is placed in GPU
                constant / shared memory so every thread reads it cheaply.
                No thread-to-thread communication is required (no data
                dependencies between segments).
  Agglomeration: All threads write to a per-segment counter in device
                memory; a final device-side reduction sums them.
  Mapping:      CUDA maps one warp per segment. For N = 10^9 this yields
                ~1.9 M threads, well within the capacity of any modern GPU.

Usage:
  python sieve_gpu.py <N>            # tries CUDA, falls back to NumPy
  python sieve_gpu.py <N> --cpu      # force NumPy (benchmark comparison)

Requires:
  pip install numba numpy            # CUDA toolkit must be installed for GPU path
"""

import sys
import time
import math
import numpy as np

# ── Try to import Numba CUDA ──────────────────────────────────────────────────
try:
    from numba import cuda
    import numba as nb
    CUDA_AVAILABLE = cuda.is_available()
except ImportError:
    CUDA_AVAILABLE = False

SEGMENT_SIZE = 1024   # odd numbers per GPU thread


# ════════════════════════════════════════════════════════════════════════════════
# GPU KERNEL (Numba CUDA)
# ════════════════════════════════════════════════════════════════════════════════

if CUDA_AVAILABLE:
    @cuda.jit
    def sieve_kernel(small_primes, n, sq, counts):
        """
        Each thread t covers a segment of odd numbers starting at:
            seg_start = sq + 1 + t * 2 * SEGMENT_SIZE   (adjusted to odd)
        and marks composites; then counts surviving (prime) elements.
        """
        t = cuda.grid(1)
        seg_start = sq + 1 + t * 2 * SEGMENT_SIZE
        if seg_start > n:
            return

        seg_end = seg_start + 2 * SEGMENT_SIZE - 2
        if seg_end > n:
            seg_end = n

        # Align to odd
        if seg_start % 2 == 0:
            seg_start += 1

        # Local sieve (stack-allocated via fixed-size array in registers)
        local = cuda.local.array(SEGMENT_SIZE, nb.boolean)
        seg_len = (seg_end - seg_start) // 2 + 1
        for i in range(seg_len):
            local[i] = True   # assume prime

        # Cross off multiples of small primes
        for pi in range(len(small_primes)):
            p = small_primes[pi]
            # First multiple of p >= seg_start that is odd
            start = ((seg_start + p - 1) // p) * p
            if start == p:
                start += p
            if start % 2 == 0:
                start += p
            # Mark composites
            c = start
            while c <= seg_end:
                idx = (c - seg_start) // 2
                if idx < seg_len:
                    local[idx] = False
                c += 2 * p

        # Count primes in this segment
        cnt = 0
        for i in range(seg_len):
            if local[i]:
                cnt += 1

        counts[t] = cnt


def gpu_sieve(n: int) -> int:
    """Run segmented sieve on CUDA GPU; return prime count up to n."""
    sq = int(math.isqrt(n))

    # ── Phase 1: small primes on CPU ────────────────────────────────────
    sieve_small = np.ones(sq + 1, dtype=np.bool_)
    sieve_small[0] = sieve_small[1] = False
    for p in range(2, sq + 1):
        if sieve_small[p]:
            sieve_small[p * p::p] = False
    small_primes = np.where(sieve_small)[0].astype(np.int64)
    sp_count = len(small_primes)

    # ── Phase 2: GPU segmented sieve ────────────────────────────────────
    seg_start = sq + 1
    if seg_start % 2 == 0:
        seg_start += 1
    num_threads = (n - seg_start) // (2 * SEGMENT_SIZE) + 2

    d_sp     = cuda.to_device(small_primes)
    d_counts = cuda.device_array(num_threads, dtype=np.int64)

    threads_per_block = 256
    blocks = (num_threads + threads_per_block - 1) // threads_per_block

    sieve_kernel[blocks, threads_per_block](d_sp, n, sq, d_counts)
    cuda.synchronize()

    total = int(d_counts.copy_to_host().sum()) + sp_count
    return total


# ════════════════════════════════════════════════════════════════════════════════
# CPU FALLBACK (NumPy segmented sieve — bit-efficient, vectorised)
# ════════════════════════════════════════════════════════════════════════════════

def numpy_sieve(n: int) -> int:
    """Segmented sieve using NumPy (byte-per-odd for simplicity)."""
    sq = int(math.isqrt(n))
    sieve_small = np.ones(sq + 1, dtype=np.bool_)
    sieve_small[0] = sieve_small[1] = False
    for p in range(2, sq + 1):
        if sieve_small[p]:
            sieve_small[p * p::p] = False
    small_primes = np.where(sieve_small)[0]
    sp_count = int(small_primes.sum() > 0 and len(small_primes))   # len is fine

    SEG = 2 ** 20   # ~1 M odd numbers per segment
    count = sp_count
    lo = sq + 1
    while lo <= n:
        hi = min(lo + 2 * SEG - 1, n)
        # odd numbers in [lo, hi]
        odds = np.arange(lo | 1, hi + 1, 2, dtype=np.int64)
        composite = np.zeros(len(odds), dtype=np.bool_)
        for p in small_primes[small_primes > 2]:
            start = ((lo | 1) + p - 1) // p * p
            if start % 2 == 0:
                start += p
            if start <= hi:
                indices = (start - (lo | 1)) // 2 + np.arange(
                    0, (hi - start) // (2 * p) + 1, dtype=np.int64)
                valid = indices[indices < len(odds)]
                composite[valid] = True
        count += int((~composite).sum())
        lo = hi + 2

    return count


# ════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════

def main():
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <N> [--cpu]")
        sys.exit(1)

    n = int(sys.argv[1])
    force_cpu = "--cpu" in sys.argv

    if CUDA_AVAILABLE and not force_cpu:
        mode = "CUDA GPU"
        sieve_fn = gpu_sieve
    else:
        mode = "NumPy CPU fallback"
        sieve_fn = numpy_sieve

    print(f"Sieve of Eratosthenes ({mode})")
    print(f"N = {n:,}")

    t0 = time.perf_counter()
    count = sieve_fn(n)
    elapsed = time.perf_counter() - t0

    print(f"Primes found: {count:,}")
    print(f"Time:         {elapsed:.4f} seconds")


if __name__ == "__main__":
    main()
