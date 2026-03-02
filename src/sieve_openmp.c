/*
 * sieve_openmp.c — Parallel Sieve of Eratosthenes using OpenMP
 *
 * PCAM Analysis:
 *   Partition:    The odd-number range [3, N] is divided into fixed-size
 *                 segments of L1-cache-friendly size (~32 KB each).
 *   Communication: Threads share a read-only "small primes" array computed
 *                 sequentially up to sqrt(N). No write conflicts since each
 *                 segment is owned exclusively by one thread.
 *   Agglomeration: Each thread processes a contiguous block of segments to
 *                 amortize scheduling overhead and improve cache locality.
 *   Mapping:      OpenMP `schedule(dynamic)` assigns segments to idle
 *                 threads, balancing load across cores.
 *
 * Bit-packing: We store one bit per odd number. Bit j of byte b represents
 *   the number 3 + 2*(8*b + j). This halves memory vs. byte arrays and
 *   dramatically improves cache utilization for large N.
 *
 * Compile:
 *   gcc -O3 -fopenmp -o sieve_openmp sieve_openmp.c -lm
 *
 * Usage:
 *   ./sieve_openmp <N> [num_threads]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <time.h>

/* ── Bit-array helpers (odd numbers only) ──────────────────────────── */
/* Index of odd number k: idx = (k - 3) / 2                            */
#define BIT_ARRAY_SIZE(n)  (((n) / 2 + 8) / 8)   /* bytes needed       */
#define IS_COMPOSITE(arr, k)  ( (arr)[((k)-3)/2 / 8] >>  (((k)-3)/2 % 8) & 1 )
#define SET_COMPOSITE(arr, k) ( (arr)[((k)-3)/2 / 8] |= (1u << (((k)-3)/2 % 8)) )

/* Segment size ≈ 32 KB of bit-packed odd numbers → covers ~512 K numbers */
#define SEGMENT_BITS  (256 * 1024)   /* 256 K bits = 32 KB               */

/* ── Phase 1: small primes up to sqrt(N) ──────────────────────────── */
static int *small_primes_up_to_sqrt(long long n, int *count) {
    long long sq = (long long)ceil(sqrt((double)n));
    uint8_t *sieve = calloc(BIT_ARRAY_SIZE(sq + 2), 1);
    if (!sieve) { perror("malloc"); exit(1); }

    int cap = 1 << 20;
    int *primes = malloc(cap * sizeof(int));
    primes[0] = 2;
    *count = 1;

    for (long long p = 3; p <= sq; p += 2) {
        if (!IS_COMPOSITE(sieve, p)) {
            if (*count >= cap) { cap *= 2; primes = realloc(primes, cap * sizeof(int)); }
            primes[(*count)++] = (int)p;
            for (long long c = p * p; c <= sq; c += 2 * p)
                SET_COMPOSITE(sieve, c);
        }
    }
    free(sieve);
    return primes;
}

/* ── Phase 2: segmented sieve in parallel ─────────────────────────── */
long long segmented_sieve_openmp(long long n, int num_threads) {
    if (n < 2) return 0;

    omp_set_num_threads(num_threads);

    long long total = (n >= 2) ? 1 : 0;   /* count for 2 */

    /* Phase 1 — sequential */
    int sp_count;
    int *sp = small_primes_up_to_sqrt(n, &sp_count);
    long long sq = (long long)ceil(sqrt((double)n));

    /* Count small primes themselves (already found above) */
    /* sp[0] = 2 counted; sp[1..] are odd primes ≤ sqrt(n) */
    /* We'll recount during the segment loop below for uniformity */
    /* but add small primes' contribution here */
    total += sp_count - 1;   /* sp[0]=2 already counted; sp[1..] are ≤ sq */

    /* Compute number of segments covering (sq, n] */
    long long seg_start_global = sq + 1;
    if (seg_start_global % 2 == 0) seg_start_global++;  /* align to odd */
    long long num_segs = ((n - seg_start_global) / 2 + SEGMENT_BITS) / SEGMENT_BITS;
    if (num_segs < 0) num_segs = 0;

    long long global_count = 0;

    #pragma omp parallel reduction(+:global_count)
    {
        uint8_t *local_seg = malloc((SEGMENT_BITS + 7) / 8);

        #pragma omp for schedule(dynamic)
        for (long long s = 0; s < num_segs; s++) {
            long long low  = seg_start_global + s * 2 * SEGMENT_BITS;
            long long high = low + 2 * SEGMENT_BITS - 2;
            if (high > n) high = n;

            /* Align low to an odd number */
            if (low % 2 == 0) low++;

            memset(local_seg, 0, (SEGMENT_BITS + 7) / 8);

            /* Sieve using small primes */
            for (int i = 1; i < sp_count; i++) {  /* skip 2 */
                long long p = sp[i];
                /* First multiple of p in [low, high] that is odd */
                long long start = ((low + p - 1) / p) * p;
                if (start == p) start += p;               /* skip p itself */
                if (start % 2 == 0) start += p;           /* keep odd     */
                for (long long c = start; c <= high; c += 2 * p) {
                    /* local index: (c - low) / 2 */
                    long long idx = (c - low) / 2;
                    local_seg[idx / 8] |= (1u << (idx % 8));
                }
            }

            /* Count primes in segment */
            for (long long k = low; k <= high; k += 2) {
                long long idx = (k - low) / 2;
                if (!(local_seg[idx / 8] & (1u << (idx % 8))))
                    global_count++;
            }
        }

        free(local_seg);
    }

    free(sp);
    return total + global_count;
}

int main(int argc, char *argv[]) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <N> [threads]\n", argv[0]);
        return 1;
    }
    long long n = atoll(argv[1]);
    int threads = (argc >= 3) ? atoi(argv[2]) : omp_get_max_threads();

    printf("Sieve of Eratosthenes (OpenMP + Bit-Packing + Segmentation)\n");
    printf("N = %lld, threads = %d\n", n, threads);

    double t0 = omp_get_wtime();
    long long count = segmented_sieve_openmp(n, threads);
    double elapsed = omp_get_wtime() - t0;

    printf("Primes found: %lld\n", count);
    printf("Time:         %.4f seconds\n", elapsed);
    return 0;
}
