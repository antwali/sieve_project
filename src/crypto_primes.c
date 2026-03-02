/*
 * crypto_primes.c — Cryptographic Prime Analysis (Part 3, Option A)
 *
 * Finds:
 *   1. Sophie Germain primes p such that 2p+1 is also prime (a "safe prime").
 *   2. Safe primes themselves (used in Diffie-Hellman, ElGamal, SRP).
 *   3. Twin primes (p, p+2) — relevant to RSA factoring hardness studies.
 *
 * Also demonstrates:
 *   - Miller-Rabin probabilistic primality test for large numbers (>32-bit).
 *   - How GPU-accelerated batch Miller-Rabin would work (pseudocode).
 *
 * PCAM Analysis:
 *   Partition:    Odd integers are split into segments; each OpenMP thread
 *                 independently classifies its segment.
 *   Communication: Read-only small-prime array (no write sharing).
 *   Agglomeration: Cache-friendly 32 KB segments; results accumulated
 *                 in thread-local counters.
 *   Mapping:      dynamic scheduling since candidate density varies.
 *
 * Compile:
 *   gcc -O3 -fopenmp -o crypto_primes crypto_primes.c -lm
 *
 * Usage:
 *   ./crypto_primes <N> [threads]
 *
 * Reference:
 *   - NIST SP 800-56A Rev3: safe-prime groups for key agreement
 *   - RFC 7919: Finite Field Cryptography; uses safe primes ≥ 2048 bit
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdbool.h>
#include <omp.h>

/* ── Bit-array macros (odd indices only) ──────────────────────────── */
#define BYTES(n)             (((n)/2 + 8) / 8)
#define IS_COMP(a, k)        ( (a)[((k)-3)/2/8] >> (((k)-3)/2%8) & 1 )
#define SET_COMP(a, k)       ( (a)[((k)-3)/2/8] |= (1u << (((k)-3)/2%8)) )

/* ── Miller-Rabin for 64-bit integers ─────────────────────────────── */
/* Uses 128-bit intermediate arithmetic via __uint128_t (GCC/Clang).   */

static uint64_t mulmod64(uint64_t a, uint64_t b, uint64_t m) {
    return ((__uint128_t)a * b) % m;
}

static uint64_t powmod64(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t result = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1) result = mulmod64(result, base, mod);
        base = mulmod64(base, base, mod);
        exp >>= 1;
    }
    return result;
}

/* Deterministic for all n < 3,317,044,064,679,887,385,961,981 */
static const uint64_t MR_WITNESSES[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
#define NUM_WITNESSES 12

bool miller_rabin(uint64_t n) {
    if (n < 2)  return false;
    if (n == 2 || n == 3) return true;
    if (n % 2 == 0) return false;

    /* Write n-1 = 2^r * d */
    uint64_t d = n - 1;
    int r = 0;
    while ((d & 1) == 0) { d >>= 1; r++; }

    for (int i = 0; i < NUM_WITNESSES; i++) {
        uint64_t a = MR_WITNESSES[i];
        if (a >= n) continue;
        uint64_t x = powmod64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int j = 0; j < r - 1; j++) {
            x = mulmod64(x, x, n);
            if (x == n - 1) { composite = false; break; }
        }
        if (composite) return false;
    }
    return true;
}

/* ── Simple sequential sieve up to sqrt(N) ───────────────────────── */
static uint8_t *sieve_small(long long n, int *count, int **primes_out) {
    long long sq = (long long)ceil(sqrt((double)n));
    uint8_t *sieve = calloc(BYTES(sq + 2), 1);
    int cap = 1 << 20;
    int *primes = malloc(cap * sizeof(int));
    primes[0] = 2; *count = 1;
    for (long long p = 3; p <= sq; p += 2) {
        if (!IS_COMP(sieve, p)) {
            if (*count >= cap) { cap *= 2; primes = realloc(primes, cap*sizeof(int)); }
            primes[(*count)++] = (int)p;
            for (long long c = p*p; c <= sq; c += 2*p) SET_COMP(sieve, c);
        }
    }
    *primes_out = primes;
    return sieve;
}

/* ── Segmented parallel sieve returning all primes ≤ N ──────────── */
/* For cryptographic analysis we need the actual prime values,        */
/* not just counts. We build a compact array of primes.               */

#define SEG_BITS 262144   /* 256 K bits = 32 KB */

typedef struct { long long *data; long long len, cap; } PrimeList;

static void pl_push(PrimeList *pl, long long v) {
    if (pl->len >= pl->cap) {
        pl->cap = pl->cap ? pl->cap * 2 : (1 << 20);
        pl->data = realloc(pl->data, pl->cap * sizeof(long long));
    }
    pl->data[pl->len++] = v;
}

int main(int argc, char *argv[]) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <N> [threads]\n", argv[0]);
        return 1;
    }
    long long n = atoll(argv[1]);
    int threads = (argc >= 3) ? atoi(argv[2]) : omp_get_max_threads();
    omp_set_num_threads(threads);

    printf("Cryptographic Prime Analysis (OpenMP + Miller-Rabin)\n");
    printf("N = %lld, threads = %d\n\n", n, threads);

    double t0 = omp_get_wtime();

    /* Phase 1: small primes */
    int sp_count;
    int *sp;
    uint8_t *small_sieve = sieve_small(n, &sp_count, &sp);
    free(small_sieve);

    long long sq = (long long)ceil(sqrt((double)n));

    /* Build full prime list (up to ~250 M this is feasible in RAM)    */
    /* For larger N, we'd use a streaming approach.                     */
    PrimeList all_primes = {0};
    for (int i = 0; i < sp_count; i++) pl_push(&all_primes, sp[i]);

    /* Segmented sieve for (sq, n] — per-thread local lists merged     */
    long long lo = (sq % 2 == 0) ? sq + 1 : sq + 2;
    long long num_segs = ((n - lo) / 2 + SEG_BITS) / SEG_BITS;

    /* Thread-local prime arrays, merged after parallel region */
    PrimeList *thread_lists = calloc(threads, sizeof(PrimeList));

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        PrimeList *tl = &thread_lists[tid];
        uint8_t *seg = malloc((SEG_BITS + 7) / 8);

        #pragma omp for schedule(dynamic)
        for (long long s = 0; s < num_segs; s++) {
            long long seg_lo = lo + s * 2 * SEG_BITS;
            long long seg_hi = seg_lo + 2 * SEG_BITS - 2;
            if (seg_hi > n) seg_hi = n;
            long long seg_len = (seg_hi - seg_lo) / 2 + 1;

            memset(seg, 0, (seg_len + 7) / 8);

            for (int i = 1; i < sp_count; i++) {
                long long p = sp[i];
                long long start = ((seg_lo + p - 1) / p) * p;
                if (start == p) start += p;
                if (start % 2 == 0) start += p;
                for (long long c = start; c <= seg_hi; c += 2*p) {
                    long long idx = (c - seg_lo) / 2;
                    seg[idx/8] |= (1u << (idx%8));
                }
            }
            for (long long idx = 0; idx < seg_len; idx++)
                if (!(seg[idx/8] & (1u << (idx%8))))
                    pl_push(tl, seg_lo + idx * 2);
        }
        free(seg);
    }

    /* Merge thread-local lists in order */
    for (int t = 0; t < threads; t++) {
        for (long long i = 0; i < thread_lists[t].len; i++)
            pl_push(&all_primes, thread_lists[t].data[i]);
        free(thread_lists[t].data);
    }
    free(thread_lists);

    printf("Total primes up to %lld: %lld\n", n, all_primes.len);

    /* ── Cryptographic Analysis ───────────────────────────────────── */
    /* Build a quick prime lookup set via bitset */
    long long bsz = BYTES(n + 2);
    uint8_t *is_prime_bs = calloc(bsz, 1);
    /* Mark primes in bitset — set BIT to mean "is prime" (inverted) */
    /* Use a separate boolean meaning: prime_bs[k] = 1 means prime   */
    /* Re-purposing the macro: now bit=1 means prime.                 */
    for (long long i = 0; i < all_primes.len; i++) {
        long long p = all_primes.data[i];
        if (p >= 3) is_prime_bs[(p-3)/2/8] |= (1u << ((p-3)/2%8));
    }
    /* Mark 2 separately */
    bool two_is_prime = true;

    long long sg_count = 0, safe_count = 0, twin_count = 0;

    /* Parallel scan of prime list */
    #pragma omp parallel for reduction(+:sg_count,safe_count,twin_count) schedule(dynamic,4096)
    for (long long i = 0; i < all_primes.len; i++) {
        long long p = all_primes.data[i];

        /* Sophie Germain: p prime and 2p+1 prime */
        long long q = 2 * p + 1;
        bool q_prime = false;
        if (q <= n) {
            if (q == 2) q_prime = true;
            else if (q % 2 == 1)
                q_prime = (is_prime_bs[(q-3)/2/8] >> ((q-3)/2%8)) & 1;
        } else {
            /* q > N: use Miller-Rabin for exactness */
            q_prime = miller_rabin((uint64_t)q);
        }
        if (q_prime) sg_count++;

        /* Safe prime: p prime and (p-1)/2 prime */
        if (p > 2 && (p - 1) % 2 == 0) {
            long long r = (p - 1) / 2;
            bool r_prime = (r == 2) ? true :
                           (r >= 3 && r % 2 == 1) ?
                           ((is_prime_bs[(r-3)/2/8] >> ((r-3)/2%8)) & 1) : false;
            if (r_prime) safe_count++;
        }

        /* Twin prime: p prime and p+2 prime */
        long long pp2 = p + 2;
        bool pp2_prime = false;
        if (pp2 <= n) {
            if (pp2 % 2 == 1)
                pp2_prime = (is_prime_bs[(pp2-3)/2/8] >> ((pp2-3)/2%8)) & 1;
        } else {
            pp2_prime = miller_rabin((uint64_t)pp2);
        }
        if (pp2_prime) twin_count++;
    }

    double elapsed = omp_get_wtime() - t0;

    printf("\n=== Cryptographic Summary ===\n");
    printf("Sophie Germain primes (p, 2p+1 both prime): %lld\n", sg_count);
    printf("Safe primes ((p-1)/2 also prime):            %lld\n", safe_count);
    printf("Twin prime pairs (p, p+2):                   %lld\n", twin_count);
    printf("\nTotal time: %.4f seconds\n", elapsed);

    /* ── Discussion: Miller-Rabin vs Sieve ───────────────────────── */
    printf("\n=== Algorithm Comparison ===\n");
    printf("For small p (< 2^32): sieve lookup is O(1) — fastest.\n");
    printf("For large p (RSA, 1024+ bits): sieve is infeasible;\n");
    printf("  Miller-Rabin with k=20 rounds gives error prob < 4^-20.\n");
    printf("  GPU parallelism helps: batch 10^6 candidates across CUDA threads.\n");
    printf("  Each thread runs independent M-R, no synchronisation needed.\n");

    free(all_primes.data);
    free(is_prime_bs);
    free(sp);
    return 0;
}
