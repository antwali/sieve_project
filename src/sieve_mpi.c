/*
 * sieve_mpi.c — Distributed Sieve of Eratosthenes using MPI
 *
 * PCAM Analysis:
 *   Partition:    The number space [2, N] is divided into P contiguous
 *                 blocks, one per MPI rank. Each rank owns
 *                 [low_i, high_i] where the blocks have equal size N/P.
 *   Communication: Rank 0 broadcasts small primes (≤ sqrt(N)) via
 *                 MPI_Bcast. After local sieving, ranks perform an
 *                 MPI_Reduce to sum local prime counts.
 *   Agglomeration: Within each rank, a further segmented sub-sieve is
 *                 used so that L1 cache is never exceeded. This is the
 *                 OpenMP segmentation strategy applied inside each rank.
 *   Mapping:      1-to-1 rank-to-process binding. For NUMA systems,
 *                 bind one rank per socket and use OpenMP within.
 *
 * Compile (requires MPI):
 *   mpicc -O3 -o sieve_mpi sieve_mpi.c -lm
 *
 * Run:
 *   mpirun -np 8 ./sieve_mpi 1000000000
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

/* MPI header — comment out for non-MPI compilation */
#include <mpi.h>

#define BIT_ARRAY_SIZE(n)    (((n)/2 + 8) / 8)
#define IS_COMPOSITE(a, k)   ( (a)[((k)-3)/2/8] >> (((k)-3)/2%8) & 1 )
#define SET_COMPOSITE(a, k)  ( (a)[((k)-3)/2/8] |= (1u << (((k)-3)/2%8)) )

#define SEGMENT_BITS  (256 * 1024)   /* 32 KB local segments per rank */

/* ── Broadcast small primes from rank 0 ───────────────────────────── */
static int *broadcast_small_primes(long long n, int *count, int rank) {
    long long sq = (long long)ceil(sqrt((double)n));
    int *primes = NULL;

    if (rank == 0) {
        uint8_t *sieve = calloc(BIT_ARRAY_SIZE(sq + 2), 1);
        int cap = 1 << 20;
        primes = malloc(cap * sizeof(int));
        primes[0] = 2; *count = 1;
        for (long long p = 3; p <= sq; p += 2) {
            if (!IS_COMPOSITE(sieve, p)) {
                if (*count >= cap) { cap *= 2; primes = realloc(primes, cap * sizeof(int)); }
                primes[(*count)++] = (int)p;
                for (long long c = p * p; c <= sq; c += 2 * p)
                    SET_COMPOSITE(sieve, c);
            }
        }
        free(sieve);
    }

    MPI_Bcast(count, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0) primes = malloc(*count * sizeof(int));
    MPI_Bcast(primes, *count, MPI_INT, 0, MPI_COMM_WORLD);
    return primes;
}

/* ── Local segmented sieve for range [low, high] ─────────────────── */
static long long local_count(long long low, long long high,
                              int *sp, int sp_count) {
    if (low % 2 == 0) low++;   /* start on odd */
    if (high % 2 == 0) high--;

    long long total = 0;
    long long num_segs = ((high - low) / 2 + SEGMENT_BITS) / SEGMENT_BITS;
    uint8_t *seg = malloc((SEGMENT_BITS + 7) / 8);

    for (long long s = 0; s < num_segs; s++) {
        long long seg_lo = low + s * 2 * SEGMENT_BITS;
        long long seg_hi = seg_lo + 2 * SEGMENT_BITS - 2;
        if (seg_hi > high) seg_hi = high;

        long long seg_len = (seg_hi - seg_lo) / 2 + 1;
        memset(seg, 0, (seg_len + 7) / 8);

        for (int i = 1; i < sp_count; i++) {  /* skip 2 */
            long long p = sp[i];
            long long start = ((seg_lo + p - 1) / p) * p;
            if (start == p) start += p;
            if (start % 2 == 0) start += p;
            for (long long c = start; c <= seg_hi; c += 2 * p) {
                long long idx = (c - seg_lo) / 2;
                seg[idx / 8] |= (1u << (idx % 8));
            }
        }

        for (long long idx = 0; idx < seg_len; idx++)
            if (!(seg[idx / 8] & (1u << (idx % 8))))
                total++;
    }
    free(seg);
    return total;
}

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 2) {
        if (rank == 0) fprintf(stderr, "Usage: %s <N>\n", argv[0]);
        MPI_Finalize(); return 1;
    }
    long long n = atoll(argv[1]);

    double t0 = MPI_Wtime();

    int sp_count;
    int *sp = broadcast_small_primes(n, &sp_count, rank);

    /* Distribute work: each rank handles a contiguous slice of [2, N] */
    long long block = (n - 1) / size;
    long long low   = 2 + rank * block;
    long long high  = (rank == size - 1) ? n : low + block - 1;

    long long my_count = 0;

    /* Rank 0: small primes ≤ sqrt(n) counted via broadcast result */
    if (rank == 0) {
        my_count = sp_count;  /* 2, 3, 5, ... ≤ sqrt(n) */
        long long sq = (long long)ceil(sqrt((double)n));
        low = sq + 1;  /* rank 0 sieves (sq, high] */
        if (low > high) goto reduce;
    }

    my_count += local_count(low, high, sp, sp_count);

reduce:;
    long long global_count = 0;
    MPI_Reduce(&my_count, &global_count, 1, MPI_LONG_LONG_INT,
               MPI_SUM, 0, MPI_COMM_WORLD);

    double elapsed = MPI_Wtime() - t0;

    if (rank == 0) {
        printf("Sieve of Eratosthenes (MPI + Bit-Packing + Segmentation)\n");
        printf("N = %lld, processes = %d\n", n, size);
        printf("Primes found: %lld\n", global_count);
        printf("Time:         %.4f seconds\n", elapsed);
    }

    free(sp);
    MPI_Finalize();
    return 0;
}
