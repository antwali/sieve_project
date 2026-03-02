/*
 * sieve_hybrid.c — Hybrid MPI + OpenMP Sieve of Eratosthenes
 *
 * PCAM Analysis:
 *   Partition:    Two-level: MPI partitions [2, N] among P ranks;
 *                 OpenMP further partitions each rank's slice among T threads.
 *   Communication: Only the small-prime broadcast (MPI_Bcast) is needed.
 *                 Within a rank, threads communicate only via shared memory.
 *   Agglomeration: Each OpenMP thread owns SEGMENT_BITS worth of odd numbers,
 *                 iterating dynamically. This two-level granularity achieves
 *                 near-linear scalability on multicore clusters.
 *   Mapping:      Launch 1 MPI rank per node; T = core_count threads per rank.
 *                 Bind with --bind-to socket for NUMA affinity.
 *
 * Compile:
 *   mpicc -O3 -fopenmp -o sieve_hybrid sieve_hybrid.c -lm
 *
 * Run (2 nodes × 8 cores each = effective P*T = 16 workers):
 *   mpirun -np 2 --bind-to socket ./sieve_hybrid 1000000000
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <mpi.h>
#include <omp.h>

#define BIT_ARRAY_SIZE(n)    (((n)/2 + 8) / 8)
#define IS_COMPOSITE(a, k)   ( (a)[((k)-3)/2/8] >> (((k)-3)/2%8) & 1 )
#define SET_COMPOSITE(a, k)  ( (a)[((k)-3)/2/8] |= (1u << (((k)-3)/2%8)) )
#define SEGMENT_BITS  (256 * 1024)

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

int main(int argc, char *argv[]) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 2) {
        if (rank == 0) fprintf(stderr, "Usage: %s <N> [omp_threads]\n", argv[0]);
        MPI_Finalize(); return 1;
    }
    long long n = atoll(argv[1]);
    int omp_t = (argc >= 3) ? atoi(argv[2]) : omp_get_max_threads();
    omp_set_num_threads(omp_t);

    double t0 = MPI_Wtime();

    int sp_count;
    int *sp = broadcast_small_primes(n, &sp_count, rank);

    long long sq = (long long)ceil(sqrt((double)n));
    long long lo_range = sq + 1;
    long long range_len = n - lo_range + 1;

    /* Partition (sq, n] among MPI ranks */
    long long block = range_len / size;
    long long low   = lo_range + rank * block;
    long long high  = (rank == size - 1) ? n : low + block - 1;
    if (low % 2 == 0) low++;

    /* Segment count for this rank */
    long long num_segs = ((high - low) / 2 + SEGMENT_BITS) / SEGMENT_BITS;
    if (num_segs < 0) num_segs = 0;

    long long rank_count = 0;

    /* OMP parallel: each thread gets dynamic chunk of segments */
    #pragma omp parallel reduction(+:rank_count)
    {
        uint8_t *seg = malloc((SEGMENT_BITS + 7) / 8);

        #pragma omp for schedule(dynamic)
        for (long long s = 0; s < num_segs; s++) {
            long long seg_lo = low + s * 2 * SEGMENT_BITS;
            long long seg_hi = seg_lo + 2 * SEGMENT_BITS - 2;
            if (seg_hi > high) seg_hi = high;
            long long seg_len = (seg_hi - seg_lo) / 2 + 1;

            memset(seg, 0, (seg_len + 7) / 8);

            for (int i = 1; i < sp_count; i++) {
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
                    rank_count++;
        }
        free(seg);
    }

    /* Rank 0 adds small primes ≤ sqrt(n) */
    if (rank == 0) rank_count += sp_count;

    long long global_count = 0;
    MPI_Reduce(&rank_count, &global_count, 1, MPI_LONG_LONG_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    double elapsed = MPI_Wtime() - t0;

    if (rank == 0) {
        printf("Sieve of Eratosthenes (Hybrid MPI+OpenMP)\n");
        printf("N = %lld | MPI ranks = %d | OMP threads/rank = %d\n", n, size, omp_t);
        printf("Primes found: %lld\n", global_count);
        printf("Time:         %.4f seconds\n", elapsed);
    }

    free(sp);
    MPI_Finalize();
    return 0;
}
