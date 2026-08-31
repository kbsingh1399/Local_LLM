// ============================================================================
//  threadpool.h - Minimal zero-dependency worker pool.
//
//  Why not OpenMP?  libgomp/vcomp is an external runtime DLL, and its fork/join
//  latency (~5-20us) is comparable to a whole GEMV on a small model.  This pool
//  uses raw Win32 / pthreads with a spin-then-yield barrier, so dispatching a
//  parallel-for costs well under a microsecond and the binary has no runtime
//  dependency beyond libc.
// ============================================================================
#ifndef THREADPOOL_H
#define THREADPOOL_H

#include "platform.h"

#if defined(LLM_WINDOWS)
  #include <process.h>
  typedef HANDLE llm_thread;
#else
  #include <pthread.h>
  #include <sched.h>
  typedef pthread_t llm_thread;
#endif

#if defined(_MSC_VER)
  #include <intrin.h>
  #define LLM_PAUSE() _mm_pause()
  typedef volatile long llm_atomic;
  #define LLM_LOAD(p)        (*(p))
  #define LLM_STORE(p, v)    _InterlockedExchange((volatile long*)(p), (long)(v))
  #define LLM_FETCH_ADD(p,v) _InterlockedExchangeAdd((volatile long*)(p), (long)(v))
#else
  #if defined(LLM_ARCH_X86)
    #include <immintrin.h>
    #define LLM_PAUSE() _mm_pause()
  #elif defined(LLM_ARCH_ARM)
    #define LLM_PAUSE() __asm__ __volatile__("yield")
  #else
    #define LLM_PAUSE() ((void)0)
  #endif
  typedef volatile int llm_atomic;
  #define LLM_LOAD(p)        __atomic_load_n((p), __ATOMIC_ACQUIRE)
  #define LLM_STORE(p, v)    __atomic_store_n((p), (v), __ATOMIC_RELEASE)
  #define LLM_FETCH_ADD(p,v) __atomic_fetch_add((p), (v), __ATOMIC_ACQ_REL)
#endif

typedef void (*llm_task_fn)(void* ctx, int begin, int end, int thread_id);

#define LLM_MAX_THREADS 64

typedef struct llm_pool llm_pool;

typedef struct {
    llm_pool* pool;
    int       id;
} llm_worker_arg;

struct llm_pool {
    int          n_threads;
    llm_thread   threads[LLM_MAX_THREADS];
    llm_worker_arg args[LLM_MAX_THREADS];
    // job description
    llm_task_fn  fn;
    void*        ctx;
    int          n_items;
    llm_atomic   generation;      // incremented on every dispatch
    llm_atomic   done_count;
    llm_atomic   shutdown;
    llm_atomic   seen[LLM_MAX_THREADS];
};

static void llm_pool_run_range(llm_pool* p, int id) {
    // Static block partition: contiguous rows keep each core's stream of
    // weight bytes sequential, which is what the hardware prefetcher wants.
    const int n = p->n_items, t = p->n_threads;
    const int chunk = (n + t - 1) / t;
    int begin = id * chunk;
    int end   = begin + chunk;
    if (begin > n) begin = n;
    if (end   > n) end   = n;
    if (begin < end) p->fn(p->ctx, begin, end, id);
}

#if defined(LLM_WINDOWS)
static unsigned __stdcall llm_worker_main(void* arg_) {
#else
static void* llm_worker_main(void* arg_) {
#endif
    llm_worker_arg* a = (llm_worker_arg*)arg_;
    llm_pool* p = a->pool;
    const int id = a->id;
    int last_gen = 0;
    for (;;) {
        int spins = 0;
        int gen;
        while ((gen = (int)LLM_LOAD(&p->generation)) == last_gen) {
            if (LLM_LOAD(&p->shutdown)) goto out;
            if (++spins < 4096) LLM_PAUSE();
            else {
#if defined(LLM_WINDOWS)
                SwitchToThread();
#else
                sched_yield();
#endif
            }
        }
        last_gen = gen;
        if (LLM_LOAD(&p->shutdown)) break;
        llm_pool_run_range(p, id);
        LLM_FETCH_ADD(&p->done_count, 1);
    }
out:
#if defined(LLM_WINDOWS)
    return 0;
#else
    return NULL;
#endif
}

// Pin a worker to a core.  On a hybrid CPU (Intel P/E cores) and on NUMA
// laptops this stops the scheduler from migrating threads mid-GEMV, which
// otherwise costs 10-20% through cold L1/L2 and cross-core snooping.
static inline void llm_pin_thread(llm_thread th, int core) {
#if defined(LLM_WINDOWS)
    if (core < 64) SetThreadAffinityMask(th, (DWORD_PTR)1ull << core);
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET((size_t)core, &set);
    pthread_setaffinity_np(th, sizeof(set), &set);
#else
    (void)th; (void)core;   // macOS gives no portable affinity API
#endif
}

static inline bool llm_pool_init(llm_pool* p, int n_threads) {
    memset(p, 0, sizeof(*p));
    if (n_threads < 1) n_threads = 1;
    if (n_threads > LLM_MAX_THREADS) n_threads = LLM_MAX_THREADS;
    p->n_threads = n_threads;
    // only pin when we are not oversubscribing the machine
    const bool pin = n_threads <= llm_num_logical_cores();
    for (int i = 1; i < n_threads; i++) {
        p->args[i].pool = p;
        p->args[i].id   = i;
#if defined(LLM_WINDOWS)
        p->threads[i] = (HANDLE)_beginthreadex(NULL, 0, llm_worker_main, &p->args[i], 0, NULL);
        if (!p->threads[i]) { p->n_threads = i; break; }
        SetThreadPriority(p->threads[i], THREAD_PRIORITY_ABOVE_NORMAL);
        if (pin) llm_pin_thread(p->threads[i], i);
#else
        if (pthread_create(&p->threads[i], NULL, llm_worker_main, &p->args[i]) != 0) {
            p->n_threads = i; break;
        }
        if (pin) llm_pin_thread(p->threads[i], i);
#endif
    }
#if defined(__linux__)
    if (pin) llm_pin_thread(pthread_self(), 0);
#endif
    return true;
}

// Parallel-for. The calling thread participates (thread 0) so a 1-thread pool
// has literally zero synchronisation overhead.
static inline void llm_pool_for(llm_pool* p, llm_task_fn fn, void* ctx, int n_items) {
    if (n_items <= 0) return;
    if (p->n_threads <= 1) { fn(ctx, 0, n_items, 0); return; }

    p->fn = fn;
    p->ctx = ctx;
    p->n_items = n_items;
    LLM_STORE(&p->done_count, 0);
    LLM_FETCH_ADD(&p->generation, 1);

    llm_pool_run_range(p, 0);

    const int target = p->n_threads - 1;
    int spins = 0;
    while ((int)LLM_LOAD(&p->done_count) < target) {
        if (++spins < 8192) LLM_PAUSE();
        else {
#if defined(LLM_WINDOWS)
            SwitchToThread();
#else
            sched_yield();
#endif
        }
    }
}

static inline void llm_pool_free(llm_pool* p) {
    LLM_STORE(&p->shutdown, 1);
    LLM_FETCH_ADD(&p->generation, 1);
    for (int i = 1; i < p->n_threads; i++) {
#if defined(LLM_WINDOWS)
        WaitForSingleObject(p->threads[i], 1000);
        CloseHandle(p->threads[i]);
#else
        pthread_join(p->threads[i], NULL);
#endif
    }
    memset(p, 0, sizeof(*p));
}

#endif // THREADPOOL_H
