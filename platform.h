// ============================================================================
//  platform.h - Zero-dependency portability layer
//  Windows (MSVC / MinGW)  |  Linux  |  macOS  |  x86_64  |  ARM64
//
//  Provides: zero-copy file mapping, aligned allocation, monotonic timers,
//            process RSS query, CPU topology, ANSI console setup, CPUID.
// ============================================================================
#ifndef PLATFORM_H
#define PLATFORM_H

// Feature-test macros must be set before any libc header is pulled in, so that
// strict -std=c11 builds still see mmap/clock_gettime/posix_memalign/isatty.
#if !defined(_WIN32) && !defined(_WIN64)
  #ifndef _POSIX_C_SOURCE
  #define _POSIX_C_SOURCE 200809L
  #endif
  #ifndef _DEFAULT_SOURCE
  #define _DEFAULT_SOURCE 1
  #if defined(__linux__) && !defined(_GNU_SOURCE)
    #define _GNU_SOURCE 1          // cpu_set_t / pthread_setaffinity_np
  #endif
  #endif
  #if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
  #define _DARWIN_C_SOURCE 1
  #endif
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#if defined(_WIN32) || defined(_WIN64)
    #define LLM_WINDOWS 1
    #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
    #define NOMINMAX
    #endif
    #include <windows.h>
    #include <psapi.h>
    #include <io.h>
#else
    #define LLM_POSIX 1
    #include <unistd.h>
    #include <fcntl.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <sys/time.h>
    #include <time.h>
    #if defined(__APPLE__)
        #include <mach/mach.h>
        #include <sys/sysctl.h>
    #endif
#endif

// ---------------------------------------------------------------------------
// Architecture detection
// ---------------------------------------------------------------------------
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    #define LLM_ARCH_X86 1
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__ARM_NEON)
    #define LLM_ARCH_ARM 1
#endif

#if defined(_MSC_VER)
    #define LLM_INLINE     __forceinline
    #define LLM_ALIGN(n)   __declspec(align(n))
    #define LLM_RESTRICT   __restrict
#else
    #define LLM_INLINE     inline __attribute__((always_inline))
    #define LLM_ALIGN(n)   __attribute__((aligned(n)))
    #define LLM_RESTRICT   __restrict__
#endif

// ---------------------------------------------------------------------------
// Aligned allocation (64B = cache line, good for AVX-512 too)
// ---------------------------------------------------------------------------
static inline void* llm_aligned_alloc(size_t bytes, size_t align) {
    if (bytes == 0) bytes = align;
    bytes = (bytes + align - 1) & ~(align - 1);
#if defined(_MSC_VER)
    return _aligned_malloc(bytes, align);
#elif defined(LLM_WINDOWS)
    return __mingw_aligned_malloc(bytes, align);
#else
    void* p = NULL;
    if (posix_memalign(&p, align, bytes) != 0) return NULL;
    return p;
#endif
}

static inline void llm_aligned_free(void* p) {
    if (!p) return;
#if defined(_MSC_VER)
    _aligned_free(p);
#elif defined(LLM_WINDOWS)
    __mingw_aligned_free(p);
#else
    free(p);
#endif
}

// ---------------------------------------------------------------------------
// Zero-copy memory mapped file (never loads the model into RAM)
// ---------------------------------------------------------------------------
typedef struct {
#if defined(LLM_WINDOWS)
    HANDLE  hFile;
    HANDLE  hMapping;
#else
    int     fd;
#endif
    void*   data;
    uint64_t size;
} llm_mmap;

static inline bool llm_mmap_open(llm_mmap* m, const char* path) {
    memset(m, 0, sizeof(*m));
#if defined(LLM_WINDOWS)
    // Convert UTF-8 path -> UTF-16 so non-ASCII model paths work.
    wchar_t wpath[4096];
    int n = MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, 4096);
    if (n <= 0) return false;
    m->hFile = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, NULL);
    if (m->hFile == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(m->hFile, &sz)) { CloseHandle(m->hFile); return false; }
    m->size = (uint64_t)sz.QuadPart;
    m->hMapping = CreateFileMappingW(m->hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!m->hMapping) { CloseHandle(m->hFile); return false; }
    m->data = MapViewOfFile(m->hMapping, FILE_MAP_READ, 0, 0, 0);
    if (!m->data) { CloseHandle(m->hMapping); CloseHandle(m->hFile); return false; }
    return true;
#else
    m->fd = open(path, O_RDONLY);
    if (m->fd < 0) return false;
    struct stat st;
    if (fstat(m->fd, &st) != 0) { close(m->fd); return false; }
    m->size = (uint64_t)st.st_size;
    m->data = mmap(NULL, (size_t)m->size, PROT_READ, MAP_SHARED, m->fd, 0);
    if (m->data == MAP_FAILED) { m->data = NULL; close(m->fd); return false; }
    // Weights are streamed by row: tell the kernel we will touch them randomly
    // but sequentially inside a row. This keeps resident set tiny on 4 GB boxes.
    #if defined(POSIX_MADV_RANDOM)
    posix_madvise(m->data, (size_t)m->size, POSIX_MADV_RANDOM);
    #elif defined(MADV_RANDOM)
    madvise(m->data, (size_t)m->size, MADV_RANDOM);
    #endif
    return true;
#endif
}

// Hint the OS to start faulting in a region in the background (prefill warmup).
static inline void llm_mmap_willneed(llm_mmap* m, uint64_t off, uint64_t len) {
    if (!m->data || off >= m->size) return;
    if (off + len > m->size) len = m->size - off;
#if defined(LLM_WINDOWS)
    #if _WIN32_WINNT >= 0x0602
    WIN32_MEMORY_RANGE_ENTRY e;
    e.VirtualAddress = (char*)m->data + off;
    e.NumberOfBytes  = (SIZE_T)len;
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &e, 0);
    #else
    (void)off; (void)len;
    #endif
#elif defined(POSIX_MADV_WILLNEED)
    posix_madvise((char*)m->data + off, (size_t)len, POSIX_MADV_WILLNEED);
#endif
}

static inline void llm_mmap_close(llm_mmap* m) {
#if defined(LLM_WINDOWS)
    if (m->data)     UnmapViewOfFile(m->data);
    if (m->hMapping) CloseHandle(m->hMapping);
    if (m->hFile && m->hFile != INVALID_HANDLE_VALUE) CloseHandle(m->hFile);
#else
    if (m->data) munmap(m->data, (size_t)m->size);
    if (m->fd > 0) close(m->fd);
#endif
    memset(m, 0, sizeof(*m));
}

// ---------------------------------------------------------------------------
// High resolution monotonic clock (milliseconds, double)
// ---------------------------------------------------------------------------
static inline double llm_time_ms(void) {
#if defined(LLM_WINDOWS)
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t; QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
#endif
}

// ---------------------------------------------------------------------------
// Resident set size / working set of this process, in bytes
// ---------------------------------------------------------------------------
static inline size_t llm_process_rss(void) {
#if defined(LLM_WINDOWS)
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return (size_t)pmc.WorkingSetSize;
    return 0;
#elif defined(__APPLE__)
    struct mach_task_basic_info info;
    mach_msg_type_number_t cnt = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &cnt) == KERN_SUCCESS)
        return (size_t)info.resident_size;
    return 0;
#else
    FILE* f = fopen("/proc/self/statm", "r");
    if (!f) return 0;
    long pages = 0, rss = 0;
    if (fscanf(f, "%ld %ld", &pages, &rss) != 2) rss = 0;
    fclose(f);
    return (size_t)rss * (size_t)sysconf(_SC_PAGESIZE);
#endif
}

static inline size_t llm_process_peak_rss(void) {
#if defined(LLM_WINDOWS)
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return (size_t)pmc.PeakWorkingSetSize;
    return 0;
#elif defined(__linux__)
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return llm_process_rss();
    char line[256]; size_t peak = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6) == 0) {
            long kb = 0; sscanf(line + 6, "%ld", &kb); peak = (size_t)kb * 1024; break;
        }
    }
    fclose(f);
    return peak ? peak : llm_process_rss();
#else
    return llm_process_rss();
#endif
}

// ---------------------------------------------------------------------------
// CPU core count (physical cores preferred: hyper-threads rarely help GEMV
// because it is memory-bandwidth bound)
// ---------------------------------------------------------------------------
static inline int llm_num_logical_cores(void) {
#if defined(LLM_WINDOWS)
    SYSTEM_INFO si; GetSystemInfo(&si);
    return (int)si.dwNumberOfProcessors;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#endif
}

static inline int llm_num_physical_cores(void) {
#if defined(LLM_WINDOWS)
    DWORD len = 0;
    GetLogicalProcessorInformation(NULL, &len);
    if (len == 0) return llm_num_logical_cores();
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION* buf =
        (SYSTEM_LOGICAL_PROCESSOR_INFORMATION*)malloc(len);
    if (!buf) return llm_num_logical_cores();
    int cores = 0;
    if (GetLogicalProcessorInformation(buf, &len)) {
        size_t count = len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION);
        for (size_t i = 0; i < count; i++)
            if (buf[i].Relationship == RelationProcessorCore) cores++;
    }
    free(buf);
    return cores > 0 ? cores : llm_num_logical_cores();
#elif defined(__linux__)
    // Count unique (physical id, core id) pairs from /proc/cpuinfo.
    FILE* f = fopen("/proc/cpuinfo", "r");
    if (!f) return llm_num_logical_cores();
    char line[512];
    int phys = -1, core = -1, n = 0;
    struct { int p, c; } seen[512];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "physical id", 11) == 0) sscanf(strchr(line, ':') + 1, "%d", &phys);
        else if (strncmp(line, "core id", 7) == 0) sscanf(strchr(line, ':') + 1, "%d", &core);
        else if (line[0] == '\n' && phys >= 0 && core >= 0) {
            int dup = 0;
            for (int i = 0; i < n; i++) if (seen[i].p == phys && seen[i].c == core) { dup = 1; break; }
            if (!dup && n < 512) { seen[n].p = phys; seen[n].c = core; n++; }
            phys = core = -1;
        }
    }
    fclose(f);
    return n > 0 ? n : llm_num_logical_cores();
#elif defined(__APPLE__)
    int cores = 0; size_t sz = sizeof(cores);
    if (sysctlbyname("hw.physicalcpu", &cores, &sz, NULL, 0) == 0 && cores > 0) return cores;
    return llm_num_logical_cores();
#else
    return llm_num_logical_cores();
#endif
}

// ---------------------------------------------------------------------------
// Runtime CPU feature detection (x86 CPUID / ARM assumed NEON)
// ---------------------------------------------------------------------------
typedef struct {
    bool sse3, ssse3, sse41, avx, avx2, fma, f16c;
    bool avx512f, avx512vl, avx512bw, avx512vnni, avx_vnni;
    bool neon;
    char brand[64];
} llm_cpu_features;

#if defined(LLM_ARCH_X86)
    #if defined(_MSC_VER)
        #include <intrin.h>
        static inline void llm_cpuid(int leaf, int sub, int r[4]) { __cpuidex(r, leaf, sub); }
        static inline uint64_t llm_xgetbv(void) { return _xgetbv(0); }
    #else
        #include <cpuid.h>
        static inline void llm_cpuid(int leaf, int sub, int r[4]) {
            unsigned a, b, c, d;
            __cpuid_count(leaf, sub, a, b, c, d);
            r[0] = (int)a; r[1] = (int)b; r[2] = (int)c; r[3] = (int)d;
        }
        static inline uint64_t llm_xgetbv(void) {
            unsigned eax, edx;
            __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
            return ((uint64_t)edx << 32) | eax;
        }
    #endif
#endif

static inline llm_cpu_features llm_detect_cpu(void) {
    llm_cpu_features f;
    memset(&f, 0, sizeof(f));
    strcpy(f.brand, "unknown");
#if defined(LLM_ARCH_X86)
    int r[4];
    llm_cpuid(0, 0, r);
    int max_leaf = r[0];
    // Brand string (leaves 0x80000002..4)
    llm_cpuid((int)0x80000000, 0, r);
    if ((unsigned)r[0] >= 0x80000004u) {
        int b[12];
        llm_cpuid((int)0x80000002, 0, b + 0);
        llm_cpuid((int)0x80000003, 0, b + 4);
        llm_cpuid((int)0x80000004, 0, b + 8);
        memcpy(f.brand, b, 48);
        f.brand[48] = '\0';
    }
    llm_cpuid(1, 0, r);
    f.sse3  = (r[2] & (1 << 0))  != 0;
    f.ssse3 = (r[2] & (1 << 9))  != 0;
    f.fma   = (r[2] & (1 << 12)) != 0;
    f.sse41 = (r[2] & (1 << 19)) != 0;
    f.f16c  = (r[2] & (1 << 29)) != 0;
    bool osxsave = (r[2] & (1 << 27)) != 0;
    bool cpu_avx = (r[2] & (1 << 28)) != 0;
    bool ymm_ok = false, zmm_ok = false;
    if (osxsave) {
        uint64_t xcr0 = llm_xgetbv();
        ymm_ok = (xcr0 & 0x6) == 0x6;              // XMM + YMM
        zmm_ok = (xcr0 & 0xE6) == 0xE6;            // + opmask/ZMM hi
    }
    f.avx = cpu_avx && ymm_ok;
    if (max_leaf >= 7) {
        llm_cpuid(7, 0, r);
        f.avx2       = f.avx && (r[1] & (1 << 5))  != 0;
        f.avx512f    = zmm_ok && (r[1] & (1 << 16)) != 0;
        f.avx512bw   = zmm_ok && (r[1] & (1 << 30)) != 0;
        f.avx512vl   = zmm_ok && (r[1] & (1 << 31)) != 0;
        f.avx512vnni = zmm_ok && (r[2] & (1 << 11)) != 0;
        llm_cpuid(7, 1, r);
        f.avx_vnni   = ymm_ok && (r[0] & (1 << 4))  != 0;
    }
#elif defined(LLM_ARCH_ARM)
    f.neon = true;
    strcpy(f.brand, "ARM64 (NEON)");
#endif
    return f;
}

// ---------------------------------------------------------------------------
// Console: UTF-8 + ANSI virtual terminal (Windows 10+), no-op elsewhere
// ---------------------------------------------------------------------------
static inline void llm_console_init(void) {
#if defined(LLM_WINDOWS)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode = 0;
    if (GetConsoleMode(h, &mode))
        SetConsoleMode(h, mode | 0x0004 /*ENABLE_VIRTUAL_TERMINAL_PROCESSING*/);
#endif
}

static inline bool llm_stdout_is_tty(void) {
#if defined(LLM_WINDOWS)
    return _isatty(_fileno(stdout)) != 0;
#else
    return isatty(fileno(stdout)) != 0;
#endif
}

#endif // PLATFORM_H
