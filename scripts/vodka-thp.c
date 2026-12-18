// One-shot Linux Transparent Huge Pages (MADV_HUGEPAGE + MADV_COLLAPSE)
// promoter for vodka.exe under Wine/Proton.
//
// Why: Wine maps game_scarlett_master.exe's ~95 MiB .text section and multi-GiB
// anonymous heaps in chunks that Linux's background khugepaged (16 MiB / 10 s)
// takes hours to promote, leaving ~85% of .text and multi-GiB of title RAM on
// 4 KiB pages (77M iTLB misses / 12 s on Zen 3). Running two one-shot collapse
// passes during startup/load promotes ~99% of .text and ~2.9 GiB of >=2 MiB
// non-write-watched anonymous arenas into 2 MiB THP, then exits with zero
// runtime overhead during gameplay.
//
// Safety: strictly skips every VMA carrying `uw` (userfaultfd / MEM_WRITE_WATCH)
// or `nh` (MADV_NOHUGEPAGE), shared mappings, and file-backed mappings.
// Set VODKA_THP=0 to disable.
//
// Build:
//   cc -O2 -shared -fPIC -pthread -Wl,-z,noexecstack scripts/vodka-thp.c -o libvodka_thp.so

#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 14
#endif
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif

typedef struct {
    uintptr_t start;
    uintptr_t end;
} Range;

typedef struct {
    Range *items;
    size_t len;
    size_t cap;
} RangeList;

typedef struct {
    uintptr_t start;
    uintptr_t end;
    int eligible;
    int has_nh_uw;
    int is_exec;
    size_t rss_kb;
    size_t thp_kb;
} VmaState;

static void range_push(RangeList *list, uintptr_t s, uintptr_t e) {
    if (list->len == list->cap) {
        size_t next = list->cap ? list->cap * 2 : 256;
        Range *grown = realloc(list->items, next * sizeof(Range));
        if (!grown) return;
        list->items = grown;
        list->cap = next;
    }
    list->items[list->len++] = (Range){ s, e };
}

static void flush_vma(
    const VmaState *v,
    RangeList *ranges,
    size_t *uw_rss,
    size_t *small_rss,
    size_t *big_rss,
    size_t *big_thp,
    size_t *exec_rss,
    size_t *exec_thp
) {
    if (!v->eligible) return;
    if (v->has_nh_uw) {
        *uw_rss += v->rss_kb;
        return;
    }
    const uintptr_t TWO_M = 2UL * 1024UL * 1024UL;
    uintptr_t as = (v->start + TWO_M - 1) & ~(TWO_M - 1);
    uintptr_t ae = v->end & ~(TWO_M - 1);
    if (ae <= as) {
        *small_rss += v->rss_kb;
        return;
    }
    *big_rss += v->rss_kb;
    *big_thp += v->thp_kb;
    if (v->is_exec) {
        *exec_rss += v->rss_kb;
        *exec_thp += v->thp_kb;
    }
    size_t span_kb = (ae - as) / 1024;
    if (v->rss_kb < 2048) return;
    if (v->thp_kb + 2048 >= v->rss_kb || v->thp_kb + 2048 >= span_kb) return;
    range_push(ranges, as, ae);
}

static int is_vodka_process(void) {
    const char *env = getenv("VODKA_THP");
    if (env && (strcmp(env, "0") == 0 || strcmp(env, "off") == 0 || strcmp(env, "false") == 0)) {
        return 0;
    }
    FILE *f = fopen("/proc/self/cmdline", "rb");
    if (!f) return 0;
    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = '\0';
    for (size_t i = 0; i < n; i++) {
        if (buf[i] == '\0') buf[i] = ' ';
    }
    return strstr(buf, "vodka.exe") != NULL;
}

static void collapse_once(int log_summary) {
    FILE *f = fopen("/proc/self/smaps", "r");
    if (!f) return;

    char line[1024];
    VmaState cur = {0};
    RangeList ranges = {0};
    size_t uw_rss = 0, small_rss = 0, big_rss = 0, big_thp = 0, exec_rss = 0, exec_thp = 0;

    while (fgets(line, sizeof(line), f)) {
        uintptr_t s, e;
        char perms[8] = {0}, dev[16] = {0};
        unsigned long long offset = 0;
        unsigned long inode = 0;
        int matched = sscanf(line, "%lx-%lx %7s %llx %15s %lu", &s, &e, perms, &offset, dev, &inode);
        if (matched >= 5 && strchr(line, '-') && (perms[3] == 'p' || perms[3] == 's')) {
            flush_vma(&cur, &ranges, &uw_rss, &small_rss, &big_rss, &big_thp, &exec_rss, &exec_thp);
            cur = (VmaState){
                .start = s,
                .end = e,
                .eligible = (perms[3] == 'p' && perms[0] == 'r' && inode == 0),
                .has_nh_uw = 0,
                .is_exec = (perms[2] == 'x'),
                .rss_kb = 0,
                .thp_kb = 0,
            };
        } else if (cur.eligible) {
            if (strncmp(line, "Rss:", 4) == 0) {
                sscanf(line + 4, "%zu", &cur.rss_kb);
            } else if (strncmp(line, "AnonHugePages:", 14) == 0) {
                sscanf(line + 14, "%zu", &cur.thp_kb);
            } else if (strncmp(line, "VmFlags:", 8) == 0) {
                if (strstr(line, " nh") || strstr(line, " uw")) {
                    cur.has_nh_uw = 1;
                }
            }
        }
    }
    flush_vma(&cur, &ranges, &uw_rss, &small_rss, &big_rss, &big_thp, &exec_rss, &exec_thp);
    fclose(f);

    size_t collapsed_mb = 0;
    const size_t CHUNK = 8UL * 1024UL * 1024UL;
    for (size_t i = 0; i < ranges.len; i++) {
        for (uintptr_t p = ranges.items[i].start; p < ranges.items[i].end; p += CHUNK) {
            size_t len = (ranges.items[i].end - p < CHUNK) ? (ranges.items[i].end - p) : CHUNK;
            madvise((void *)p, len, MADV_HUGEPAGE);
            if (madvise((void *)p, len, MADV_COLLAPSE) == 0) {
                collapsed_mb += len / (1024 * 1024);
            }
        }
    }
    free(ranges.items);

    if (log_summary) {
        fprintf(
            stderr,
            "[vodka-thp] collapsed=%zu MB (pre: uw/nh=%.1fM small(<2M)=%.1fM big(>=2M)=%.1fM thp=%.1fM exec=%.1fM/%.1fM)\n",
            collapsed_mb,
            uw_rss / 1024.0,
            small_rss / 1024.0,
            big_rss / 1024.0,
            big_thp / 1024.0,
            exec_thp / 1024.0,
            exec_rss / 1024.0
        );
    }
}

static size_t read_rss_mb(void) {
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return 0;
    unsigned long size_pages = 0, rss_pages = 0;
    int ok = fscanf(f, "%lu %lu", &size_pages, &rss_pages);
    fclose(f);
    if (ok != 2) return 0;
    long page_sz = sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) page_sz = 4096;
    return (size_t)(((uint64_t)rss_pages * (uint64_t)page_sz) / (1024UL * 1024UL));
}

static void *thp_thread(void *arg) {
    (void)arg;
    // Pass 1: collapse PE .text + early arenas once the game image is mapped.
    sleep(10);
    collapse_once(0);

    // Wait until world loading finishes (RSS >= 7.8 GiB and stops growing rapidly,
    // or >= 6 GiB steady for 12 s as fallback for smaller scenes) so Pass 2 catches
    // the full world heap without firing prematurely mid-load or during gameplay.
    size_t prev_mb = 0;
    int stable_hi = 0;
    int stable_lo = 0;
    for (int i = 0; i < 120; i++) {
        sleep(2);
        size_t rss_mb = read_rss_mb();
        if (rss_mb >= 8000) {
            if (rss_mb <= prev_mb + 64) {
                if (++stable_hi >= 2) break;
            } else {
                stable_hi = 0;
            }
        } else if (rss_mb >= 6144) {
            if (rss_mb <= prev_mb + 32) {
                if (++stable_lo >= 6) break;
            } else {
                stable_lo = 0;
            }
        }
        prev_mb = rss_mb;
    }
    collapse_once(1);
    return NULL;
}

__attribute__((constructor))
static void vodka_thp_init(void) {
    if (!is_vodka_process()) return;
    pthread_t tid;
    if (pthread_create(&tid, NULL, thp_thread, NULL) == 0) {
        pthread_detach(tid);
    }
}
