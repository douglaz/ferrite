/* A process ended by a signal is freed like one that exits (Linux-differential).
 * Forks batches of children that die of SIGSEGV, of SIGKILL, of SIGSYS from a
 * seccomp SECCOMP_RET_TRAP filter (SIGSYS left at its default action), or exit
 * normally, and checks that each batch gives its memory back: a kernel that
 * keeps every killed task (its kernel stack and FPU area, ~20 KiB) loses
 * tens of MiB over a batch. Prints only pass/fail lines, never the amounts. */
#define _GNU_SOURCE
#include "common.h"
#include <signal.h>
#include <stddef.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <linux/filter.h>
#include <linux/seccomp.h>

#define BATCH 1000
/* Allowed net loss per batch (Linux has varied by up to ~3.5 MiB); a leak
 * of ~20 KiB per child loses ~20 MiB, one of 8 KiB per child ~8 MiB. */
#define SLACK_KB 8192

enum how { SEGV, KILL, SECCOMP, EXIT };

static long memfree_kb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    char l[128];
    long v = -1;
    while (f && fgets(l, sizeof l, f))
        if (sscanf(l, "MemFree: %ld", &v) == 1) break;
    if (f) fclose(f);
    return v;
}

static void seccomp_trap_getppid(void) {
    struct sock_filter prog[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_getppid, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog fp = { .len = sizeof prog / sizeof prog[0], .filter = prog };
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) _exit(10);
    if (syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &fp) != 0) _exit(11);
    syscall(SYS_getppid);
    _exit(12);
}

/* Runs n children ended the given way; returns how many ended as expected. */
static int batch(int n, enum how how) {
    int ok = 0;
    for (int i = 0; i < n; i++) {
        pid_t p = fork();
        if (p < 0) break;
        if (p == 0) {
            switch (how) {
            case SEGV: *(volatile char *)BADPTR = 1; _exit(1);
            case KILL: for (;;) pause();
            case SECCOMP: seccomp_trap_getppid(); _exit(1);
            case EXIT: _exit(0);
            }
        }
        if (how == KILL) kill(p, SIGKILL);
        int st = 0;
        if (waitpid(p, &st, 0) != p) continue;
        switch (how) {
        case SEGV: ok += WIFSIGNALED(st) && WTERMSIG(st) == SIGSEGV; break;
        case KILL: ok += WIFSIGNALED(st) && WTERMSIG(st) == SIGKILL; break;
        case SECCOMP: ok += WIFSIGNALED(st) && WTERMSIG(st) == SIGSYS; break;
        case EXIT: ok += WIFEXITED(st) && WEXITSTATUS(st) == 0; break;
        }
    }
    return ok;
}

/* Free memory after a batch: a kernel may free exited tasks a little later
 * (Linux frees them after an RCU grace period), so allow it a second. */
static long memfree_after(long before) {
    long after = memfree_kb();
    for (int i = 0; i < 20 && before - after >= SLACK_KB; i++) {
        usleep(50000);
        after = memfree_kb();
    }
    return after;
}

static void check(const char *name, enum how how) {
    char label[96];
    batch(100, how); /* warm the allocator's caches */
    long before = memfree_kb();
    int ok = batch(BATCH, how);
    long after = memfree_after(before);
    snprintf(label, sizeof label, "%s: all children ended as expected", name);
    CHECK(label, ok == BATCH);
    snprintf(label, sizeof label, "%s: memory freed", name);
    CHECK(label, before > 0 && after > 0 && before - after < SLACK_KB);
}

int main(void) {
    struct rlimit no_core = { 0, 0 };
    SYS("setrlimit RLIMIT_CORE 0", setrlimit(RLIMIT_CORE, &no_core)); /* no core files in tmpfs */
    batch(BATCH, SEGV); /* a boot's first thousand forks grow Linux's caches for good */
    check("SIGSEGV", SEGV);
    check("SIGKILL", KILL);
    check("seccomp SIGSYS", SECCOMP);
    check("exit", EXIT);
    return 0;
}
