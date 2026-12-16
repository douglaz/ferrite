/* close_range(2) in a child that shares the descriptor table with its parent
 * (clone with CLONE_FILES). Without CLOSE_RANGE_UNSHARE the range is closed in
 * the shared table, so the parent loses it too; with CLOSE_RANGE_UNSHARE the
 * child first gets a private copy, so the parent's descriptors stay open, keep
 * their flags, and later changes in the child stay private.
 * POSIX record locks belong to the descriptor table: a thread that closes a
 * descriptor in a private copy, then or later, releases no lock its process
 * holds through the shared table, while a close in the shared table, or in a
 * table no other task uses, does. unshare(CLONE_FILES) and execve keep a table
 * no other task uses, and with it its locks. */
#include "common.h"
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/syscall.h>
#include <sys/wait.h>

#ifndef CLOSE_RANGE_UNSHARE
#define CLOSE_RANGE_UNSHARE (1U << 1)
#endif
#ifndef CLOSE_RANGE_CLOEXEC
#define CLOSE_RANGE_CLOEXEC (1U << 2)
#endif

static const char *name;
static unsigned cr_flags;
static int src;
static char stack[65536] __attribute__((aligned(16)));

static int child(void *arg) {
    (void)arg;
    char l[96];
    snprintf(l, sizeof l, "%s: child close_range 70-71", name);
    SYS(l, syscall(SYS_close_range, 70, 71, cr_flags));
    snprintf(l, sizeof l, "%s: child F_GETFD 70", name);
    SYSV(l, fcntl(70, F_GETFD));
    snprintf(l, sizeof l, "%s: child dup2 to 72", name);
    SYSV(l, dup2(src, 72));
    _exit(0);
}

static void run(const char *n, unsigned flags) {
    char l[96];
    name = n;
    cr_flags = flags;
    dup2(src, 70);
    dup2(src, 71);
    pid_t c = clone(child, stack + sizeof stack, CLONE_FILES | SIGCHLD, NULL);
    if (c < 0) { printf("%s: clone failed %s\n", n, errname(errno)); return; }
    int st = -1;
    waitpid(c, &st, 0);
    snprintf(l, sizeof l, "%s: child exited 0", n);
    CHECK(l, WIFEXITED(st) && WEXITSTATUS(st) == 0);
    snprintf(l, sizeof l, "%s: parent F_GETFD 70", n);
    SYSV(l, fcntl(70, F_GETFD));
    snprintf(l, sizeof l, "%s: parent F_GETFD 71", n);
    SYSV(l, fcntl(71, F_GETFD));
    snprintf(l, sizeof l, "%s: parent F_GETFD 72", n);
    SYSV(l, fcntl(72, F_GETFD));
    close(70);
    close(71);
    close(72);
}

#define LOCKF "/tmp/close_range_unshare_lock"

/* Whether another process sees a write lock on LOCKF (asked from a child). */
static int locked(void) {
    pid_t c = fork();
    if (c == 0) {
        int fd = open(LOCKF, O_RDWR);
        struct flock fl = { .l_type = F_WRLCK, .l_whence = SEEK_SET };
        if (fd < 0 || fcntl(fd, F_GETLK, &fl) < 0) _exit(2);
        _exit(fl.l_type == F_UNLCK ? 0 : 1);
    }
    int st = -1;
    waitpid(c, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 3;
}

static void *closer(void *arg) {
    long r = syscall(SYS_close_range, 80, 80, (unsigned)(long)arg);
    return (void *)(r == 0 ? 0L : (long)errno);
}

/* Gets a private table (close_range of an unused descriptor with
 * CLOSE_RANGE_UNSHARE, or unshare(CLONE_FILES)), then closes 80 in it. */
static void *late_closer(void *arg) {
    long r = arg ? syscall(SYS_close_range, 81, 81, CLOSE_RANGE_UNSHARE) : unshare(CLONE_FILES);
    if (r == 0) r = close(80);
    return (void *)(r == 0 ? 0L : (long)errno);
}

/* Lock LOCKF through descriptor 80, close_range 80 from this thread or from a
 * second thread sharing the table (threaded 1), close 80 in the second
 * thread's private table (threaded 2, late_closer), or call unshare(CLONE_FILES)
 * in this thread (threaded 3), then see whether the lock is still held. */
static void lock_case(const char *n, unsigned flags, int threaded) {
    char l[96];
    int fd = open(LOCKF, O_RDWR | O_CREAT | O_TRUNC, 0600);
    dup2(fd, 80);
    close(fd);
    struct flock fl = { .l_type = F_WRLCK, .l_whence = SEEK_SET };
    snprintf(l, sizeof l, "%s: F_SETLK", n);
    SYS(l, fcntl(80, F_SETLK, &fl));
    snprintf(l, sizeof l, "%s: %s", n,
             threaded == 3 ? "unshare(CLONE_FILES)" : threaded == 2 ? "close 80" : "close_range 80");
    if (threaded == 3) {
        SYS(l, unshare(CLONE_FILES));
    } else if (threaded) {
        pthread_t t;
        void *r = (void *)-1L;
        void *(*fn)(void *) = threaded == 2 ? late_closer : closer;
        if (pthread_create(&t, NULL, fn, (void *)(long)flags) == 0) pthread_join(t, &r);
        printf("%s: %s\n", l, (long)r == 0 ? "OK" : errname((int)(long)r));
    } else {
        SYS(l, syscall(SYS_close_range, 80, 80, flags));
    }
    snprintf(l, sizeof l, "%s: lock held", n);
    printf("%s %d\n", l, locked());
    snprintf(l, sizeof l, "%s: F_GETFD 80", n);
    SYSV(l, fcntl(80, F_GETFD));
    close(80);
    snprintf(l, sizeof l, "%s: lock held after close 80", n);
    printf("%s %d\n", l, locked());
    unlink(LOCKF);
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "exec-check")) {
        printf("lock, exec: lock held after exec %d\n", locked());
        return 0;
    }
    int p[2];
    if (pipe(p) < 0) { printf("pipe failed %s\n", errname(errno)); return 1; }
    src = p[0];
    run("shared", 0);
    run("unshare", CLOSE_RANGE_UNSHARE);
    run("unshare+cloexec", CLOSE_RANGE_UNSHARE | CLOSE_RANGE_CLOEXEC);
    /* the CLONE_FILES children above have exited: the table is this task's alone */
    lock_case("lock, alone, unshare", CLOSE_RANGE_UNSHARE, 0);
    lock_case("lock, alone, unshare(CLONE_FILES)", 0, 3);
    lock_case("lock, thread, no flags", 0, 1);
    lock_case("lock, thread, unshare", CLOSE_RANGE_UNSHARE, 1);
    lock_case("lock, thread, unshare+cloexec", CLOSE_RANGE_UNSHARE | CLOSE_RANGE_CLOEXEC, 1);
    lock_case("lock, thread, unshare, close later", CLOSE_RANGE_UNSHARE, 2);
    lock_case("lock, thread, unshare(CLONE_FILES), close later", 0, 2);
    /* a child takes a lock and execs this program, which asks again */
    fflush(stdout);
    pid_t c = fork();
    if (c == 0) {
        int fd = open(LOCKF, O_RDWR | O_CREAT | O_TRUNC, 0600);
        struct flock fl = { .l_type = F_WRLCK, .l_whence = SEEK_SET };
        if (fd < 0 || fcntl(fd, F_SETLK, &fl) < 0) _exit(2);
        char *args[] = { argv[0], "exec-check", NULL };
        execv(argv[0], args);
        _exit(3);
    }
    int st = -1;
    waitpid(c, &st, 0);
    CHECK("lock, exec: child exited 0", WIFEXITED(st) && WEXITSTATUS(st) == 0);
    unlink(LOCKF);
    return 0;
}
