/* procfs: /proc/self links and files, /proc/<pid>, status fields, stat
 * fields, cmdline/environ/comm, fd and fdinfo dirs, maps, mounts, meminfo,
 * cpuinfo presence, uptime/loadavg format, zombie and missing pids. */
#include "common.h"
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <pthread.h>

static char *slurp(const char *p, size_t *len) {
    static char buf[65536];
    int fd = open(p, O_RDONLY);
    if (fd < 0) { if (len) *len = 0; return NULL; }
    size_t t = 0; ssize_t n;
    while ((n = read(fd, buf + t, sizeof buf - 1 - t)) > 0) t += n;
    close(fd);
    buf[t] = 0;
    if (len) *len = t;
    return buf;
}
static const char *field(const char *text, const char *key) {
    static char v[256];
    const char *p = text ? strstr(text, key) : NULL;
    if (!p) return "(missing)";
    p += strlen(key);
    while (*p == ' ' || *p == '\t') p++;
    size_t i = 0;
    while (p[i] && p[i] != '\n' && i < sizeof v - 1) { v[i] = p[i]; i++; }
    v[i] = 0;
    return v;
}

/* The thread left behind when its leader exits: waits for the leader to be
 * gone, then execs this program again in mode zexec_mode. */
static int zexec_pipe[2];
static char *zexec_mode;
static void *zexec_thread(void *arg) {
    char **argv = arg, c;
    read(zexec_pipe[0], &c, 1);
    usleep(50000);
    char *args[] = { argv[0], zexec_mode, NULL };
    execv(argv[0], args);
    _exit(1);
}

/* Started by the exec'd program, which then exits alone: renames itself and
 * outlives it. */
static void *zworker_thread(void *arg) {
    (void)arg;
    prctl(PR_SET_NAME, "zworker");
    usleep(50000);
    _exit(5);
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "zexec-exit")) _exit(4);
    if (argc > 1 && !strcmp(argv[1], "zexec-worker")) {
        pthread_t th;
        if (pthread_create(&th, NULL, zworker_thread, NULL) != 0) _exit(1);
        syscall(SYS_exit, 0);
        _exit(1);
    }
    char buf[512], path[128];
    ssize_t n;
    pid_t me = getpid();

    n = readlink("/proc/self", buf, sizeof buf - 1);
    buf[n > 0 ? n : 0] = 0;
    printf("/proc/self -> own pid %d\n", atoi(buf) == me);
    n = readlink("/proc/thread-self", buf, sizeof buf - 1);
    printf("/proc/thread-self readable %d\n", n > 0);
    n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    buf[n > 0 ? n : 0] = 0;
    printf("exe %s\n", buf);
    chdir("/tmp");
    n = readlink("/proc/self/cwd", buf, sizeof buf - 1);
    buf[n > 0 ? n : 0] = 0;
    printf("cwd %s\n", buf);
    n = readlink("/proc/self/root", buf, sizeof buf - 1);
    buf[n > 0 ? n : 0] = 0;
    printf("root %s\n", buf);
    snprintf(path, sizeof path, "/proc/%d/exe", me);
    n = readlink(path, buf, sizeof buf - 1);
    buf[n > 0 ? n : 0] = 0;
    printf("/proc/<pid>/exe %s\n", buf);

    /* fds */
    int fd = open("/tmp/procfs_file", O_CREAT | O_RDWR | O_TRUNC, 0644);
    snprintf(path, sizeof path, "/proc/self/fd/%d", fd);
    n = readlink(path, buf, sizeof buf - 1);
    buf[n > 0 ? n : 0] = 0;
    printf("fd link %s\n", buf);
    int p[2]; pipe(p);
    snprintf(path, sizeof path, "/proc/self/fd/%d", p[0]);
    n = readlink(path, buf, sizeof buf - 1);
    buf[n > 0 ? n : 0] = 0;
    printf("pipe link starts pipe:[ %d\n", strncmp(buf, "pipe:[", 6) == 0);
    n = readlink("/proc/self/fd/0", buf, sizeof buf - 1);
    buf[n > 0 ? n : 0] = 0;
    printf("fd0 %s\n", buf);
    /* reopen through /proc/self/fd */
    write(fd, "via-proc", 8);
    snprintf(path, sizeof path, "/proc/self/fd/%d", fd);
    int fd2 = open(path, O_RDONLY);
    memset(buf, 0, sizeof buf);
    read(fd2, buf, 8);
    printf("reopen via /proc/self/fd: %s (own offset %d)\n", buf, lseek(fd2, 0, SEEK_CUR) == 8);
    close(fd2);
    DIR *d = opendir("/proc/self/fd");
    int cnt = 0;
    struct dirent *e;
    while ((e = readdir(d))) if (e->d_name[0] != '.') cnt++;
    closedir(d);
    printf("fd dir entries (0,1,2,file,pipe x2,dir) %d\n", cnt);
    snprintf(path, sizeof path, "/proc/self/fdinfo/%d", fd);
    lseek(fd, 3, SEEK_SET);
    char *fi = slurp(path, NULL);
    printf("fdinfo pos: %s\n", field(fi, "pos:"));
    printf("fdinfo flags present %d\n", fi && strstr(fi, "flags:") != NULL);
    close(fd);

    /* status */
    prctl(PR_SET_NAME, "procfs-test");
    char *st = slurp("/proc/self/status", NULL);
    printf("status Name: %s\n", field(st, "Name:"));
    printf("status State: %s\n", field(st, "State:"));
    printf("status Pid matches %d\n", atoi(field(st, "\nPid:")) == me);
    printf("status PPid matches %d\n", atoi(field(st, "PPid:")) == getppid());
    printf("status Tgid matches %d\n", atoi(field(st, "Tgid:")) == me);
    printf("status Uid: %s\n", field(st, "Uid:"));
    printf("status Gid: %s\n", field(st, "Gid:"));
    printf("status Threads: %s\n", field(st, "Threads:"));
    printf("status VmRSS present %d\n", st && strstr(st, "VmRSS:") != NULL);
    printf("status SigCgt: %s\n", field(st, "SigCgt:"));
    char comm[64] = {0};
    fd = open("/proc/self/comm", O_RDONLY);
    read(fd, comm, sizeof comm - 1);
    close(fd);
    printf("comm %s", comm);
    fd = open("/proc/self/comm", O_WRONLY);
    write(fd, "renamed", 7);
    close(fd);
    prctl(PR_GET_NAME, comm);
    printf("comm write -> PR_GET_NAME %s\n", comm);

    /* stat */
    char *sp = slurp("/proc/self/stat", NULL);
    char *rp = sp ? strrchr(sp, ')') : NULL;
    printf("stat pid matches %d\n", sp && atoi(sp) == me);
    printf("stat comm in parens %d\n", sp && strstr(sp, "(renamed)") != NULL);
    char state = 0; int ppid = 0, pgrp = 0, sess = 0;
    if (rp) sscanf(rp + 2, "%c %d %d %d", &state, &ppid, &pgrp, &sess);
    printf("stat state %c ppid ok %d pgrp ok %d session ok %d\n", state, ppid == getppid(), pgrp == getpgrp(), sess == getsid(0));
    int fields = 0;
    if (rp) for (char *q = rp + 1; *q; q++) if (*q == ' ') fields++;
    printf("stat field count after comm %d\n", fields);
    char *sm = slurp("/proc/self/statm", NULL);
    long sz = 0, res = 0;
    if (sm) sscanf(sm, "%ld %ld", &sz, &res);
    printf("statm size>=resident>0 %d\n", sz >= res && res > 0);

    /* cmdline / environ */
    size_t len;
    char *cl = slurp("/proc/self/cmdline", &len);
    printf("cmdline len==strlen(argv0)+1 %d starts with argv0 %d\n", len == strlen(argv[0]) + 1, cl && !strcmp(cl, argv[0]));
    pid_t c = fork();
    if (c == 0) {
        char *av[] = {"/bin/sh", "-c", "cat /proc/self/cmdline | tr '\\0' ' '; echo; cat /proc/self/environ | tr '\\0' '\\n' | sort", NULL};
        char *ev[] = {"ZED=last", "ALPHA=1", NULL};
        execve("/bin/sh", av, ev);
        _exit(127);
    }
    waitpid(c, NULL, 0);

    /* maps */
    void *m = mmap(NULL, 8192, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    char *maps = slurp("/proc/self/maps", NULL);
    snprintf(path, sizeof path, "%lx-%lx r--p", (unsigned long)m, (unsigned long)m + 8192);
    printf("maps has anon mapping %d\n", maps && strstr(maps, path) != NULL);
    printf("maps has [stack] %d [heap or vdso] %d exe %d\n", maps && strstr(maps, "[stack]") != NULL,
           maps && (strstr(maps, "[vdso]") != NULL), maps && strstr(maps, "/tests/procfs") != NULL);
    int lines = 0, wellformed = 1;
    for (char *q = maps; q && *q; ) {
        char *nl = strchr(q, '\n');
        unsigned long lo, hi; char perms[8];
        if (sscanf(q, "%lx-%lx %7s", &lo, &hi, perms) != 3 || lo >= hi || strlen(perms) != 4) wellformed = 0;
        lines++;
        q = nl ? nl + 1 : q + strlen(q);
    }
    printf("maps wellformed %d lines>=5 %d\n", wellformed, lines >= 5);

    /* other pids */
    c = fork();
    if (c == 0) { pause(); _exit(0); }
    snprintf(path, sizeof path, "/proc/%d/status", c);
    usleep(10000);
    st = slurp(path, NULL);
    printf("child status State: %s\n", field(st, "State:"));
    printf("child PPid is me %d\n", atoi(field(st, "PPid:")) == me);
    kill(c, SIGKILL);
    usleep(20000);
    siginfo_t zi;
    memset(&zi, 0, sizeof zi);
    int zr = waitid(P_PID, c, &zi, WEXITED | WNOWAIT); /* dead, not reaped */
    CHECK("zombie waitid killed", zr == 0 && zi.si_pid == c && zi.si_code == CLD_KILLED && zi.si_status == SIGKILL);
    st = slurp(path, NULL);
    printf("zombie State: %s\n", field(st, "State:"));
    printf("zombie Name: %s\n", field(st, "Name:"));
    waitpid(c, NULL, 0);
    /* a child that exited normally is a zombie the same way until reaped */
    pid_t ez = fork();
    if (ez == 0) _exit(3);
    char epath[64];
    snprintf(epath, sizeof epath, "/proc/%d/status", ez);
    memset(&zi, 0, sizeof zi);
    zr = waitid(P_PID, ez, &zi, WEXITED | WNOWAIT);
    CHECK("exited zombie waitid", ez > 0 && zr == 0 && zi.si_pid == ez && zi.si_code == CLD_EXITED && zi.si_status == 3);
    char *est = slurp(epath, NULL);
    printf("exited zombie State: %s\n", field(est, "State:"));
    printf("exited zombie Name: %s\n", field(est, "Name:"));
    waitpid(ez, NULL, 0);
    /* a non-leader thread execs after its leader has exited, then exits: the
     * zombie is named after the program it ran last, not the leader */
    pid_t xz = fork();
    if (xz == 0) {
        prctl(PR_SET_NAME, "zleader");
        zexec_mode = "zexec-exit";
        pthread_t th;
        if (pipe(zexec_pipe) != 0 || pthread_create(&th, NULL, zexec_thread, argv) != 0) _exit(1);
        write(zexec_pipe[1], "x", 1);
        syscall(SYS_exit, 0); /* the leader alone */
        _exit(1);
    }
    snprintf(epath, sizeof epath, "/proc/%d/status", xz);
    memset(&zi, 0, sizeof zi);
    zr = waitid(P_PID, xz, &zi, WEXITED | WNOWAIT);
    CHECK("exec'd zombie waitid", xz > 0 && zr == 0 && zi.si_pid == xz && zi.si_code == CLD_EXITED && zi.si_status == 4);
    est = slurp(epath, NULL);
    printf("exec'd zombie State: %s\n", field(est, "State:"));
    printf("exec'd zombie Name: %s\n", field(est, "Name:"));
    waitpid(xz, NULL, 0);
    /* the same, but the exec'd program starts a worker and exits before it: the
     * thread that exec'd is the leader now, so the zombie keeps its name */
    xz = fork();
    if (xz == 0) {
        prctl(PR_SET_NAME, "zleader");
        zexec_mode = "zexec-worker";
        pthread_t th;
        if (pipe(zexec_pipe) != 0 || pthread_create(&th, NULL, zexec_thread, argv) != 0) _exit(1);
        write(zexec_pipe[1], "x", 1);
        syscall(SYS_exit, 0);
        _exit(1);
    }
    snprintf(epath, sizeof epath, "/proc/%d/status", xz);
    memset(&zi, 0, sizeof zi);
    zr = waitid(P_PID, xz, &zi, WEXITED | WNOWAIT);
    CHECK("exec'd worker zombie waitid", xz > 0 && zr == 0 && zi.si_pid == xz && zi.si_code == CLD_EXITED && zi.si_status == 5);
    est = slurp(epath, NULL);
    printf("exec'd worker zombie State: %s\n", field(est, "State:"));
    printf("exec'd worker zombie Name: %s\n", field(est, "Name:"));
    waitpid(xz, NULL, 0);
    struct stat sst;
    errno = 0;
    printf("reaped pid dir gone: %s\n", stat(path, &sst) < 0 ? errname(errno) : "exists");
    printf("pid 999999: %s\n", open("/proc/999999/status", O_RDONLY) < 0 ? errname(errno) : "exists");
    printf("/proc/1 exists %d\n", stat("/proc/1", &sst) == 0 && S_ISDIR(sst.st_mode));
    /* readdir of /proc lists our pid */
    d = opendir("/proc");
    int found = 0, self = 0;
    while ((e = readdir(d))) { if (atoi(e->d_name) == me) found = 1; if (!strcmp(e->d_name, "self")) self = 1; }
    closedir(d);
    printf("/proc lists my pid %d and self %d\n", found, self);
    /* task dir */
    snprintf(path, sizeof path, "/proc/self/task/%d", me);
    printf("task/<tid> exists %d\n", stat(path, &sst) == 0);

    /* system files */
    char *mi = slurp("/proc/meminfo", NULL);
    printf("meminfo MemTotal>0 %d MemFree present %d MemAvailable present %d\n", atol(field(mi, "MemTotal:")) > 0,
           mi && strstr(mi, "MemFree:") != NULL, mi && strstr(mi, "MemAvailable:") != NULL);
    char *ci = slurp("/proc/cpuinfo", NULL);
    printf("cpuinfo processor line %d flags line %d\n", ci && strstr(ci, "processor") != NULL, ci && strstr(ci, "flags") != NULL);
    char *up = slurp("/proc/uptime", NULL);
    double u1 = -1, u2 = -1;
    if (up) sscanf(up, "%lf %lf", &u1, &u2);
    printf("uptime two numbers %d\n", u1 > 0 && u2 >= 0);
    char *la = slurp("/proc/loadavg", NULL);
    double l1, l2, l3; int r1, r2, lastpid;
    printf("loadavg format %d\n", la && sscanf(la, "%lf %lf %lf %d/%d %d", &l1, &l2, &l3, &r1, &r2, &lastpid) == 6);
    char *mo = slurp("/proc/mounts", NULL);
    printf("mounts has proc on /proc %d tmpfs on /tmp %d\n", mo && strstr(mo, "proc /proc proc") != NULL, mo && strstr(mo, " /tmp tmpfs") != NULL);
    printf("self/mounts same %d\n", slurp("/proc/self/mounts", NULL) != NULL);
    char *fsy = slurp("/proc/filesystems", NULL);
    printf("filesystems lists tmpfs %d proc %d\n", fsy && strstr(fsy, "tmpfs") != NULL, fsy && strstr(fsy, "proc") != NULL);
    char *ver = slurp("/proc/version", NULL);
    printf("version starts 'Linux version' %d\n", ver && !strncmp(ver, "Linux version", 13));
    char *ost = slurp("/proc/sys/kernel/ostype", NULL);
    printf("ostype %s", ost ? ost : "(missing)\n");
    char *pm = slurp("/proc/sys/kernel/pid_max", NULL);
    printf("pid_max>0 %d\n", pm && atoi(pm) > 0);
    char *om = slurp("/proc/sys/vm/overcommit_memory", NULL);
    printf("overcommit_memory %s", om ? om : "(missing)\n");
    char *ps = slurp("/proc/stat", NULL);
    printf("/proc/stat cpu line %d btime %d\n", ps && !strncmp(ps, "cpu ", 4), ps && strstr(ps, "btime") != NULL);

    /* writes to read-only proc files fail */
    errno = 0;
    fd = open("/proc/self/status", O_WRONLY);
    printf("open status for write: %s\n", fd < 0 ? errname(errno) : "OK");
    errno = 0;
    printf("create file in /proc: %s\n", open("/proc/newfile", O_CREAT | O_WRONLY, 0644) < 0 ? errname(errno) : "OK");
    return 0;
}
