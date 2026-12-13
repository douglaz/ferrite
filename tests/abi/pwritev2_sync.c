/* pwritev2 with RWF_DSYNC and RWF_SYNC (Linux-differential): the write is
 * made as without the flags, at the file position (offset -1, which then
 * moves) or at an explicit offset (which leaves the position alone), with
 * O_APPEND, RWF_APPEND and RWF_NOAPPEND honoured, on regular files and on a
 * pipe. */
#include "common.h"
#include <fcntl.h>
#include <sys/syscall.h>
#include <sys/uio.h>

#ifndef RWF_DSYNC
#define RWF_DSYNC 0x02
#endif
#ifndef RWF_SYNC
#define RWF_SYNC 0x04
#endif
#ifndef RWF_APPEND
#define RWF_APPEND 0x10
#endif
#ifndef RWF_NOAPPEND
#define RWF_NOAPPEND 0x20
#endif

#define PATH "/tmp/pwritev2_sync"

static long pw2(int fd, const char *a, const char *b, long off, int flags) {
    struct iovec v[2] = { { (void *)a, strlen(a) }, { (void *)b, b ? strlen(b) : 0 } };
    return syscall(SYS_pwritev2, fd, v, b ? 2 : 1, off, 0L, flags);
}

static void show(const char *name, long r, int fd) {
    printf("%s: %s pos %ld\n", name, r < 0 ? errname(errno) : (r == 0 ? "0" : "OK"),
           fd >= 0 ? (long)lseek(fd, 0, SEEK_CUR) : -1L);
    if (r > 0) printf("  wrote %ld\n", r);
}

int main(void) {
    int fd = open(PATH, O_RDWR | O_CREAT | O_TRUNC, 0600);
    CHECK("open", fd >= 0);
    errno = 0;
    show("RWF_DSYNC at position", pw2(fd, "abcd", NULL, -1, RWF_DSYNC), fd);
    errno = 0;
    show("RWF_SYNC at position", pw2(fd, "efgh", NULL, -1, RWF_SYNC), fd);
    errno = 0;
    show("RWF_DSYNC at offset 0", pw2(fd, "XY", NULL, 0, RWF_DSYNC), fd);
    errno = 0;
    show("both flags, two iovecs, at position", pw2(fd, "ij", "kl", -1, RWF_DSYNC | RWF_SYNC), fd);
    errno = 0;
    show("RWF_DSYNC, empty iovec", pw2(fd, "", NULL, -1, RWF_DSYNC), fd);

    char buf[32] = {0};
    long n = pread(fd, buf, sizeof buf - 1, 0);
    printf("contents %ld %s\n", n, buf);
    close(fd);

    int ro = open(PATH, O_RDONLY);
    errno = 0;
    show("RWF_DSYNC on O_RDONLY", pw2(ro, "zz", NULL, -1, RWF_DSYNC), ro);
    close(ro);

    int ap = open(PATH, O_WRONLY | O_APPEND);
    lseek(ap, 0, SEEK_SET);
    errno = 0;
    show("RWF_DSYNC with O_APPEND", pw2(ap, "mn", NULL, -1, RWF_DSYNC), ap);
    lseek(ap, 1, SEEK_SET);
    errno = 0;
    show("RWF_DSYNC|RWF_NOAPPEND with O_APPEND at position", pw2(ap, "N", NULL, -1, RWF_DSYNC | RWF_NOAPPEND), ap);
    close(ap);
    int rw = open(PATH, O_RDWR);
    lseek(rw, 1, SEEK_SET);
    errno = 0;
    show("RWF_DSYNC|RWF_APPEND at position", pw2(rw, "o", "p", -1, RWF_DSYNC | RWF_APPEND), rw);
    lseek(rw, 1, SEEK_SET);
    errno = 0;
    show("RWF_APPEND at position", pw2(rw, "q", NULL, -1, RWF_APPEND), rw);
    close(rw);
    fd = open(PATH, O_RDONLY);
    memset(buf, 0, sizeof buf);
    n = read(fd, buf, sizeof buf - 1);
    printf("contents %ld %s\n", n, buf);
    close(fd);
    unlink(PATH);

    int p[2];
    CHECK("pipe", pipe(p) == 0);
    errno = 0;
    long r = pw2(p[1], "pq", NULL, -1, RWF_DSYNC);
    printf("RWF_DSYNC on a pipe: %s %ld\n", r < 0 ? errname(errno) : "OK", r);
    memset(buf, 0, sizeof buf);
    n = read(p[0], buf, sizeof buf - 1);
    printf("pipe read %ld %s\n", n, buf);
    return 0;
}
