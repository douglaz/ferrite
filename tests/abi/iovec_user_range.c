/* readv/writev/preadv/pwritev refuse an iovec that points into kernel space
 * (Linux-differential): Linux checks every entry when it imports the iovec
 * array and fails the whole call with EFAULT before any copy. /dev/null
 * never touches the buffer, so it shows the import check without risking
 * kernel memory on a kernel that lacks it. */
#define _GNU_SOURCE
#include "common.h"
#include <fcntl.h>
#include <sys/uio.h>

/* The start of the kernel half (canonical, never user space). */
#define KADDR ((void *)0xffff800000000000UL)

int main(void) {
    char b[8] = {0}, r[16];
    int n = open("/dev/null", O_RDWR);
    CHECK("open /dev/null", n >= 0);
    struct iovec user = { b, 1 }, kern = { KADDR, 1 };
    SYSV("readv /dev/null user", readv(n, &user, 1));
    SYS("readv /dev/null kernel", readv(n, &kern, 1));
    SYS("preadv /dev/null kernel", preadv(n, &kern, 1, 0));
    SYSV("writev /dev/null user", writev(n, &user, 1));
    SYS("writev /dev/null kernel", writev(n, &kern, 1));
    SYS("pwritev /dev/null kernel", pwritev(n, &kern, 1, 0));
    struct iovec mixed[2] = { { b, 1 }, { KADDR, 1 } };
    SYS("writev /dev/null user+kernel", writev(n, mixed, 2));
    close(n);

    int p[2];
    CHECK("pipe", pipe2(p, O_NONBLOCK) == 0);
    struct iovec w[2] = { { b, 1 }, { KADDR, 8 } };
    SYS("writev pipe user+kernel", writev(p[1], w, 2));
    SYSV("pipe holds nothing", read(p[0], r, sizeof r));
    close(p[0]);
    close(p[1]);
    return 0;
}
