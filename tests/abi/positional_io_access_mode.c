/* copy_file_range, sendfile, preadv with an offset, and readv and writev
 * even with nothing to transfer, honour the descriptor's access mode
 * (Linux-differential): reading needs a descriptor open for reading, writing
 * one open for writing, else EBADF; nothing is copied. A descriptor opened
 * with access mode 3 (ioctl only) is neither. */
#define _GNU_SOURCE
#include "common.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/sendfile.h>
#include <sys/uio.h>

#define SRC "/tmp/pio_src"
#define DST "/tmp/pio_dst"

static long size_of(const char *p) {
    int fd = open(p, O_RDONLY);
    if (fd < 0) return -1;
    long n = lseek(fd, 0, SEEK_END);
    close(fd);
    return n;
}

int main(void) {
    int s = open(SRC, O_RDWR | O_CREAT | O_TRUNC, 0600);
    CHECK("create src", s >= 0 && write(s, "abcdefgh", 8) == 8);
    close(s);
    int d = open(DST, O_RDWR | O_CREAT | O_TRUNC, 0600);
    CHECK("create dst", d >= 0);
    close(d);

    int src_ro = open(SRC, O_RDONLY), src_wo = open(SRC, O_WRONLY);
    int dst_ro = open(DST, O_RDONLY), dst_rw = open(DST, O_RDWR);
    CHECK("opens", src_ro >= 0 && src_wo >= 0 && dst_ro >= 0 && dst_rw >= 0);
    loff_t oi = 0, oo = 0;

    /* copy_file_range: into a read-only descriptor, from a write-only one */
    SYS("copy_file_range to O_RDONLY, offsets", copy_file_range(src_ro, &oi, dst_ro, &oo, 8, 0));
    SYS("copy_file_range to O_RDONLY, no offsets", copy_file_range(src_ro, NULL, dst_ro, NULL, 8, 0));
    oi = 0; oo = 0;
    SYS("copy_file_range from O_WRONLY, offsets", copy_file_range(src_wo, &oi, dst_rw, &oo, 8, 0));
    printf("dst size after refused copies: %ld\n", size_of(DST));
    oi = 0; oo = 0;
    SYSV("copy_file_range allowed", copy_file_range(src_ro, &oi, dst_rw, &oo, 8, 0));

    /* sendfile: from a write-only descriptor with an offset, into a read-only one */
    off_t so = 0;
    SYS("sendfile from O_WRONLY, offset", sendfile(dst_rw, src_wo, &so, 8));
    so = 0;
    SYS("sendfile to O_RDONLY, offset", sendfile(dst_ro, src_ro, &so, 8));

    /* preadv with an offset on a write-only descriptor */
    char b[8];
    struct iovec v = { b, sizeof b };
    SYS("preadv O_WRONLY", preadv(src_wo, &v, 1, 0));
    SYS("pread O_WRONLY", pread(src_wo, b, sizeof b, 0));

    /* access mode 3: open for ioctl only, so neither read nor write */
    int src_io = open(SRC, 3);
    CHECK("open access mode 3", src_io >= 0);
    oi = 0; oo = 0;
    SYS("mode 3: read", read(src_io, b, sizeof b));
    SYS("mode 3: write", write(src_io, "zz", 2));
    SYS("mode 3: pread", pread(src_io, b, sizeof b, 0));
    SYS("mode 3: pwrite", pwrite(src_io, "zz", 2, 0));
    SYS("mode 3: preadv", preadv(src_io, &v, 1, 0));
    SYS("mode 3: pwritev", pwritev(src_io, &v, 1, 0));
    /* vectored I/O with nothing to transfer still checks the access mode */
    struct iovec e = { b, 0 };
    SYS("mode 3: readv empty", readv(src_io, &e, 1));
    SYS("mode 3: writev empty", writev(src_io, &e, 1));
    SYS("mode 3: readv no vectors", readv(src_io, &e, 0));
    SYS("mode 3: writev no vectors", writev(src_io, &e, 0));
    SYS("O_WRONLY: readv empty", readv(src_wo, &e, 1));
    SYS("O_RDONLY: writev empty", writev(src_ro, &e, 1));
    SYSV("O_RDONLY: readv empty", readv(src_ro, &e, 1));
    SYS("mode 3: copy_file_range from", copy_file_range(src_io, &oi, dst_rw, &oo, 8, 0));
    oi = 0; oo = 0;
    SYS("mode 3: copy_file_range to", copy_file_range(dst_rw, &oi, src_io, &oo, 8, 0));
    so = 0;
    SYS("mode 3: sendfile from", sendfile(dst_rw, src_io, &so, 8));
    SYS("mode 3: ftruncate", ftruncate(src_io, 0));
    SYS("mode 3: mmap", mmap(NULL, 4096, PROT_READ, MAP_PRIVATE, src_io, 0));
    struct flock fl = { .l_type = F_RDLCK, .l_whence = SEEK_SET };
    SYS("mode 3: F_SETLK read lock", fcntl(src_io, F_SETLK, &fl));
    printf("src size after mode 3 calls: %ld\n", size_of(SRC));
    close(src_io);

    close(src_ro); close(src_wo); close(dst_ro); close(dst_rw);
    unlink(SRC);
    unlink(DST);
    return 0;
}
