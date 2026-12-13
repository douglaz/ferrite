/* /proc/sys/kernel/random/boot_id is one random UUID for the whole boot:
 * every read, from any process, returns the same value. uuid, next to it,
 * is a new random UUID on every read. Never prints the values themselves. */
#include "common.h"
#include <fcntl.h>
#include <sys/wait.h>

#define BOOT_ID "/proc/sys/kernel/random/boot_id"
#define UUID "/proc/sys/kernel/random/uuid"

/* Reads the whole file into b (NUL-terminated); returns its length or -1. */
static int slurp(const char *p, char *b, size_t sz) {
    int fd = open(p, O_RDONLY);
    if (fd < 0) return -1;
    size_t t = 0; ssize_t n;
    while (t < sz - 1 && (n = read(fd, b + t, sz - 1 - t)) > 0) t += n;
    close(fd);
    b[t] = 0;
    return (int)t;
}

/* xxxxxxxx-xxxx-4xxx-[89ab]xxx-xxxxxxxxxxxx followed by a newline */
static int is_v4_uuid(const char *s) {
    for (int i = 0; i < 36; i++) {
        char c = s[i];
        if (i == 8 || i == 13 || i == 18 || i == 23) { if (c != '-') return 0; }
        else if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
    }
    return s[14] == '4' && strchr("89ab", s[19]) != NULL && s[36] == '\n' && s[37] == 0;
}

int main(void) {
    char a[64] = "", b[64] = "", c[64] = "";
    printf("boot_id length %d\n", slurp(BOOT_ID, a, sizeof a));
    CHECK("boot_id is a v4 uuid", is_v4_uuid(a));
    slurp(BOOT_ID, b, sizeof b);
    CHECK("boot_id second read equal", strcmp(a, b) == 0);

    int p[2];
    SYS("pipe", pipe(p));
    pid_t pid = fork();
    if (pid == 0) {
        char x[64];
        int n = slurp(BOOT_ID, x, sizeof x);
        if (n > 0) write(p[1], x, n);
        _exit(0);
    }
    close(p[1]);
    int t = 0, n;
    while (t < (int)sizeof c - 1 && (n = read(p[0], c + t, sizeof c - 1 - t)) > 0) t += n;
    c[t] = 0;
    close(p[0]);
    waitpid(pid, NULL, 0);
    CHECK("boot_id equal in child process", strcmp(a, c) == 0);

    printf("uuid length %d\n", slurp(UUID, a, sizeof a));
    CHECK("uuid is a v4 uuid", is_v4_uuid(a));
    slurp(UUID, b, sizeof b);
    CHECK("uuid second read differs", strcmp(a, b) != 0);
    return 0;
}
