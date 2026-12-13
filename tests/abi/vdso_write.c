/* The vvar page and the vDSO are mapped into every process. No process may
 * make vvar writable, and nothing a process does to its own vDSO mapping may
 * change the vDSO that other processes see. (Linux lets mprotect add
 * PROT_WRITE to the vDSO and gives the writer a private copy; a kernel that
 * refuses PROT_WRITE there prints the same lines.) The same holds for a
 * tracer's forced writes: PTRACE_POKETEXT on a tracee's vDSO changes only the
 * tracee's copy, and PTRACE_POKEDATA on its vvar fails, as it does on any
 * shared mapping without PROT_WRITE (checked on a file opened read-only). */
#include "common.h"
#include <fcntl.h>
#include <signal.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <sys/ptrace.h>
#include <sys/wait.h>

/* A byte of the ELF header's e_ident padding (EI_PAD, offsets 9-15): neither
 * the vDSO's code nor a libc's vDSO lookup reads it, so even a kernel that
 * lets the write reach the shared page does not break clock_gettime. */
#define PAD_OFF 15

int main(void) {
    volatile unsigned char *vdso = (volatile unsigned char *)getauxval(AT_SYSINFO_EHDR);
    CHECK("vdso present", vdso != NULL);
    if (!vdso) return 0;
    CHECK("vdso is ELF", vdso[0] == 0x7f && vdso[1] == 'E' && vdso[2] == 'L' && vdso[3] == 'F');

    unsigned long vs = 0, ve = 0;
    char line[512];
    FILE *m = fopen("/proc/self/maps", "r");
    while (m && fgets(line, sizeof line, m)) {
        if (strstr(line, "[vvar]\n")) { sscanf(line, "%lx-%lx", &vs, &ve); break; }
    }
    if (m) fclose(m);
    CHECK("vvar found", vs != 0 && ve > vs);
    if (vs) {
        int r = mprotect((void *)vs, ve - vs, PROT_READ | PROT_WRITE);
        CHECK("mprotect vvar PROT_WRITE refused", r != 0);
        if (r == 0) mprotect((void *)vs, ve - vs, PROT_READ);
    }

    /* A child makes its vDSO page writable if the kernel lets it, changes
     * one byte, and waits; the parent then reads the same byte in its own
     * vDSO. The child puts the byte back before it exits. */
    unsigned char orig = vdso[PAD_OFF];
    int done[2], go[2];
    if (pipe(done) < 0 || pipe(go) < 0) { printf("pipe failed %s\n", errname(errno)); return 1; }
    pid_t c = fork();
    if (c < 0) { printf("fork failed %s\n", errname(errno)); return 1; }
    if (c == 0) {
        void *page = (void *)vdso;
        int w = mprotect(page, 4096, PROT_READ | PROT_WRITE | PROT_EXEC) == 0;
        if (w) vdso[PAD_OFF] = orig ^ 0xff;
        char ch = 'w';
        write(done[1], &ch, 1);
        read(go[0], &ch, 1);
        if (w) vdso[PAD_OFF] = orig;
        _exit(0);
    }
    char ch;
    read(done[0], &ch, 1);
    CHECK("vdso unchanged while a child writes its copy", vdso[PAD_OFF] == orig);
    write(go[1], "g", 1);
    waitpid(c, NULL, 0);
    CHECK("vdso unchanged after the child exits", vdso[PAD_OFF] == orig);

    /* A tracer flips the same byte in a stopped tracee's vDSO, through the
     * aligned word that holds it (offsets 8-15, the byte is the word's last),
     * then puts it back; writes a vvar word with the value it holds; and
     * writes the first word of a read-only shared mapping of a file opened
     * O_RDONLY. */
    int fd = open("/tmp/vdso_write_file", O_RDWR | O_CREAT | O_TRUNC, 0600);
    CHECK("file written", fd >= 0 && write(fd, "abcdefgh", 8) == 8);
    close(fd);
    fd = open("/tmp/vdso_write_file", O_RDONLY);
    volatile unsigned long *fm = mmap(NULL, 4096, PROT_READ, MAP_SHARED, fd, 0);
    CHECK("file mapped shared read-only", fd >= 0 && fm != MAP_FAILED);
    unsigned long fword = fm != MAP_FAILED ? fm[0] : 0;
    pid_t t = fork();
    if (t < 0) { printf("fork failed %s\n", errname(errno)); return 1; }
    if (t == 0) {
        ptrace(PTRACE_TRACEME, 0, NULL, NULL);
        raise(SIGSTOP);
        _exit(0);
    }
    int st = 0;
    waitpid(t, &st, 0);
    CHECK("tracee stopped", WIFSTOPPED(st));
    unsigned long waddr = (unsigned long)vdso + 8;
    unsigned long word = *(volatile unsigned long *)waddr;
    unsigned long poked = word ^ (0xffUL << 56);
    errno = 0;
    long r = ptrace(PTRACE_POKETEXT, t, (void *)waddr, (void *)poked);
    printf("POKETEXT tracee's vdso: %s\n", r == 0 ? "OK" : errname(errno));
    errno = 0;
    long got = ptrace(PTRACE_PEEKTEXT, t, (void *)waddr, NULL);
    CHECK("tracee's vdso holds the poked word", errno == 0 && (unsigned long)got == poked);
    CHECK("vdso unchanged after a tracer pokes the tracee's", vdso[PAD_OFF] == orig);
    ptrace(PTRACE_POKETEXT, t, (void *)waddr, (void *)word);
    if (vs) {
        unsigned long vaddr = vs + 4096 - 8;
        unsigned long vword = *(volatile unsigned long *)vaddr;
        errno = 0;
        r = ptrace(PTRACE_POKEDATA, t, (void *)vaddr, (void *)vword);
        printf("POKEDATA tracee's vvar: %s\n", r == 0 ? "OK" : errname(errno));
    }
    if (fm != MAP_FAILED) {
        errno = 0;
        r = ptrace(PTRACE_POKEDATA, t, (void *)fm, (void *)~fword);
        printf("POKEDATA read-only shared file mapping: %s\n", r == 0 ? "OK" : errname(errno));
        CHECK("read-only file unchanged", fm[0] == fword);
        munmap((void *)fm, 4096);
    }
    close(fd);
    unlink("/tmp/vdso_write_file");
    kill(t, SIGKILL);
    waitpid(t, NULL, 0);
    CHECK("vdso unchanged after the tracee exits", vdso[PAD_OFF] == orig);
    return 0;
}
