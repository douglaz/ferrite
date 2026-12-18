#!/usr/bin/env bash
# FAT32 on a USB disk: a write whose source is a mapping of a file on the same disk, one file
# through two opens, and a disk that fills up in the middle of a write.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"

W=build/fat32-smoke
rm -rf "$W"
mkdir -p "$W/root/dev" "$W/root/mnt"
cargo build -q -p ferrite

cat > "$W/init.c" << 'EOS'
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/reboot.h>
#include <sys/stat.h>
#include <unistd.h>
#define M (1 << 20)
static char a[2 * M], b[2 * M];
static int bad;
static void ck(const char *what, int ok) { printf("fat32: %s %s\n", what, ok ? "ok" : "FAILED"); bad += !ok; }
static int holds(const char *path, long n) {
  int fd = open(path, O_RDONLY);
  long r, got = 0;
  while ((r = read(fd, b + got, sizeof b - got)) > 0) got += r;
  close(fd);
  return got == n && !memcmp(a, b, n);
}
static void *half(void *odd) { // every second 64 KiB of the file, through an open of its own
  int fd = open("/mnt/two", O_WRONLY);
  for (long i = (long)odd; i < 32; i += 2) pwrite(fd, a + i * 65536, 65536, i * 65536);
  return (void *)(long)close(fd);
}
int main(void) {
  mount("devtmpfs", "/dev", "devtmpfs", 0, 0);
  dup2(dup2(open("/dev/console", O_RDWR), 1), 2);
  for (int i = 0; i < 100 && mount("/dev/sda", "/mnt", "vfat", 0, 0); i++) usleep(100000);
  for (long i = 0; i < 2 * M; i++) a[i] = i * 2654435761u >> 13;

  int f = open("/mnt/src", O_RDWR | O_CREAT, 0644), g = open("/mnt/dst", O_RDWR | O_CREAT, 0644);
  write(f, a, M);
  ck("write from a mapping", write(g, mmap(0, M, PROT_READ, MAP_PRIVATE, f, 0), M) == M && holds("/mnt/dst", M));

  struct stat st;
  f = open("/mnt/one", O_RDWR | O_CREAT, 0644), g = open("/mnt/one", O_WRONLY | O_APPEND);
  write(f, a, 9000), write(g, a + 9000, 9000), pwrite(f, a + 18000, 9000, 18000);
  ck("two opens", !fstat(g, &st) && st.st_size == 27000 && holds("/mnt/one", 27000));

  pthread_t t[2];
  close(open("/mnt/two", O_RDWR | O_CREAT, 0644));
  for (long i = 0; i < 2; i++) pthread_create(&t[i], 0, half, (void *)i);
  for (int i = 0; i < 2; i++) pthread_join(t[i], 0);
  ck("two writers", holds("/mnt/two", 2 * M));

  long sum = 0, r;
  f = open("/mnt/full", O_RDWR | O_CREAT, 0644);
  while ((r = write(f, a, M)) == M) sum += r;
  sum += r;
  ck("short write", r > 0 && lseek(f, 0, SEEK_CUR) == sum && !fstat(f, &st) && st.st_size == sum);
  ck("full disk", write(f, a, M) == -1 && errno == ENOSPC && lseek(f, 0, SEEK_CUR) == sum);
  printf(bad ? "FAT32_BAD\n" : "FAT32_OK\n");
  sync();
  umount("/mnt");
  reboot(RB_POWER_OFF);
}
EOS
musl-gcc -O2 -static -pthread -o "$W/root/init" "$W/init.c"
(cd "$W/root" && find . | sort | cpio -o -H newc -R 0:0 --quiet) > "$W/initrd.cpio"
truncate -s 12345344 "$W/disk.img"
mkfs.vfat -F 32 -s 8 "$W/disk.img" > /dev/null

timeout -s KILL "${TIMEOUT:-60}" qemu-system-x86_64 -machine q35 -enable-kvm -cpu host,+invtsc -smp 4 -m 512M \
  -nodefaults -nic none -display none -serial stdio -no-reboot \
  -device qemu-xhci,id=xhci -drive file="$W/disk.img",format=raw,if=none,id=d1 \
  -device usb-storage,bus=xhci.0,drive=d1 -device isa-debug-exit,iobase=0xf4,iosize=4 \
  -kernel target/x86_64-unknown-none/debug/ferrite -initrd "$W/initrd.cpio" </dev/null > "$W/serial.log" 2>&1 || true
grep "fat32: .* \(ok\|FAILED\)" "$W/serial.log" || true
if ! grep -q FAT32_OK "$W/serial.log"; then
  tail -30 "$W/serial.log"
  echo "[fat32-smoke] FAIL"
  exit 1
fi
echo "[fat32-smoke] PASS"
