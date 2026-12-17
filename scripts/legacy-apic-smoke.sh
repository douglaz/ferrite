#!/usr/bin/env bash
# Boot on CPUs without x2APIC, without the TSC-deadline timer, and without both: the kernel
# must pick the matching local APIC and timer modes, start every CPU, and keep time.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"

W=build/legacy-apic-smoke
rm -rf "$W"
mkdir -p "$W/root/bin" "$W/root/proc" "$W/root/dev"
cargo build -q -p ferrite
cp "${BUSYBOX:-/usr/bin/busybox}" "$W/root/bin/busybox"
for a in sh cat cut grep mount nproc poweroff sleep usleep; do ln -s busybox "$W/root/bin/$a"; done

cat > "$W/root/init" << 'EOS'
#!/bin/sh
export PATH=/bin
mount -t devtmpfs devtmpfs /dev
mount -t proc proc /proc
a=$(cut -d. -f1 /proc/uptime); sleep 2; b=$(cut -d. -f1 /proc/uptime)
# forks, pipes, sleeps and TLB shootdowns on every CPU
for i in 1 2 3 4 5 6 7 8; do
  ( n=0; while [ $n -lt 25 ]; do echo $n | cat > /dev/null; usleep 1000; n=$((n+1)); done ) &
done
wait
echo "LEGACY_APIC_OK cpus=$(nproc) slept=$((b-a))"
poweroff -f
EOS
chmod +x "$W/root/init"
(cd "$W/root" && find . | sort | cpio -o -H newc -R 0:0 --quiet) > "$W/initrd.cpio"

KVM=1; if [ ! -w /dev/kvm ] || [ -n "${NO_KVM:-}" ]; then KVM=; fi
boot() { # SMP CPU-FLAGS EXPECTED-MODE
  local accel="-enable-kvm -cpu host,+invtsc,$2" log="$W/smp$1$2.log"
  if [ -z "$KVM" ]; then accel="-cpu max,$2"; fi
  timeout -s KILL "${TIMEOUT:-60}" qemu-system-x86_64 -machine q35 $accel -smp "$1" -m 1G \
    -nodefaults -nic none -display none -serial stdio -no-reboot \
    -device isa-debug-exit,iobase=0xf4,iosize=4 \
    -kernel target/x86_64-unknown-none/debug/ferrite -initrd "$W/initrd.cpio" </dev/null > "$log" 2>&1 || true
  if ! grep -q "irq: $3" "$log" || ! grep -q "LEGACY_APIC_OK cpus=$1 slept=[23]" "$log"; then
    tail -40 "$log"
    echo "[legacy-apic-smoke] FAIL ($1 CPUs, $2)"
    exit 1
  fi
}
boot 1 -x2apic,-tsc-deadline "xAPIC mode, one-shot timer"
boot 4 -x2apic,-tsc-deadline "xAPIC mode, one-shot timer"
[ -z "$KVM" ] || boot 4 -x2apic "xAPIC mode, TSC-deadline timer" # QEMU emulates no such timer
boot 4 -tsc-deadline "x2APIC mode, one-shot timer"
echo "[legacy-apic-smoke] PASS"
