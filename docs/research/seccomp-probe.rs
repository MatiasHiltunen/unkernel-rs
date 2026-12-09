// SPDX-License-Identifier: MIT OR Apache-2.0
// Research probe for the pinned Linux ARM64 guest. This is not a production
// sandbox policy: it permits everything except getpid, solely to test enforcement.
// It uses raw syscalls, so -1 is -EPERM rather than a libc errno convention.
#![no_std]
#![no_main]

use core::arch::asm;

#[unsafe(no_mangle)]
pub extern "C" fn rust_eh_personality() {}

unsafe fn syscall(nr: usize, a: usize, b: usize, c: usize, d: usize, e: usize) -> isize {
    let result: isize;
    unsafe {
        asm!("svc #0", in("x8") nr, inlateout("x0") a => result,
            in("x1") b, in("x2") c, in("x3") d, in("x4") e, options(nostack));
    }
    result
}

fn write(bytes: &[u8]) {
    unsafe {
        syscall(64, 1, bytes.as_ptr() as usize, bytes.len(), 0, 0);
    }
}

fn report(label: &[u8], value: isize) {
    write(label);
    let mut buffer = [0u8; 32];
    let mut pos = buffer.len();
    let mut v = value.unsigned_abs();
    loop {
        pos -= 1;
        buffer[pos] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if value < 0 {
        pos -= 1;
        buffer[pos] = b'-';
    }
    write(&buffer[pos..]);
    write(b"\n");
}

#[repr(C)]
struct Filter {
    code: u16,
    jt: u8,
    jf: u8,
    k: u32,
}
#[repr(C)]
struct Program {
    len: u16,
    filter: *const Filter,
}

#[unsafe(no_mangle)]
pub extern "C" fn _start() -> ! {
    unsafe {
        let pid_before = syscall(172, 0, 0, 0, 0, 0);
        let mode_before = syscall(167, 21, 0, 0, 0, 0);
        let nnp = syscall(167, 38, 1, 0, 0, 0);
        report(b"getpid_before=", pid_before);
        report(b"prctl_get_seccomp_before=", mode_before);
        report(b"prctl_no_new_privs=", nnp);
        let filters = [
            Filter {
                code: 0x20,
                jt: 0,
                jf: 0,
                k: 4,
            }, // seccomp_data.arch
            Filter {
                code: 0x15,
                jt: 1,
                jf: 0,
                k: 0xc000_00b7,
            }, // AArch64
            Filter {
                code: 0x06,
                jt: 0,
                jf: 0,
                k: 0x8000_0000,
            }, // KILL_PROCESS
            Filter {
                code: 0x20,
                jt: 0,
                jf: 0,
                k: 0,
            }, // seccomp_data.nr
            Filter {
                code: 0x15,
                jt: 0,
                jf: 1,
                k: 172,
            }, // getpid
            Filter {
                code: 0x06,
                jt: 0,
                jf: 0,
                k: 0x0005_0001,
            }, // ERRNO|EPERM
            Filter {
                code: 0x06,
                jt: 0,
                jf: 0,
                k: 0x7fff_0000,
            }, // ALLOW
        ];
        let program = Program {
            len: filters.len() as u16,
            filter: filters.as_ptr(),
        };
        let installed = syscall(277, 1, 0, &program as *const Program as usize, 0, 0);
        let pid_after = syscall(172, 0, 0, 0, 0, 0);
        let mode_after = syscall(167, 21, 0, 0, 0, 0);
        report(b"seccomp_set_filter=", installed);
        report(b"getpid_after=", pid_after);
        report(b"prctl_get_seccomp_after=", mode_after);
        let ok = pid_before > 0
            && mode_before == 0
            && nnp == 0
            && installed == 0
            && pid_after == -1
            && mode_after == 2;
        syscall(93, if ok { 0 } else { 1 }, 0, 0, 0, 0);
    }
    loop {}
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    write(b"probe panic\n");
    unsafe {
        syscall(93, 99, 0, 0, 0, 0);
    }
    loop {}
}
