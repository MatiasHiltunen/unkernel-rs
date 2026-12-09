// SPDX-License-Identifier: MIT OR Apache-2.0
// A firmware-independent ARM64 payload for the system-machine bring-up profile.
// It enables the PL011 transmitter, prints a message, then calls PSCI SYSTEM_OFF.
.section .text
.global _start
_start:
    mov x0, #0x09000000
    mov w1, #0x301
    str w1, [x0, #0x30]
    adr x2, message
1:
    ldrb w1, [x2], #1
    cbz w1, 2f
    str w1, [x0]
    b 1b
2:
    movz x0, #8
    movk x0, #0x8400, lsl #16
    hvc #0
3:
    b 3b
message:
    .asciz "ARM64 system machine: EL1 execution, UART, PSCI shutdown\n"
