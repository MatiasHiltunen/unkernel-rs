"""Boot a Linux 7.x Wasm micro-VM from Python and connect to it with real OpenSSH.

Usage:
    pip install unkernel-rs
    python bindings/python/examples/ssh_into_vm.py

Zero Docker, zero KVM, zero root!
"""

import os
import subprocess
import tempfile

import unkernel_rs

SSH_PORT = 2222

with tempfile.TemporaryDirectory() as tmpdir:
    key_path = os.path.join(tmpdir, "id_ed25519")
    subprocess.run(
        ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", key_path],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    pub_key = open(f"{key_path}.pub", encoding="utf-8").read().strip()

    print("Booting Linux 7.x Wasm micro-VM...")
    with unkernel_rs.Vm(net=True, port_forwards=[f"127.0.0.1:{SSH_PORT}:22"]) as vm:
        setup = vm.shell(
            "apk add --no-cache dropbear && "
            "mkdir -p /etc/dropbear /root/.ssh && chmod 700 /root/.ssh && "
            f'printf "%s\\n" "{pub_key}" > /root/.ssh/authorized_keys && '
            "chmod 600 /root/.ssh/authorized_keys && "
            "dropbear -R -p 22",
            user="root",
        )
        if not setup.ok:
            raise RuntimeError(f"Guest SSH setup failed:\n{setup.stderr_text}")

        print(f"\nVM ready! Connect in another terminal:\n")
        print(
            f"  ssh -i {key_path} -p {SSH_PORT} "
            "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@127.0.0.1\n"
        )
        input("Press Enter to shut down the VM...")
