"""Boot a Linux 7.x Wasm micro-VM from Python and connect to it with real OpenSSH.

Usage:
    pip install unkernel-rs
    python bindings/python/examples/ssh_into_vm.py

Then in another terminal, run the printed `ssh -i ... -p 2222 root@127.0.0.1` command.
Zero Docker, zero KVM, zero root!
"""

import os
import socket
import subprocess
import tempfile
import threading

import unkernel_rs

SSH_PORT = 2222


def splice(src: socket.socket, dst: socket.socket) -> None:
    try:
        while chunk := src.recv(4096):
            dst.sendall(chunk)
    except OSError:
        pass
    finally:
        for sock in (src, dst):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        key_path = os.path.join(tmpdir, "id_ed25519")
        subprocess.run(
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", key_path],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        pub_key = open(f"{key_path}.pub", encoding="utf-8").read().strip()

        print("Booting Linux 7.x Wasm micro-VM...")
        with unkernel_rs.Vm(net=True, allow_lan=True) as vm:
            setup = vm.shell(
                "apk add --no-cache dropbear socat && "
                "mkdir -p /etc/dropbear /root/.ssh && chmod 700 /root/.ssh && "
                f'printf "%s\\n" "{pub_key}" > /root/.ssh/authorized_keys && '
                "chmod 600 /root/.ssh/authorized_keys && "
                "dropbear -R -p 127.0.0.1:22",
                user="root",
            )
            if not setup.ok:
                raise RuntimeError(f"Guest SSH setup failed:\n{setup.stderr_text}")

            # Host listener for SSH clients + ephemeral reverse-bridge port for guest socat
            client_srv = socket.socket()
            client_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            client_srv.bind(("127.0.0.1", SSH_PORT))
            client_srv.listen(8)

            bridge_srv = socket.socket()
            bridge_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            bridge_srv.bind(("127.0.0.1", 0))
            bridge_port = bridge_srv.getsockname()[1]
            bridge_srv.listen(8)

            print(f"\nVM ready! Connect in another terminal (Ctrl-C to stop):\n")
            print(
                f"  ssh -i {key_path} -p {SSH_PORT} "
                "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@127.0.0.1\n"
            )

            def handle_client(client_sock: socket.socket) -> None:
                threading.Thread(
                    target=lambda: vm.shell(
                        f"socat TCP:10.0.2.2:{bridge_port} TCP:127.0.0.1:22",
                        user="root",
                        timeout_ms=None,
                    ),
                    daemon=True,
                ).start()
                guest_sock, _ = bridge_srv.accept()
                t1 = threading.Thread(target=splice, args=(client_sock, guest_sock), daemon=True)
                t2 = threading.Thread(target=splice, args=(guest_sock, client_sock), daemon=True)
                t1.start()
                t2.start()
                t1.join()
                t2.join()
                client_sock.close()
                guest_sock.close()

            try:
                while True:
                    conn, _ = client_srv.accept()
                    threading.Thread(target=handle_client, args=(conn,), daemon=True).start()
            except KeyboardInterrupt:
                print("\nShutting down Wasm Linux VM...")
            finally:
                client_srv.close()
                bridge_srv.close()


if __name__ == "__main__":
    main()
