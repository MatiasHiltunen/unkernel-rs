# `unkernel-rs` for Python

Embeddable **Linux 7.x micro-VM sandbox** running inside WebAssembly (`wasmtime`) — **zero Docker, zero KVM, zero root, zero Node.js**.

Powered by [`unkernel-rs`](https://github.com/NJannasch/unkernel-rs) and [`pithings/unkernel`](https://github.com/pithings/unkernel).

## Install

```bash
pip install unkernel-rs
```

On first boot, `unkernel-rs` downloads and SHA-256-verifies the pinned `unkernel.wasm` + `alpine.erofs` (~26 MB) into your local cache and AOT-compiles a `.cwasm` image for ~1s warm boots.

## Quickstart

### 1. Disposable Air-Gapped Linux VM

```python
import unkernel_rs

with unkernel_rs.Vm() as vm:
    res = vm.exec(["uname", "-a"])
    print(res.stdout_text)
    print(vm.active_processes())  # Level-3 SharedMemory VMI
```

### 2. Copy-on-Write Workspace & Counterfactual Branching

```python
import unkernel_rs

with unkernel_rs.Vm(mounts=["./repo:/work:cow"]) as vm:
    vm.shell("echo base > /work/state.txt")
    snap = vm.snapshot()

    with snap.branch() as branch_a, snap.branch() as branch_b:
        branch_a.shell("echo fix_a >> /work/state.txt")
        branch_b.shell("echo fix_b >> /work/state.txt")

        print(branch_a.workspace_diff("/work"))
        branch_a.commit_workspace("/work")  # commit winner, discard loser
```

### 3. Zero-MITM Level-3 VMI TLS Inspection & Audit Stream

```python
import unkernel_rs

events = []
with unkernel_rs.Vm(
    net=True,
    allow_hosts=["example.com"],
    vmi_tls=True,
    on_audit=events.append,
) as vm:
    res = vm.shell("wget -qO- https://example.com | head -n 1")
    print(res.stdout_text)

for ev in events:
    if ev["event"] == "net.tls_decrypted":
        print(ev["direction"], ev.get("http_summary"), ev["proc"])
```

### 4. Freeze-on-Ask Policy Callback

```python
import unkernel_rs

def approve(req: dict) -> str:
    # Entire guest kernel + monotonic clock are frozen while this runs!
    return "allow_once" if "example.com" in req["target"] else "deny_once"

with unkernel_rs.Vm(
    net=True,
    allow_hosts=["example.com"],
    ask_net=True,
    freeze_on_ask=True,
    on_approval=approve,
) as vm:
    res = vm.shell("wget -qO- https://example.com | head -n 1")
```

### 5. SSH Into Your Python-Launched Wasm Linux VM

You can even boot a disposable Linux VM from Python, start `dropbear` inside the guest, and connect to it with real OpenSSH (`ssh -p 2222 root@127.0.0.1`) — zero Docker, zero KVM, zero root:

```bash
python bindings/python/examples/ssh_into_vm.py
```

See [`examples/ssh_into_vm.py`](examples/ssh_into_vm.py) for the full 80-line script (ED25519 key auth, multiple concurrent SSH sessions, ~440 ms round-trip).

## License

Dual-licensed under **MIT OR Apache-2.0**. Upstream `unkernel` Linux kernel images (`GPL-2.0-only`) are fetched at runtime and never bundled in this wheel.
