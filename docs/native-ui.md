# Native guest window

`unkernel-rs ui` opens a native GPU-accelerated host window (`wgpu` + `egui`) directly into a **Debian Wayland desktop (Sway)** by default. On first launch it automatically creates a persistent sparse ext4 disk in the `unkernel-rs` cache (`desktop-debian.ext4`), installs Sway, Thunar, Foot, clipboard, audio, and Vulkan tools over a domain-allowlisted connection to `deb.debian.org`, and launches the desktop. Subsequent runs boot straight into the Wayland desktop in ~2 seconds with no network access required.

## Open the desktop window

From the repository root, build or install the CLI with `--features full-gpu` (or `--features ui` without native Vulkan) and launch:

```sh
cargo install --locked --path . --features full-gpu
unkernel-rs ui
```

The window opens directly in desktop view (inspector sidebar collapsed; press **F12** anytime to open it) with **Thunar** and **Foot** running inside Sway:

- **Ctrl+Enter** / **Alt+Enter**: open a new Foot Wayland terminal
- **Alt+T**: open Thunar file manager
- **Alt+Shift+Q**: close the focused window
- **Ctrl+Shift+Space**: toggle floating mode (`Alt` + left-drag moves, `Alt` + right-drag resizes)
- **Console / Desktop** toolbar button: switch between the Wayland desktop and the raw `hvc0` serial console anytime

| Control | What it does |
| --- | --- |
| `--width`, `--height`, `--fps` | Set the initial guest resolution and target refresh rate. The defaults are 1024 × 768 and 60 FPS. |
| `--no-desktop` (`--console-only`) | Skip automatic Debian Wayland desktop startup and open the raw `hvc0` console (defaults to Alpine / 128 MiB unless `--distro` is specified). |
| `--inspector` / **F12** | Open the live inspector sidebar to see display, audio, clipboard, Vulkan, and input telemetry, list guest processes, or run guest commands. |
| Window border or resolution menu | Drag the host window to request a guest mode matching the display area once the drag settles, or choose a preset from the toolbar. |
| Keyboard, pointer and wheel | Send input to guest applications with hardware cursor compositing. Click a folder to select it and double-click to open it in Thunar. |
| **Audio: ON / Muted** and Inspector volume | Control live `kwsnd` ALSA playback (`/dev/snd/pcmC0D0p`) routed to host speakers. Pass `--no-audio` to disable sound. |
| **Clipboard (Host ↔ Guest)** | Syncs UTF-8 text automatically on window focus/unfocus (or via the Inspector buttons) via `wl-clipboard` (`wl-copy`/`wl-paste`). |
| **Pause** and **RAM Snapshot** | Pause or resume the VM, or capture a checkpoint and restore it from the inspector. |

Use `--no-virtio-gpu` (with `--no-desktop`) to test `/dev/fb0` framebuffer-only applications (click **FB0 Test Pattern** in the toolbar for a quick color gradient). Building with `--features full-gpu` also enables guest 3D Vulkan acceleration and the **Vulkan SPIR-V Demo** toolbar button. Run `unkernel-rs ui --help` for the other VM options.

## Custom Debian Wayland disk setup

`unkernel-rs ui` provisions `<cache_dir>/desktop-debian.ext4` automatically, or you can point it at your own disk (`unkernel-rs ui --disk my-desktop.ext4`). If you want to customize packages or the Sway config ahead of time, open a root shell on a persistent disk:

```sh
unkernel-rs shell --distro debian --mem 848 --disk debian-ui.ext4 --allow-host deb.debian.org -u root
```

Run these commands **inside the Debian shell**. The Sway configuration opens Thunar at `/usr/share`, binds **Ctrl+Enter** to a terminal and **Ctrl+Shift+Space** to toggle the focused window between tiled and floating.

```sh
apt-get update
apt-get install -y --no-install-recommends sway swaybg foot thunar wl-clipboard seatd udev dbus-daemon fonts-dejavu-core adwaita-icon-theme

cat > /etc/sway/unkernel.conf <<'EOF'
include /etc/sway/config
xwayland disable
bindsym Ctrl+Return exec foot
bindsym Ctrl+Shift+space floating toggle
exec thunar /usr/share
EOF
```

In the same shell, save the session launcher. It starts seatd without a virtual terminal, registers the DRM and input devices with udev, and runs Sway with the Pixman software renderer as the guest's regular user.

```sh
cat > /usr/local/bin/start-unkernel-wayland <<'EOF'
#!/bin/sh
set -eu
exec </dev/null >/tmp/unkernel-wayland.log 2>&1
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
sudo -n install -d -m 700 -o "$(id -u)" -g "$(id -g)" "$XDG_RUNTIME_DIR"
sudo -n env SEATD_VTBOUND=0 /etc/init.d/seatd restart
if [ ! -S /run/udev/control ]; then
    sudo -n /usr/lib/systemd/systemd-udevd --daemon
fi
sudo -n udevadm trigger --action=add --subsystem-match=drm
sudo -n udevadm trigger --action=add --subsystem-match=input
sudo -n udevadm settle
export LIBSEAT_BACKEND=seatd WLR_BACKENDS=drm,libinput WLR_RENDERER=pixman
export WLR_DRM_NO_MODIFIERS=1
exec dbus-run-session -- sway --config /etc/sway/unkernel.conf
EOF
chmod +x /usr/local/bin/start-unkernel-wayland
exit
```

Back on the **host**, open the same disk. The command after `--` runs in the guest. `setsid -f` lets the desktop keep running after the startup command returns. If the console stays visible, open the inspector and run `cat /tmp/unkernel-wayland.log` to read Sway's startup output.

```sh
unkernel-rs ui --distro debian --mem 848 --disk debian-ui.ext4 --no-inspector -- setsid -f /usr/local/bin/start-unkernel-wayland
```

## Folder clicks and resizing

These captures show Thunar 4.20.2 running in Sway on an 848 MiB Debian guest on Windows. The test session loaded Thunar from a read-only application image. The walkthrough above installs it on the guest disk.

**Resize the host window.** In `/usr/share`, single-click `applications` to select it, then double-click to open it. Narrowing the host window changed the guest output from 1024 × 768 to 828 × 773. Thunar kept the same nine files in view and rearranged them from six columns to four.

![Thunar showing nine files in four columns in /usr/share/applications at 828 × 773](images/thunar-narrow.jpg)

**Resize Thunar inside the guest.** Go up one directory, open `doc`, and toggle Thunar to floating. Drag its lower-right corner. Sway measured the content area growing from 652 × 401 to 874 × 533 while the guest output stayed at 1904 × 1087.

| Before dragging the corner | After dragging the corner |
| --- | --- |
| ![Floating Thunar window with three columns of folders](images/thunar-floating.jpg) | ![The same Thunar window with five columns of folders after the drag](images/thunar-floating-resized.jpg) |

## Hardware-accelerated 3D (Vulkan & OpenGL via Mesa Zink)

Building with `--features full-gpu` (or `--features vulkan` for headless CLI workloads) enables the native Tier-3 `ash` Vulkan host on `AF_VSOCK` port `1018`. Both `alpine` and `debian` rootfs images already ship the guest Vulkan ICD at `/usr/lib/kw/libvulkan_kw.so` (`/usr/share/vulkan/icd.d/kw_icd.json`), which forwards raw SPIR-V shaders and Vulkan 1.2 commands directly to the host GPU driver with zero WGSL translation.

```sh
cargo install --locked --path . --features full-gpu
unkernel-rs ui --distro debian --mem 848 --disk debian-ui.ext4 --no-inspector -- setsid -f /usr/local/bin/start-unkernel-wayland
```

Install the Vulkan loader, tools, and Mesa Zink drivers inside the Debian guest:

```sh
apt-get update
apt-get install -y --no-install-recommends vulkan-tools libgl1-mesa-dri libegl1 libgles2 mesa-utils
```

- **Verify Vulkan inside the guest** (also works headless via `unkernel-rs exec --distro debian --vulkan -- vulkaninfo --summary`):
  ```sh
  vulkaninfo --summary
  ```
  The device reports as `kwvk (WebGPU: native ash Vulkan <version> (<Host GPU>))` with Vulkan 1.2 API support.
- **Run 3D Vulkan apps inside Sway:**
  ```sh
  vkcube-wayland
  ```
  Swapchain readback presents directly into the application's Wayland `wl_shm` surface so Sway composites it inside its own window without replacing the desktop scanout.
- **Run OpenGL / OpenGL ES apps on host Vulkan via Mesa Zink:**
  ```sh
  MESA_LOADER_DRIVER_OVERRIDE=zink GALLIUM_DRIVER=zink eglinfo -B
  ```
  Prefix Wayland/EGL OpenGL applications with `MESA_LOADER_DRIVER_OVERRIDE=zink GALLIUM_DRIVER=zink` to translate OpenGL/GLES through Mesa Zink onto `libvulkan_kw.so` and the host Vulkan GPU.
