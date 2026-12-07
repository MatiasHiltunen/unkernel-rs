use std::process::Command;

#[test]
fn fetch_validates_the_requested_image_before_loading_the_kernel() {
    let cache = tempfile::tempdir().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_unkernel-rs"))
        .args([
            "fetch",
            "--offline",
            "--image",
            "invalid image",
            "--cache-dir",
        ])
        .arg(cache.path())
        .output()
        .expect("run fetch with an invalid OCI image");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("invalid OCI repository"), "{stderr}");
}

#[test]
fn fetch_offline_requires_the_requested_oci_image_in_the_selected_cache() {
    let cache = tempfile::tempdir().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_unkernel-rs"))
        .args([
            "fetch",
            "--offline",
            "--image",
            "alpine:3.21",
            "--cache-dir",
        ])
        .arg(cache.path())
        .output()
        .expect("run fetch with an uncached OCI image");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("no authenticated OCI manifest for alpine:3.21"),
        "{stderr}"
    );
}

#[test]
fn fetch_rejects_an_oci_image_with_a_freebsd_base() {
    let cache = tempfile::tempdir().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_unkernel-rs"))
        .args([
            "fetch",
            "--offline",
            "--distro",
            "freebsd",
            "--image",
            "alpine:3.21",
            "--cache-dir",
        ])
        .arg(cache.path())
        .output()
        .expect("run fetch with incompatible image and base distro");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--image requires a Linux base distro"),
        "{stderr}"
    );
    assert!(!cache.path().join("oci-v2").exists());
}
