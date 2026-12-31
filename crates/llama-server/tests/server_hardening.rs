use std::time::Duration;

#[test]
fn port_in_use_false_for_unused_port() {
    // Port 0 is not bindable as a connect target; use a high unlikely port.
    // If this happens to be in use, the assertion is skipped by nature of environment,
    // but on CI/dev it should be free.
    let port = 9; // discard port, almost certainly not listening
    assert!(!llama_server::port_in_use("127.0.0.1", port));
}

#[test]
fn is_healthy_false_when_nothing_listening() {
    assert!(!llama_server::is_healthy("127.0.0.1", 9));
}

#[test]
fn wait_healthy_times_out_quickly() {
    let start = std::time::Instant::now();
    let err = llama_server::wait_healthy("127.0.0.1", 9, Duration::from_millis(700)).unwrap_err();
    let elapsed = start.elapsed();
    assert!(err.kind() == std::io::ErrorKind::TimedOut || err.to_string().contains("healthy"));
    assert!(
        elapsed < Duration::from_secs(3),
        "wait_healthy should not hang: {elapsed:?}"
    );
}
