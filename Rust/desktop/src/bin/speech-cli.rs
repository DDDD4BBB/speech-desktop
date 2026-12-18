fn main() -> anyhow::Result<()> {
    #[cfg(windows)]
    speech_desktop::configure_native_runtimes();
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    speech_desktop::run_cli(&args)
}
