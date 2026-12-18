#[cfg(not(feature = "gui"))]
fn main() {}

#[cfg(feature = "gui")]
fn main() {
    #[cfg(windows)]
    {
        println!("cargo:rerun-if-changed=ui/speech.ico");
        winresource::WindowsResource::new()
            .set_icon("ui/speech.ico")
            .compile()
            .expect("embed Speech Desktop icon");
    }
    let config = slint_build::CompilerConfiguration::new().with_style("fluent".into());
    slint_build::compile_with_config("ui/main.slint", config).expect("compile Speech Desktop UI");
}
