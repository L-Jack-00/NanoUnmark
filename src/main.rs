use std::process::ExitCode;

use nano_unmark::cli::{parse_action, run_cli, CliAction};
use nano_unmark::gui;

#[cfg(windows)]
fn configure_utf8_console() {
    use windows_sys::Win32::System::Console::{SetConsoleCP, SetConsoleOutputCP};
    unsafe {
        let _ = SetConsoleOutputCP(65001);
        let _ = SetConsoleCP(65001);
    }
}

#[cfg(not(windows))]
fn configure_utf8_console() {}

fn main() -> ExitCode {
    configure_utf8_console();

    match parse_action() {
        CliAction::LaunchGui(initial_file) => match gui::launch_gui(initial_file) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("GUI 실행 오류: {e}");
                ExitCode::FAILURE
            }
        },
        CliAction::RunCli(cli) => {
            let code = run_cli(cli);
            ExitCode::from((code.clamp(0, 255)) as u8)
        }
    }
}
