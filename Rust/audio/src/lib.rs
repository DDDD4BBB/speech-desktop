#![doc = include_str!("../README.md")]

mod browser;
mod chunks;
mod cookie_settings;
pub use cookie_settings::{clear_youtube_cookies, select_youtube_cookies, youtube_cookie_path};
mod file;
mod microphone;
mod resample;
mod video;
mod youtube_login;
pub use video::{is_video_url, is_youtube, video, video_with_progress, DownloadProgress};

pub use chunks::Chunks;
pub use file::file;
#[cfg(windows)]
pub use microphone::system_audio;
pub use microphone::{microphone, microphones};
