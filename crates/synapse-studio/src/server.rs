use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;

use crate::api;

const INDEX_HTML: &str = include_str!("../assets/index.html");
const FOUNDATION_CSS: &str = include_str!("../assets/foundation.css");
const STUDIO_CSS: &str = include_str!("../assets/studio.css");
const APP_JS: &str = include_str!("../assets/app.js");

/// Launch the multi-threaded embedded Rust HTTP + JSON API server hosting Synapse Studio.
pub fn serve(host: &str, port: u16, open_browser: bool) -> std::io::Result<()> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)?;
    let url = format!("http://{addr}");

    println!("=== Synapse Studio (Arc UI) ===");
    println!("  URL     : {url}");
    println!("  Engine  : Pure Rust native (zero Python/Node runtime required)");
    println!("  Press Ctrl+C to stop the server.\n");

    if open_browser {
        open_default_browser(&url);
    }

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                thread::spawn(move || {
                    let _ = handle_connection(stream);
                });
            }
            Err(err) => {
                eprintln!("Connection error: {err}");
            }
        }
    }
    Ok(())
}

fn open_default_browser(url: &str) {
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
    #[cfg(target_os = "linux")]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}

fn handle_connection(mut stream: TcpStream) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }

    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or("/");

    let mut content_length = 0usize;
    loop {
        let mut header = String::new();
        let n = reader.read_line(&mut header)?;
        if n == 0 || header == "\r\n" || header == "\n" {
            break;
        }
        if let Some((k, v)) = header.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_length.min(1024 * 1024)];
    if content_length > 0 && content_length <= 1024 * 1024 {
        reader.read_exact(&mut body)?;
    }

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => {
            write_response(&mut stream, "200 OK", "text/html; charset=utf-8", INDEX_HTML.as_bytes())
        }
        ("GET", "/assets/foundation.css") => {
            write_response(&mut stream, "200 OK", "text/css; charset=utf-8", FOUNDATION_CSS.as_bytes())
        }
        ("GET", "/assets/studio.css") => {
            write_response(&mut stream, "200 OK", "text/css; charset=utf-8", STUDIO_CSS.as_bytes())
        }
        ("GET", "/assets/app.js") => write_response(
            &mut stream,
            "200 OK",
            "application/javascript; charset=utf-8",
            APP_JS.as_bytes(),
        ),
        ("GET", "/api/doctor") => write_json(&mut stream, &api::handle_doctor()),
        ("POST", "/api/verify-ad") => write_json(&mut stream, &api::handle_verify_ad()),
        ("POST", "/api/pinn/run") => {
            let req: api::PinnRunRequest = serde_json::from_slice(&body).unwrap_or(
                serde_json::from_str("{}").unwrap(),
            );
            match api::handle_pinn_run(req) {
                Ok(resp) => write_json(&mut stream, &resp),
                Err(msg) => write_error(&mut stream, "400 Bad Request", &msg),
            }
        }
        ("POST", "/api/planner/run") => {
            let req: api::PlannerRunRequest = serde_json::from_slice(&body).unwrap_or(
                serde_json::from_str("{}").unwrap(),
            );
            write_json(&mut stream, &api::handle_planner_run(req))
        }
        ("POST", "/api/planner/cnn-sweep") => match api::handle_cnn_sweep() {
            Ok(resp) => write_json(&mut stream, &resp),
            Err(msg) => write_error(&mut stream, "500 Internal Server Error", &msg),
        },
        ("POST", "/api/planner/checkpoint-mlp") => {
            write_json(&mut stream, &api::handle_checkpoint_mlp())
        }
        ("POST", "/api/cnn/train") => {
            let req: api::CnnTrainRequest = serde_json::from_slice(&body).unwrap_or(
                serde_json::from_str("{}").unwrap(),
            );
            match api::handle_cnn_train(req) {
                Ok(resp) => write_json(&mut stream, &resp),
                Err(msg) => write_error(&mut stream, "400 Bad Request", &msg),
            }
        }
        ("POST", "/api/corrosion/run") => {
            let req: api::CorrosionRunRequest = serde_json::from_slice(&body).unwrap_or(
                serde_json::from_str("{}").unwrap(),
            );
            match api::handle_corrosion_run(req) {
                Ok(resp) => write_json(&mut stream, &resp),
                Err(msg) => write_error(&mut stream, "400 Bad Request", &msg),
            }
        }
        _ => write_error(&mut stream, "404 Not Found", "Route not found"),
    }
}

fn write_json<T: serde::Serialize>(stream: &mut TcpStream, payload: &T) -> std::io::Result<()> {
    match serde_json::to_vec(payload) {
        Ok(bytes) => write_response(stream, "200 OK", "application/json; charset=utf-8", &bytes),
        Err(err) => write_error(stream, "500 Internal Server Error", &err.to_string()),
    }
}

fn write_error(stream: &mut TcpStream, status: &str, msg: &str) -> std::io::Result<()> {
    let body = serde_json::json!({ "error": msg }).to_string();
    write_response(stream, status, "application/json; charset=utf-8", body.as_bytes())
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}
