// FraudShield desktop shell (Tauri 2).
//
// The UI talks to the local engine (FastAPI, backend/api/main.py) over
// http://127.0.0.1:8000. This shell can start that engine itself so the app
// works from a double-click: it finds the repository, prefers the repo's own
// .venv Python, runs uvicorn hidden, logs to data/generated/engine.log, and
// stops the engine when the window closes.
//
// Repository lookup order: FRAUDSHIELD_REPO env var, then every parent of the
// current directory and of the executable that contains backend/api/main.py.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;

use tauri::{Manager, RunEvent, State};

#[derive(Default)]
struct Engine(Mutex<Option<Child>>);

fn hidden(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let _ = cmd;
}

fn is_repo(p: &Path) -> bool {
    p.join("backend").join("api").join("main.py").is_file()
}

fn find_repo() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("FRAUDSHIELD_REPO") {
        let p = PathBuf::from(p);
        if is_repo(&p) {
            return Some(p);
        }
    }
    let mut starts: Vec<PathBuf> = Vec::new();
    if let Ok(c) = std::env::current_dir() {
        starts.push(c);
    }
    if let Ok(e) = std::env::current_exe() {
        if let Some(d) = e.parent() {
            starts.push(d.to_path_buf());
        }
    }
    for s in starts {
        for a in s.ancestors() {
            if is_repo(a) {
                return Some(a.to_path_buf());
            }
        }
    }
    None
}

fn python_for(repo: &Path) -> PathBuf {
    // backend\red is the project's existing venv (Python 3.11 + CUDA torch); .venv is what
    // setup_and_run.ps1 creates when that one is missing.
    let candidates = [
        repo.join("backend").join("red").join("Scripts").join("python.exe"),
        repo.join(".venv").join("Scripts").join("python.exe"),
        repo.join(".venv").join("bin").join("python"),
    ];
    for c in candidates {
        if c.is_file() {
            return c;
        }
    }
    PathBuf::from(if cfg!(windows) { "python" } else { "python3" })
}

#[tauri::command]
fn start_engine(engine: State<Engine>) -> Result<String, String> {
    let mut guard = engine.0.lock().map_err(|e| e.to_string())?;
    if let Some(child) = guard.as_mut() {
        if child.try_wait().map_err(|e| e.to_string())?.is_none() {
            return Ok("The engine is already starting or running.".into());
        }
    }
    let repo = find_repo().ok_or(
        "Could not find the FraudShield folder. Set FRAUDSHIELD_REPO to it (the folder that contains backend\\api\\main.py).",
    )?;
    let py = python_for(&repo);
    let log_dir = repo.join("data").join("generated");
    fs::create_dir_all(&log_dir).map_err(|e| e.to_string())?;
    let log = File::create(log_dir.join("engine.log")).map_err(|e| e.to_string())?;
    let err = log.try_clone().map_err(|e| e.to_string())?;
    let mut cmd = Command::new(&py);
    cmd.args(["-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000"])
        .current_dir(repo.join("backend"))
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(err));
    hidden(&mut cmd);
    let child = cmd
        .spawn()
        .map_err(|e| format!("Could not start {}: {e}", py.display()))?;
    *guard = Some(child);
    Ok(format!(
        "Starting the engine with {} in {}. Log: data\\generated\\engine.log",
        py.display(),
        repo.display()
    ))
}

#[tauri::command]
fn stop_engine(engine: State<Engine>) -> Result<String, String> {
    let mut guard = engine.0.lock().map_err(|e| e.to_string())?;
    if let Some(mut child) = guard.take() {
        let _ = child.kill();
        let _ = child.wait();
        return Ok("Engine stopped.".into());
    }
    Ok("The engine was not started from this window.".into())
}

#[tauri::command]
fn repo_path() -> Option<String> {
    find_repo().map(|p| p.display().to_string())
}

fn main() {
    let app = tauri::Builder::default()
        .manage(Engine::default())
        .invoke_handler(tauri::generate_handler![start_engine, stop_engine, repo_path])
        .build(tauri::generate_context!())
        .expect("error while building FraudShield");
    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            let engine = handle.state::<Engine>();
            if let Ok(mut g) = engine.0.lock() {
                if let Some(mut c) = g.take() {
                    let _ = c.kill();
                }
            };
        }
    });
}
