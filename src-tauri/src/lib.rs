use std::path::PathBuf;
use serde_json::Value;
use tauri::{AppHandle, Manager};

// Helper to resolve Python directories and exe paths
fn get_python_paths(app: &AppHandle) -> Result<(PathBuf, PathBuf), String> {
  let is_dev = cfg!(debug_assertions);
  let base_dir = if is_dev {
    std::env::current_dir().map_err(|e| e.to_string())?
  } else {
    app.path().resource_dir().map_err(|e| e.to_string())?
  };
  
  let python_dir = base_dir.join("python");
  let python_exe = python_dir.join(".venv").join("Scripts").join("python.exe");
  
  Ok((python_exe, python_dir))
}

#[tauri::command]
fn get_available_datasets(app: AppHandle) -> Result<Vec<String>, String> {
  let (_, python_dir) = get_python_paths(&app)?;
  let data_dir = python_dir.join("data");
  if !data_dir.exists() {
    return Ok(vec![]);
  }
  let mut files = Vec::new();
  if let Ok(entries) = std::fs::read_dir(data_dir) {
    for entry in entries.flatten() {
      if let Ok(file_type) = entry.file_type() {
        if file_type.is_file() {
          let name = entry.file_name().to_string_lossy().into_owned();
          if name.ends_with(".json") {
            files.push(name);
          }
        }
      }
    }
  }
  Ok(files)
}

#[tauri::command]
fn export_dataset(app: AppHandle) -> Result<(), String> {
  let (_, python_dir) = get_python_paths(&app)?;
  let source_path = python_dir.join("nasa_5yr_hourly.csv");
  let documents_dir = app.path().document_dir().map_err(|e| e.to_string())?;
  let dest_path = documents_dir.join("NASA_5YR_Hourly_GHI.csv");
  
  if source_path.exists() {
    std::fs::copy(source_path, dest_path).map_err(|e| e.to_string())?;
  } else {
    return Err("Source dataset file does not exist".to_string());
  }
  Ok(())
}

#[tauri::command]
fn test_node_pipeline(app: AppHandle, data: Value) -> Result<(), String> {
  let (python_exe, python_dir) = get_python_paths(&app)?;
  let script_path = python_dir.join("data_pipeline_node.py");
  
  let is_wind = data.get("WS50M").is_some();
  let filename = if is_wind { "current_dataset_wind.json" } else { "current_dataset_solar.json" };
  
  let data_dir = python_dir.join("data");
  std::fs::create_dir_all(&data_dir).map_err(|e| e.to_string())?;
  let file_path = data_dir.join(filename);
  let json_string = serde_json::to_string(&data).map_err(|e| e.to_string())?;
  std::fs::write(file_path, &json_string).map_err(|e| e.to_string())?;
  
  use std::process::{Command, Stdio};
  use std::io::Write;
  use tauri::Emitter;
  
  let mut child = Command::new(python_exe)
    .arg(script_path)
    .current_dir(&python_dir)
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .map_err(|e| e.to_string())?;
     
  if let Some(mut stdin) = child.stdin.take() {
    stdin.write_all(json_string.as_bytes()).map_err(|e| e.to_string())?;
  }
  
  let output = child.wait_with_output().map_err(|e| e.to_string())?;
  let stdout_str = String::from_utf8_lossy(&output.stdout);
  let stderr_str = String::from_utf8_lossy(&output.stderr);
  
  let _ = app.emit("debug-log", format!("[System] Pipeline node-test complete. Status: {}", output.status));
  if !stdout_str.is_empty() {
    let _ = app.emit("debug-log", format!("[Python Node-Test] {}", stdout_str.trim()));
  }
  if !stderr_str.is_empty() {
    let _ = app.emit("debug-log", format!("[Python Node-Test Error] {}", stderr_str.trim()));
  }
  let _ = app.emit("node-pipeline-complete", ());
  
  Ok(())
}

#[tauri::command]
fn run_nn_task(app: AppHandle, config: Value) -> Result<(), String> {
  let (python_exe, python_dir) = get_python_paths(&app)?;
  let script_path = python_dir.join("brain.py");
  
  let config_str = serde_json::to_string(&config).map_err(|e| e.to_string())?;
  
  std::thread::spawn(move || {
    use std::process::{Command, Stdio};
    use std::io::{BufRead, BufReader};
    use tauri::Emitter;
    
    let _ = app.emit("debug-log", "[System] Initializing NN Task via Tauri Rust bridge");
    
    let child = Command::new(&python_exe)
      .arg(script_path)
      .arg(&config_str)
      .current_dir(python_dir)
      .stdout(Stdio::piped())
      .stderr(Stdio::piped())
      .spawn();
       
    match child {
      Ok(mut child) => {
        if let Some(stdout) = child.stdout.take() {
          let reader = BufReader::new(stdout);
          for line in reader.lines().flatten() {
            let trimmed = line.trim();
            if trimmed.is_empty() { continue; }
            if trimmed.starts_with("PROGRESS:") {
              let progress_json = &trimmed["PROGRESS:".len()..];
              if let Ok(progress_val) = serde_json::from_str::<Value>(progress_json) {
                let _ = app.emit("training-progress", progress_val);
              }
            } else if trimmed.starts_with('{') {
              if let Ok(result_val) = serde_json::from_str::<Value>(trimmed) {
                let _ = app.emit("nn-result", result_val);
              } else {
                let _ = app.emit("debug-log", format!("[Python] {}", trimmed));
              }
            } else {
              let _ = app.emit("debug-log", format!("[Python] {}", trimmed));
            }
          }
        }
        
        if let Some(stderr) = child.stderr.take() {
          let reader = BufReader::new(stderr);
          for line in reader.lines().flatten() {
            let _ = app.emit("debug-log", format!("[Python Error] {}", line));
          }
        }
        
        let _ = child.wait();
      }
      Err(e) => {
        let _ = app.emit("debug-log", format!("[System Error] Failed to spawn Python process: {}", e));
      }
    }
  });
  
  Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
  tauri::Builder::default()
    .setup(|app| {
      if cfg!(debug_assertions) {
        app.handle().plugin(
          tauri_plugin_log::Builder::default()
            .level(log::LevelFilter::Info)
            .build(),
        )?;
      }
      Ok(())
    })
    .invoke_handler(tauri::generate_handler![
      run_nn_task,
      test_node_pipeline,
      get_available_datasets,
      export_dataset
    ])
    .run(tauri::generate_context!())
    .expect("error while running tauri application");
}
