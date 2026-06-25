const { app, BrowserWindow, ipcMain, protocol, net, Menu } = require('electron');
const path = require('path');
const fs = require('fs');
const { spawn } = require('child_process');

// 1. Register scheme as privileged BEFORE app is ready
protocol.registerSchemesAsPrivileged([
  { 
    scheme: 'local-resource', 
    privileges: { 
      bypassCSP: true, 
      stream: true, 
      secure: true, 
      supportFetchAPI: true,
      corsEnabled: true
    } 
  }
]);

// Detect if we are running in a built app or development
const isDev = !app.isPackaged;

// Use the bundled virtual environment in production, or the local one in dev
const venvPython = isDev 
  ? path.join(__dirname, 'python', '.venv', 'Scripts', 'python.exe')
  : path.join(process.resourcesPath, 'python-env', 'Scripts', 'python.exe');

let mainWindow;

function createMenu() {
  const template = [
    {
      label: 'File',
      submenu: [
        { role: 'quit' }
      ]
    },
    {
      label: 'Edit',
      submenu: [
        { role: 'undo' },
        { role: 'redo' },
        { type: 'separator' },
        { role: 'cut' },
        { role: 'copy' },
        { role: 'paste' }
      ]
    },
    {
      label: 'View',
      submenu: [
        { role: 'reload' },
        { role: 'forcereload' },
        { type: 'separator' },
        {
          label: 'Toggle Black Box Diagnostic',
          accelerator: 'CmdOrCtrl+D',
          click: () => {
            if (mainWindow) {
              mainWindow.webContents.send('toggle-diagnostics');
            }
          }
        },
        { role: 'toggledevtools' },
        { type: 'separator' },
        { role: 'resetzoom' },
        { role: 'zoomin' },
        { role: 'zoomout' },
        { type: 'separator' },
        { role: 'togglefullscreen' }
      ]
    },
    {
      label: 'Window',
      submenu: [
        { role: 'minimize' },
        { role: 'zoom' },
        { role: 'close' }
      ]
    }
  ];

  const menu = Menu.buildFromTemplate(template);
  Menu.setApplicationMenu(menu);
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1200,
    height: 800,
    webPreferences: {
      nodeIntegration: true,
      contextIsolation: false,
      webSecurity: false 
    }
  });

  createMenu();

  // CSP OVERRIDE
  const { session } = require('electron');
  session.defaultSession.webRequest.onHeadersReceived((details, callback) => {
    callback({
      responseHeaders: {
        ...details.responseHeaders,
        'Content-Security-Policy': [
          "default-src 'self' 'unsafe-inline' 'unsafe-eval' local-resource: https://power.larc.nasa.gov https://*.basemaps.cartocdn.com https://*.tile.openstreetmap.org https://*.tile.jawg.io https://tiles.versatiles.org https://demotiles.maplibre.org https://unpkg.com; " +
          "img-src 'self' local-resource: data: blob: https:; " +
          "child-src 'self' blob:; " +
          "worker-src 'self' blob:; " +
          "connect-src 'self' https://power.larc.nasa.gov https://*.basemaps.cartocdn.com https://*.tile.openstreetmap.org https://*.tile.jawg.io https://tiles.versatiles.org https://demotiles.maplibre.org https://unpkg.com;"
        ]
      }
    });
  });

  // Satisfy OSM User-Agent Requirement
  session.defaultSession.webRequest.onBeforeSendHeaders((details, callback) => {
    details.requestHeaders['User-Agent'] = 'NN-Tester-App/1.0';
    callback({ cancel: false, requestHeaders: details.requestHeaders });
  });

  const isDev = !app.isPackaged;
  if (isDev) {
    mainWindow.loadURL('http://localhost:5173');
  } else {
    mainWindow.loadFile(path.join(__dirname, 'dist/index.html'));
  }
}

app.whenReady().then(() => {
  // 2. Handle the protocol after app is ready
  protocol.handle('local-resource', (request) => {
    // Convert local-resource://C:/path to file:///C:/path
    let filePath = request.url.replace('local-resource://', '');
    
    // Strip query strings
    filePath = filePath.split('?')[0];
    
    // Decode URI
    filePath = decodeURIComponent(filePath);
    
    // Normalize for Windows
    if (process.platform === 'win32' && filePath.startsWith('/')) {
      filePath = filePath.slice(1);
    }
    
    const finalPath = path.normalize(filePath);
    const fileUrl = new URL('file:///' + finalPath.replace(/\\/g, '/')).toString();
    
    return net.fetch(fileUrl);
  });

  createWindow();
});

// IPC BRIDGE: Run Neural Network Task
ipcMain.on('run-nn-task', (event, config) => {
  const sendLog = (msg) => event.reply('debug-log', msg);
  sendLog(`[System] Initializing NN Task: ${config.framework}`);
  
  const scriptPath = path.join(__dirname, 'python/brain.py');
  const pythonProcess = spawn(venvPython, [scriptPath, JSON.stringify(config)]);

  let lineBuffer = '';
  pythonProcess.stdout.on('data', (data) => {
    lineBuffer += data.toString();
    const lines = lineBuffer.split('\n');
    lineBuffer = lines.pop();
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      if (trimmed.startsWith('PROGRESS:')) {
        const progressJson = trimmed.slice('PROGRESS:'.length);
        try { event.reply('training-progress', JSON.parse(progressJson)); } catch(e) {}
      } else if (trimmed.startsWith('{')) {
        try {
          const result = JSON.parse(trimmed);
          event.reply('nn-result', result);
        } catch(e) { sendLog(`[Python] ${trimmed}`); }
      } else { sendLog(`[Python] ${trimmed}`); }
    }
  });

  pythonProcess.stderr.on('data', (data) => { sendLog(`[Python Error] ${data}`); });
});

// IPC BRIDGE: Run Svelte/Node Data Pipeline Test
ipcMain.on('test-node-pipeline', (event, { data }) => {
  const sendLog = (msg) => event.reply('debug-log', msg);
  const scriptPath = path.join(__dirname, 'python/data_pipeline_node.py');
  const pythonProcess = spawn(venvPython, [scriptPath]);
  const jsonString = JSON.stringify(data);
  
  // Detect Lab based on keys
  const isWind = data.hasOwnProperty('WS50M');
  const dataFilename = isWind ? 'current_dataset_wind.json' : 'current_dataset_solar.json';
  
  try {
    const dataDir = path.join(__dirname, 'python', 'data');
    if (!fs.existsSync(dataDir)) fs.mkdirSync(dataDir, { recursive: true });
    fs.writeFileSync(path.join(dataDir, dataFilename), jsonString, 'utf-8');
    sendLog(`[System] Dataset saved to ${dataFilename}`);
  } catch (err) { sendLog(`[System Error] Failed to save JSON backup: ${err.message}`); }

  pythonProcess.stdin.write(jsonString);
  pythonProcess.stdin.end();
  pythonProcess.stdout.on('data', (out) => sendLog(`[Python Node-Test] ${out.toString().trim()}`));
  pythonProcess.on('close', (code) => event.reply('node-pipeline-complete'));
});

// IPC BRIDGE: Get Available Datasets
ipcMain.handle('get-available-datasets', async () => {
  try {
    const dataDir = path.join(__dirname, 'python', 'data');
    if (!fs.existsSync(dataDir)) return [];
    return fs.readdirSync(dataDir).filter(f => f.endsWith('.json'));
  } catch (err) { return []; }
});

// IPC BRIDGE: Export Dataset
ipcMain.on('export-dataset', (event) => {
  const os = require('os');
  const sourcePath = path.join(__dirname, 'python/nasa_5yr_hourly.csv');
  const destPath = path.join(os.homedir(), 'Documents', 'NASA_5YR_Hourly_GHI.csv');
  if (fs.existsSync(sourcePath)) {
    fs.copyFileSync(sourcePath, destPath);
    event.reply('debug-log', `[Persistence] Dataset exported to: ${destPath}`);
  }
});
