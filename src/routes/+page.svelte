<script>
  import { onMount, tick } from 'svelte';
  import { browser } from '$app/environment';
  import { Line, Scatter } from 'svelte-chartjs';
  import {
    Chart as ChartJS, Title, Tooltip, Legend, LineElement, LinearScale, PointElement, CategoryScale, ScatterController
  } from 'chart.js';
  import maplibregl from 'maplibre-gl';
  import 'maplibre-gl/dist/maplibre-gl.css';

  if (browser) {
    maplibregl.workerUrl = 'https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl-csp-worker.js';
  }

  ChartJS.register(Title, Tooltip, Legend, LineElement, LinearScale, PointElement, CategoryScale, ScatterController);

  // --- PROPS ---
  export let data = {};
  export let params = {};

  // --- CORE STATE ---
  let currentLab = 'solar'; 
  let currentMapStyle = 'stealth'; 
  let framework = 'pytorch';
  let architecture = 'cnn_lstm';
  let status = 'MAP'; 
  
  let parameters = [
    { id: "ALLSKY_SFC_SW_DWN", label: "Solar GHI", active: true },
    { id: "CLRSKY_SFC_SW_DWN", label: "Clear Sky", active: true },
    { id: "WS50M", label: "Wind Speed", active: true },
    { id: "WD50M", label: "Wind Dir", active: true },
    { id: "T2M", label: "Temp 2m", active: true },
    { id: "RH2M", label: "Humidity", active: true }
  ];

  let targetId = 'ALLSKY_SFC_SW_DWN';
  let granularity = 'hourly';
  let startDate = '20200101';
  let endDate = '20241231';
  
  let logs = []; 
  let result = null;
  let showDiagnostics = true;
  let showActual = false; 
  
  let displayMode = 'forecast';
  let windFocus = 'WS50M'; 
  
  let epochProgress = { epoch: 0, total: 0, loss: 0 };
  let map;
  let mapContainer;
  let selectedCoords = { lng: -70.03, lat: 12.52 }; 
  let marker;

  let pipelineStats = { meanVal: 0, totalDays: 0 };
  let rawParamData = null; 
  let chartData = { labels: [], datasets: [] };
  let forecastView = '24h';

  // --- MAP STYLE DEFINITIONS ---
  const mapStyles = {
    standard: {
      version: 8,
      sources: { standard: { type: 'raster', tiles: ['https://a.basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png'], tileSize: 256 } },
      layers: [{ id: 'standard', type: 'raster', source: 'standard' }]
    },
    stealth: {
      version: 8,
      sources: { stealth: { type: 'raster', tiles: ['https://a.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}.png'], tileSize: 256 } },
      layers: [{ id: 'stealth', type: 'raster', source: 'stealth' }]
    }
  };

  // --- FUNCTIONS ---
  async function initMap() {
    if (!browser || !mapContainer) return;
    if (map) { map.remove(); map = null; }
    await tick();

    map = new maplibregl.Map({
      container: mapContainer,
      style: mapStyles[currentMapStyle],
      center: [selectedCoords.lng, selectedCoords.lat],
      zoom: 2,
      attributionControl: false
    });

    map.on('load', () => {
        addLog(`[System] ${currentLab.toUpperCase()} ENGINE SYNCED`);
        createPulseMarker();
        map.resize();
    });

    map.on('click', (e) => {
      selectedCoords = { lng: e.lngLat.lng, lat: e.lngLat.lat };
      if (marker) marker.setLngLat([selectedCoords.lng, selectedCoords.lat]);
      addLog(`[Map] Locked: ${selectedCoords.lat.toFixed(4)}, ${selectedCoords.lng.toFixed(4)}`);
    });
  }

  function createPulseMarker() {
    if (!browser || !map) return;
    if (marker) marker.remove();
    const el = document.createElement('div');
    el.className = 'pulse-container';
    el.innerHTML = '<div class="pulse-dot"></div><div class="pulse-ring"></div>';
    const color = getMarkerColor();
    el.querySelector('.pulse-dot').style.backgroundColor = color;
    el.querySelector('.pulse-dot').style.boxShadow = `0 0 15px ${color}`;
    el.querySelector('.pulse-ring').style.borderColor = color;
    marker = new maplibregl.Marker({ element: el }).setLngLat([selectedCoords.lng, selectedCoords.lat]).addTo(map);
  }

  function getMarkerColor() {
    if (currentMapStyle === 'standard') return '#007bff';
    return currentLab === 'solar' ? '#ffcc00' : '#00ccff';
  }

  function switchMapStyle(style) {
    currentMapStyle = style;
    if (map && browser) {
        map.setStyle(mapStyles[style]);
        setTimeout(createPulseMarker, 200);
    }
    addLog(`[System] Atmosphere Shift: ${style.toUpperCase()}`);
  }

  function switchLab(lab) {
    currentLab = lab;
    if (lab === 'solar') {
        targetId = 'ALLSKY_SFC_SW_DWN';
        parameters.forEach(p => p.active = ['ALLSKY_SFC_SW_DWN','CLRSKY_SFC_SW_DWN','T2M','RH2M'].includes(p.id));
    } else {
        targetId = 'WS50M';
        parameters.forEach(p => p.active = ['WS50M','WD50M','T2M','RH2M'].includes(p.id));
        windFocus = 'WS50M';
    }
    parameters = [...parameters];
    addLog(`[System] Switched to ${lab.toUpperCase()} LAB.`);
    if (browser) createPulseMarker();
  }

  function toggleParam(id) {
    const p = parameters.find(x => x.id === id);
    if (p) {
        p.active = !p.active;
        parameters = [...parameters];
        addLog(`[System] Variable ${id} ${p.active ? 'ENABLED' : 'DISABLED'}`);
    }
  }

  function addLog(msg) {
    logs = [{ id: Date.now(), text: msg }, ...logs].slice(0, 100);
    if (browser) {
      setTimeout(() => { const c = document.getElementById('debug-console'); if (c) c.scrollTop = c.scrollHeight; }, 50);
    }
  }

  function getWindRosePath(data, scale = 80) {
    if (!data || data.length === 0) return "";
    const bins = 16;
    const step = 360 / bins;
    const counts = new Array(bins).fill(0);
    data.forEach(d => {
      let bin = Math.floor(((d + (step/2)) % 360) / step);
      counts[bin]++;
    });
    const maxCount = Math.max(...counts) || 1;
    const center = 100;
    let path = "";
    counts.forEach((c, i) => {
      const angle = (i * step - 90) * (Math.PI / 180);
      const r = (c / maxCount) * scale;
      const x = center + r * Math.cos(angle);
      const y = center + r * Math.sin(angle);
      path += (i === 0 ? "M " : "L ") + x + " " + y;
    });
    return path + " Z";
  }

  async function fetchData() {
    if (!browser) return;
    status = 'FETCHING_DATA';
    const activeParams = parameters.filter(p => p.active).map(p => p.id).join(',');
    const url = `https://power.larc.nasa.gov/api/temporal/${granularity}/point?parameters=${activeParams}&community=RE&longitude=${selectedCoords.lng}&latitude=${selectedCoords.lat}&start=${startDate}&end=${endDate}&format=JSON`;
    try {
        const response = await fetch(url);
        const dataJson = await response.json();
        rawParamData = dataJson.properties.parameter;
        const targetData = rawParamData[targetId];
        const keys = Object.keys(targetData);
        pipelineStats.meanVal = Object.values(targetData).filter(v => v !== -999.0).reduce((a,b)=>a+b,0) / keys.length;
        pipelineStats.totalDays = keys.length / 24;
        chartData = {
          labels: keys.slice(0, 72).map(k => `${k.substring(4,6)}/${k.substring(6,8)} ${k.substring(8,10)}:00`),
          datasets: [{ label: targetId, data: keys.slice(0, 72).map(k => targetData[k] === -999.0 ? 0 : targetData[k]), borderColor: getMarkerColor(), fill: true, tension: 0.4 }]
        };
        if (window.require) {
            const { ipcRenderer } = window.require('electron');
            ipcRenderer.send('test-node-pipeline', { data: rawParamData });
            ipcRenderer.once('node-pipeline-complete', () => { status = 'SHOW_DATA'; addLog(`[Success] Pipeline Verified.`); });
        }
    } catch (error) { addLog(`[Error] Fetch failed: ${error.message}`); status = 'MAP'; }
  }

  function runBenchmark() {
    if (!browser) return;
    status = 'PROCESSING';
    result = null;
    epochProgress = { epoch: 0, total: 0, loss: 0 };
    if (window.require) {
      const { ipcRenderer } = window.require('electron');
      ipcRenderer.removeAllListeners('debug-log');
      ipcRenderer.removeAllListeners('training-progress');
      ipcRenderer.on('debug-log', (event, msg) => addLog(msg));
      ipcRenderer.on('training-progress', (event, data) => { epochProgress = data; });
      const activeTargets = parameters.filter(p => p.active && ['ALLSKY_SFC_SW_DWN','WS50M','WD50M'].includes(p.id)).map(p => p.id);
      const activeInputs = parameters.filter(p => p.active && !activeTargets.includes(p.id)).map(p => p.id);
      ipcRenderer.send('run-nn-task', { framework, architecture, targets: activeTargets, lat: selectedCoords.lat, lon: selectedCoords.lng, inputs: activeInputs, granularity, startDate, endDate });
      ipcRenderer.once('nn-result', (event, data) => { result = data; status = 'COMPLETE'; addLog(`[Success] Convergence achieved.`); });
    }
  }

  onMount(() => {
    if (browser && window.require) {
      window.require('electron').ipcRenderer.on('toggle-diagnostics', () => { showDiagnostics = !showDiagnostics; });
    }
    initMap();
  });

  // --- REACTIVE STATEMENTS ---
  $: targetId = currentLab === 'solar' ? 'ALLSKY_SFC_SW_DWN' : 'WS50M';
  $: epochPct = epochProgress.total > 0 ? (epochProgress.epoch / epochProgress.total) : 0;
  $: circleOffset = 283 - (283 * epochPct);
  $: isMIMO = result && typeof result.forecast_values === 'object' && !Array.isArray(result.forecast_values) && Object.keys(result.forecast_values).length > 1;

  $: forecastChartDataList = (() => {
    if (!result?.forecast_dates) return [];
    const sliceLen = forecastView === '24h' ? 24 : 72;
    const fObj = result.forecast_values;
    const aObj = result.actual_values || {};
    const targets = (typeof fObj === 'object' && !Array.isArray(fObj)) ? Object.keys(fObj) : [targetId];
    return targets.map(t => {
      const pred = Array.isArray(fObj) ? fObj : fObj[t];
      const actual = Array.isArray(aObj) ? aObj : aObj[t];
      const datasets = [{ label: `Forecast ${t}`, data: pred.slice(0, sliceLen), borderColor: t === 'WS50M' ? '#00ccff' : t === 'WD50M' ? '#ff00ff' : '#ffcc00', backgroundColor: 'rgba(255,255,255,0.05)', borderWidth: 2, fill: true, tension: 0.5 }];
      if (showActual && actual?.length) datasets.push({ label: `Actual ${t}`, data: actual.slice(0, sliceLen), borderColor: '#ffffff', borderWidth: 1.5, borderDash: [5,5], fill: false, tension: 0.5 });
      return { id: t, labels: result.forecast_dates.slice(0, sliceLen), datasets };
    });
  })();

  $: scatterChartDataList = (() => {
    if (!result?.residuals || !result?.forecast_values) return [];
    const fObj = result.forecast_values;
    const rObj = result.residuals;
    const targets = (typeof fObj === 'object' && !Array.isArray(fObj)) ? Object.keys(fObj) : [targetId];
    return targets.map(t => {
      const pred = Array.isArray(fObj) ? fObj : fObj[t];
      const res  = Array.isArray(rObj) ? rObj : rObj[t];
      const sliceLen = Math.min(pred.length, res.length, 500);
      const dataPoints = pred.slice(-sliceLen).map((p, i) => ({ x: p + (res.slice(-sliceLen)[i] || 0), y: p }));
      const maxVal = Math.max(...dataPoints.map(d => Math.max(d.x, d.y))) * 1.1 || 10;
      return { id: t, data: { datasets: [{ label: 'Optimal', data: [{x:0, y:0}, {x:maxVal, y:maxVal}], borderColor: '#00ff88', borderWidth: 2, borderDash: [5,5], pointRadius: 0, showLine: true, fill: false }, { label: 'Model', data: dataPoints, backgroundColor: t === 'WS50M' ? 'rgba(0, 204, 255, 0.6)' : t === 'WD50M' ? 'rgba(255, 0, 255, 0.6)' : 'rgba(255, 204, 0, 0.6)', pointRadius: 3, showLine: false }] } };
    });
  })();

  let chartOptions = { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { y: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#888' } }, x: { grid: { display: false }, ticks: { color: '#888', maxTicksLimit: 24 } } } };
  $: scatterOptions = { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false }, tooltip: { callbacks: { label: (ctx) => `Actual: ${ctx.raw.x.toFixed(2)}, Pred: ${ctx.raw.y.toFixed(2)}` } } }, scales: { y: { type: 'linear', beginAtZero: true, grid: { color: 'rgba(255,255,255,0.05)' }, title: { display: true, text: 'PREDICTED', color: '#00ff88' } }, x: { type: 'linear', beginAtZero: true, grid: { color: 'rgba(255,255,255,0.05)' }, title: { display: true, text: 'ACTUAL', color: '#888' } } } };
</script>

<main class="lab-shell {currentLab}-theme">
  <div class="sidebar">
    <div class="brand"><h2>{currentLab.toUpperCase()} LAB</h2><span>MK. VII INTELLIGENCE</span></div>
    
    <div class="control-section">
        <span class="label-span">System Focus</span>
        <div class="lab-toggle">
            <button class:active={currentLab === 'solar'} on:click={() => switchLab('solar')}>SOLAR</button>
            <button class:active={currentLab === 'wind'} on:click={() => switchLab('wind')}>WIND</button>
        </div>
    </div>

    <div class="control-section">
      <span class="label-span">Navigation</span>
      <button class="execute-btn secondary" on:click={async () => { status = 'MAP'; await tick(); if(map) map.resize(); }}>RETURN TO WORLDMAP</button>
    </div>
    
    <div class="control-section">
      <span class="label-span">Atmosphere</span>
      <div class="style-toggle">
        <button class:active={currentMapStyle === 'standard'} on:click={() => switchMapStyle('standard')}>STD</button>
        <button class:active={currentMapStyle === 'stealth'} on:click={() => switchMapStyle('stealth')}>DARK</button>
      </div>
    </div>

    {#if currentLab === 'wind'}
      <div class="control-section">
        <span class="label-span">Wind Variables</span>
        <div class="style-toggle">
          <button class:active={parameters.find(p=>p.id === 'WS50M').active} on:click={() => toggleParam('WS50M')}>SPEED</button>
          <button class:active={parameters.find(p=>p.id === 'WD50M').active} on:click={() => toggleParam('WD50M')}>DIR</button>
        </div>
      </div>
    {/if}

    <div class="control-section">
      <span class="label-span">Engine</span>
      <div class="engine-toggle">
        <button class:active={framework === 'pytorch'} on:click={() => framework = 'pytorch'}>TORCH</button>
        <button class:active={framework === 'tensorflow'} on:click={() => framework = 'tensorflow'}>KERAS</button>
      </div>
    </div>

    <div class="control-section">
      <span class="label-span">Architecture</span>
      <select class="target-select" bind:value={architecture}>
        <optgroup label="TIER 1"><option value="persistence">Persistence</option><option value="mlp">MLP</option></optgroup>
        <optgroup label="TIER 2"><option value="lstm">LSTM</option><option value="gru">GRU</option><option value="bilstm">Bi-LSTM</option><option value="cnn">CNN</option><option value="gcn">GCN</option></optgroup>
        <optgroup label="TIER 3"><option value="cnn_lstm">CNN-LSTM</option><option value="cnn_gru">CNN-GRU</option><option value="tcn">TCN</option><option value="informer">Informer</option><option value="climode">ClimODE</option></optgroup>
      </select>
    </div>

    <div class="action-buttons">
      <button class="execute-btn secondary" on:click={fetchData} disabled={status === 'FETCHING_DATA' || status === 'PROCESSING'}>SYNC DATA</button>
      <button class="execute-btn" on:click={runBenchmark} disabled={status === 'PROCESSING' || status === 'MAP'}>RUN BENCHMARK</button>
    </div>
  </div>

  <section class="viewport">
    <div class="glass-display">
      <div bind:this={mapContainer} class="map-container" style="opacity: {status === 'MAP' ? '1' : '0'}; pointer-events: {status === 'MAP' ? 'all' : 'none'};"></div>

      {#if status === 'MAP'}<div class="map-overlay"><h3>TARGET COORDINATES</h3><p>{selectedCoords.lat.toFixed(4)}, {selectedCoords.lng.toFixed(4)}</p></div>
      {:else if status === 'FETCHING_DATA'}<div class="loading-state"><div class="spinner-ring"></div><p>Syncing NASA Climatology...</p></div>
      {:else if status === 'SHOW_DATA'}
        <div class="result-view scrollable">
          {#if rawParamData?.WD50M}
            <div class="windrose-container mt-10">
              <span class="label-span">OBSERVED WIND DISTRIBUTION (WD50M)</span>
              <div class="windrose-wrapper">
                <svg viewBox="0 0 200 200" class="windrose-svg">
                  <circle cx="100" cy="100" r="80" fill="none" stroke="rgba(255,255,255,0.05)" stroke-width="1" />
                  <path d={getWindRosePath(Object.values(rawParamData.WD50M).filter(v=>v!==-999))} fill="rgba(0, 204, 255, 0.3)" stroke="#00ccff" stroke-width="2" />
                </svg>
              </div>
            </div>
          {/if}
          <div class="chart-container"><h3>RAW VERIFICATION</h3><div class="chart-wrapper"><Line data={chartData} options={chartOptions} /></div></div>
        </div>
      {:else if status === 'PROCESSING'}
        <div class="loading-state">
          <div class="epoch-ring-wrapper">
            <svg class="epoch-ring" viewBox="0 0 100 100" width="160" height="160">
              <circle cx="50" cy="50" r="45" fill="none" stroke="rgba(255,255,255,0.05)" stroke-width="7"/><circle cx="50" cy="50" r="45" fill="none" stroke="var(--accent)" stroke-width="7" stroke-linecap="round" stroke-dasharray="283" stroke-dashoffset={circleOffset} transform="rotate(-90 50 50)" style="transition: stroke-dashoffset 0.4s ease;" />
            </svg>
            <div class="epoch-text">
              {#if epochProgress.total > 0}
                <span class="epoch-num" style="color: var(--accent);">{epochProgress.epoch}/{epochProgress.total}</span>
                <span class="epoch-label">epochs</span>
                {#if epochProgress.loss > 0}
                  <span class="epoch-loss" style="color: var(--accent)">loss: {epochProgress.loss.toFixed(4)}</span>
                {/if}
              {:else}
                <span class="epoch-label">INIT...</span>
              {/if}
            </div>
          </div>
          <p style="margin-top: 20px; letter-spacing: 2px; font-weight: 700; color: var(--accent);">NEURAL CONVERGENCE...</p>
        </div>
      {:else if status === 'COMPLETE'}
        <div class="result-view scrollable">
          <div style="display:flex; justify-content:space-between; align-items:center; width: 90%; margin-bottom:12px;">
            <div class="mode-toggle">
                {#if isMIMO}
                    <button class:active={windFocus === 'WS50M'} on:click={() => windFocus = 'WS50M'}>SPEED</button>
                    <button class:active={windFocus === 'WD50M'} on:click={() => windFocus = 'WD50M'}>DIR</button>
                {:else}
                    <button class:active={displayMode === 'forecast'} on:click={() => displayMode = 'forecast'}>FORECAST</button>
                    <button class:active={displayMode === 'diagnostics'} on:click={() => displayMode = 'diagnostics'}>DIAGNOSTICS</button>
                {/if}
            </div>
            <div style="display: flex; align-items:center; gap: 15px;">
              <label class="validate-check"><input type="checkbox" bind:checked={showActual} /><span>ACTUAL</span></label>
              <div class="view-toggle">{#each [['24h','24h'],['3day','3-DAY']] as [v, label]}<button class:active={forecastView === v} on:click={() => forecastView = v}>{label}</button>{/each}</div>
            </div>
          </div>

          {#if displayMode === 'forecast' || isMIMO}
            {#each forecastChartDataList as chart}
              {#if chart.id === 'WD50M'}
                <div class="windrose-container mt-10"><span class="label-span">PREDICTED vs ACTUAL WIND ROSE</span><div class="windrose-wrapper"><svg viewBox="0 0 200 200" class="windrose-svg"><circle cx="100" cy="100" r="80" fill="none" stroke="rgba(255,255,255,0.05)" stroke-width="1" />{#if showActual}<path d={getWindRosePath(result.actual_values.WD50M, 70)} fill="none" stroke="#ffffff" stroke-width="1.5" stroke-dasharray="4,2" />{/if}<path d={getWindRosePath(result.forecast_values.WD50M)} fill="rgba(255, 0, 255, 0.3)" stroke="#ff00ff" stroke-width="2" /></svg></div></div>
              {:else}
                {#if !isMIMO || chart.id === windFocus}
                  <div class="chart-container"><h3>{chart.id} ALIGNMENT</h3><div class="chart-wrapper"><Line data={chart} options={chartOptions} /></div></div>
                {/if}
              {/if}
            {/each}
          {/if}

          {#if displayMode === 'diagnostics' || isMIMO}
            {#each scatterChartDataList as chart}
              {#if !isMIMO || chart.id === windFocus}
                <div class="chart-container"><h3>{chart.id} CALIBRATION</h3><div class="chart-wrapper"><Scatter data={chart.data} options={scatterOptions} /></div></div>
              {/if}
            {/each}
          {/if}

          <div class="metrics-4-grid mt-10">
            <div class="metric-card highlight"><span class="label-span">R² SCORE</span><div class="val">{(result?.r2 || 0).toFixed(4)}</div></div>
            <div class="metric-card"><span class="label-span">RMSE</span><div class="val">{(result?.rmse || 0).toFixed(2)}</div></div>
            <div class="metric-card"><span class="label-span">MAE</span><div class="val">{(result?.mae || 0).toFixed(1)}</div></div>
            <div class="metric-card"><span class="label-span">MAPE</span><div class="val">{(result?.mape || 0).toFixed(1)} %</div></div>
          </div>
        </div>
      {/if}

      {#if showDiagnostics}<div class="debug-overlay"><div class="console-header"><span>BLACK BOX DIAGNOSTIC</span></div><div class="console-body" id="debug-console">{#each logs as log}<div class="log-entry"><span class="text" style="color:var(--accent)">{log.text}</span></div>{/each}</div></div>{/if}
    </div>
  </section>
</main>

<style>
  :root { --accent-solar: #ffcc00; --accent-wind: #00ccff; --accent: var(--accent-solar); }
  .solar-theme { --accent: var(--accent-solar); }
  .wind-theme { --accent: var(--accent-wind); }
  :global(body) { margin: 0; padding: 0; background: #050507; color: white; font-family: 'Segoe UI', sans-serif; height: 100vh; overflow: hidden; }
  .lab-shell { display: grid; grid-template-columns: 300px 1fr; height: 100vh; }
  .sidebar { background: rgba(255, 255, 255, 0.02); border-right: 1px solid rgba(255, 255, 255, 0.05); padding: 30px; display: flex; flex-direction: column; gap: 15px; z-index: 30; }
  .brand h2 { margin: 0; font-size: 1.2rem; color: var(--accent); }
  .brand span { font-size: 0.5rem; color: var(--accent); letter-spacing: 3px; font-weight: 800; opacity: 0.6; }
  .label-span { display: block; font-size: 0.5rem; text-transform: uppercase; letter-spacing: 2px; opacity: 0.4; margin-bottom: 5px; }
  .lab-toggle, .style-toggle, .engine-toggle { display: flex; background: rgba(255,255,255,0.03); padding: 4px; border-radius: 10px; margin-bottom: 5px; }
  .lab-toggle button, .style-toggle button, .engine-toggle button { flex: 1; background: transparent; border: none; color: #666; padding: 8px; border-radius: 8px; font-weight: 800; font-size: 0.55rem; cursor: pointer; transition: all 0.3s; }
  .lab-toggle button.active, .engine-toggle button.active { background: var(--accent); color: black; }
  .style-toggle button.active { background: rgba(255,255,255,0.1); color: var(--accent); border: 1px solid var(--accent); }
  .target-select { width: 100%; background: #111; border: 1px solid rgba(255,255,255,0.1); color: white; padding: 10px; border-radius: 6px; font-size: 0.65rem; }
  .action-buttons { display: flex; flex-direction: column; gap: 8px; margin-top: auto; }
  .execute-btn { background: var(--accent); color: black; border: none; padding: 15px; border-radius: 10px; font-weight: 800; cursor: pointer; text-transform: uppercase; font-size: 0.7rem; }
  .execute-btn.secondary { background: transparent; color: var(--accent); border: 1px solid var(--accent); }
  .execute-btn:disabled { opacity: 0.2; }
  .viewport { padding: 30px; position: relative; height: 100%; }
  .glass-display { width: 100%; height: 100%; background: rgba(255, 255, 255, 0.01); border: 1px solid rgba(255, 255, 255, 0.05); border-radius: 20px; display: flex; flex-direction: column; align-items: center; position: relative; overflow: hidden; }
  .map-container { width: 100%; height: 100%; border-radius: 20px; position: absolute; top: 0; left: 0; background: #050507; z-index: 1; transition: opacity 0.5s ease; }
  :global(.pulse-container) { width: 40px; height: 40px; display: flex; justify-content: center; align-items: center; pointer-events: none; overflow: visible !important; }
  :global(.pulse-dot) { width: 14px; height: 14px; border-radius: 50%; position: absolute; z-index: 100; transition: all 0.3s; }
  :global(.pulse-ring) { width: 100%; height: 100%; border: 4px solid; border-radius: 50%; position: absolute; z-index: 90; animation: pulse-animation 2s infinite ease-out; }
  @keyframes pulse-animation { 0% { transform: scale(0.3); opacity: 1; } 100% { transform: scale(3); opacity: 0; } }
  .map-overlay { position: absolute; top: 20px; left: 20px; background: rgba(0,0,0,0.8); padding: 15px; border-radius: 10px; border: 1px solid var(--accent); z-index: 10; }
  .map-overlay h3 { margin: 0; font-size: 0.6rem; color: var(--accent); letter-spacing: 2px; }
  .result-view, .loading-state { width: 100%; height: 100%; display: flex; flex-direction: column; justify-content: center; align-items: center; z-index: 5; background: #050507; }
  .result-view.scrollable { justify-content: flex-start; padding: 30px 0; overflow-y: auto; }
  .epoch-ring-wrapper { position: relative; display: flex; align-items: center; justify-content: center; width: 160px; height: 160px; }
  .epoch-ring { position: absolute; top: 0; left: 0; filter: drop-shadow(0 0 12px var(--accent)); }
  .epoch-text { position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); display: flex; flex-direction: column; align-items: center; justify-content: center; z-index: 10; }
  .epoch-num { font-size: 1.6rem; font-weight: 800; color: var(--accent); }
  .epoch-loss { font-size: 0.5rem; margin-top: 4px; font-family: monospace; }
  .metric-card { background: rgba(255, 255, 255, 0.03); padding: 25px; border-radius: 15px; text-align: center; }
  .metric-card .val { font-size: 2rem; font-weight: 800; }
  .highlight .val { color: var(--accent); }
  .metrics-4-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; width: 90%; flex-shrink: 0; }
  .chart-container { width: 90%; margin-bottom: 20px; background: rgba(0,0,0,0.4); border-radius: 15px; padding: 20px; border: 1px solid rgba(255,255,255,0.05); flex-shrink: 0; }
  .chart-container h3 { margin: 0 0 15px 0; font-size: 0.6rem; letter-spacing: 2px; color: #888; text-transform: uppercase; }
  .chart-wrapper { height: 220px; width: 100%; }
  .windrose-container { width: 90%; background: rgba(0,0,0,0.4); border-radius: 15px; padding: 20px; border: 1px solid rgba(255,255,255,0.05); margin-bottom: 20px; flex-shrink: 0; }
  .windrose-container .label-span { font-size: 0.6rem; color: #888; letter-spacing: 2px; display: block; margin-bottom: 10px; text-transform: uppercase; }
  .windrose-wrapper { display: flex; justify-content: center; align-items: center; }
  .windrose-svg { width: 200px; height: 200px; filter: drop-shadow(0 0 10px rgba(0, 204, 255, 0.2)); }
  .mode-toggle, .view-toggle { display: flex; gap: 4px; }
  .mode-toggle button, .view-toggle button { background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1); color: #666; padding: 4px 10px; border-radius: 6px; font-size: 0.5rem; cursor: pointer; font-weight: 800; }
  .mode-toggle button.active { background: rgba(255, 255, 255, 0.1); border-color: var(--accent); color: var(--accent); }
  .view-toggle button.active { background: rgba(0,255,136,0.15); border-color: #00ff88; color: #00ff88; }
  .validate-check { display: flex; align-items: center; gap: 8px; cursor: pointer; }
  .validate-check span { font-size: 0.5rem; font-weight: 800; color: #888; }
  .debug-overlay { position: absolute; bottom: 0; left: 0; width: 100%; height: 150px; background: rgba(0, 0, 0, 0.9); border-top: 1px solid rgba(255, 255, 255, 0.1); z-index: 20; }
  .console-header { background: #111; padding: 8px 20px; display: flex; justify-content: space-between; align-items: center; }
  .console-header span { font-size: 0.5rem; font-weight: 800; color: #888; }
  .status-dot { width: 6px; height: 6px; border-radius: 50%; background: #444; }
  .status-dot.processing { background: var(--accent); animation: blink 1s infinite; }
  .console-body { padding: 15px 20px; height: 110px; overflow-y: auto; font-family: monospace; font-size: 0.65rem; }
  .log-entry { margin-bottom: 2px; display: flex; gap: 10px; }
  .spinner-ring { width: 40px; height: 40px; border: 3px solid rgba(255, 255, 255, 0.1); border-top-color: var(--accent); border-radius: 50%; animation: spin 1s linear infinite; margin-bottom: 15px; }
  @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
  @keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }
</style>
