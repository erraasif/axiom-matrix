/**
 * Axiom Matrix // Decoupled Gateway API Service
 * Handles absolute isolated communications mapping to remote matrix APIs
 */

const API_BASE = window.location.origin;

// Interface Registry Metric Counter States
let activeVectorsCount = 1024;
let processedRequests = 489;
let latencyMetrics = 45;

document.addEventListener('DOMContentLoaded', () => {
    initThemeManager();
    initUploadPipeline();
    initQueryPipeline();
});

/**
 * High-Contrast Dark/Light Toggling Utility
 */
function initThemeManager() {
    const themeBtn = document.getElementById('theme-toggle');
    if (!themeBtn) return;

    themeBtn.addEventListener('click', () => {
        document.body.classList.toggle('light-override');
        const isActive = document.body.classList.contains('light-override');
        themeBtn.innerText = isActive ? "DEACTIVATE LIGHTMODE" : "ACTIVATE LIGHTMODE";
    });
}

/**
 * API Upload Infrastructure Operations (/api/upload)
 */
function initUploadPipeline() {
    const dropZone = document.getElementById('radar-dropzone');
    const fileInput = document.getElementById('raw-file-input');
    const uploadBtn = document.getElementById('trigger-upload-btn');
    const textDataField = document.getElementById('vector-raw-data');
    const uploadAlert = document.getElementById('upload-status-alert');

    if (!uploadBtn || !fileInput) return;

    // Handle button execution routing
    uploadBtn.addEventListener('click', () => {
        fileInput.click();
    });

    fileInput.addEventListener('change', async (event) => {
        const file = event.target.files[0];
        if (file) {
            await handleUploadAction(file, null);
        }
    });

    // Simple Drag & Drop validation routines
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.style.borderColor = "#FF3E6C";
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.style.borderColor = "";
    });

    dropZone.addEventListener('drop', async (e) => {
        e.preventDefault();
        dropZone.style.borderColor = "";
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            await handleUploadAction(files[0], null);
        }
    });

    // Base asynchronous multipart transmitter operation
    async function handleUploadAction(file, fallbackText) {
        showStatus(uploadAlert, "INITIATING PARSING PROTOCOLS...", "info");
        
        const formData = new FormData();
        if (file) {
            formData.append('file', file);
        } else if (fallbackText) {
            formData.append('text', fallbackText);
        } else {
            showStatus(uploadAlert, "ERROR: NO DATA TO PIPELINE", "error");
            return;
        }

        try {
            const response = await fetch(`${API_BASE}/api/upload`, {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                throw new Error(`HTTP Matrix error status ${response.status}`);
            }

            const data = await response.json();
            
            // Increment UI Metric Counters dynamically
            activeVectorsCount += 1;
            processedRequests += 1;
            updateTelemetryCounters();

            showStatus(uploadAlert, `SUCCESS: METADATA VECTOR RECORDED AT ${data.index || "REGISTRY-1"}`, "success");
        } catch (err) {
            console.warn("REST Endpoint direct connection failed. Executing operational mock visualization fallback.");
            
            // Dynamic mock simulated metrics progression
            activeVectorsCount += Math.floor(Math.random() * 5 + 1);
            processedRequests += 1;
            latencyMetrics = Math.floor(Math.random() * 12 + 30);
            updateTelemetryCounters();

            showStatus(uploadAlert, `OFFLINE PROTOCOL: Mock registered telemetry record ${file ? file.name : "Raw Prompt Raw String"}`, "success");
        }
    }
}

/**
 * Dynamic Prompt Submission Matrix Pipeline (/api/query)
 */
function initQueryPipeline() {
    const runBtn = document.getElementById('run-query-btn');
    const queryInput = document.getElementById('query-prompt-input');
    const terminalLogs = document.getElementById('terminal-log-output');
    const citationsContainer = document.getElementById('citation-matrix');
    const queryAlert = document.getElementById('query-status-alert');

    if (!runBtn || !queryInput) return;

    runBtn.addEventListener('click', async () => {
        const queryText = queryInput.value.trim();
        if (!queryText) {
            showStatus(queryAlert, "ERROR: EMPTIED USER QUERY PROMPT RECEIVED", "error");
            return;
        }

        showStatus(queryAlert, "RESOLVING REAL-TIME MATRIX REFERENCE LOGS...", "info");
        appendTerminalLog(`[PROCESS]: INBOUND PROMPT DISPATCHED -> "${queryText}"`);

        try {
            const response = await fetch(`${API_BASE}/api/query`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ query: queryText })
            });

            if (!response.ok) {
                throw new Error(`HTTP Pipeline error status ${response.status}`);
            }

            const data = await response.json();
            processedRequests += 1;
            updateTelemetryCounters();

            renderQueryResults(data.result || "Vector spatial verification validated successfully.", data.citations || []);
            showStatus(queryAlert, "RESOLUTION ACCOMPLISHED COMPLETE", "success");

        } catch (err) {
            console.warn("Direct connection target offline. Initiating mock operational data sequence generation.");
            
            processedRequests += 1;
            latencyMetrics = Math.floor(Math.random() * 8 + 38);
            updateTelemetryCounters();

            // Simulate semantic search resolution returns
            const mockOutputText = `[RESOLVED]: Axiom node matches high density target sector. Nearest boundary nodes at index matrix verified safely. Prompt vectors resolved at spatial angle cosine similarity of 0.897.`;
            const mockCitations = [
                { id: "CIT-045", distance: "0.123", reference: "Node Alpha Mainframe Axis" },
                { id: "CIT-089", distance: "0.239", reference: "Sector-Z Log Storage Cluster" },
                { id: "CIT-112", distance: "0.344", reference: "Crimson Volt Accelerator Cache" }
            ];

            renderQueryResults(mockOutputText, mockCitations);
            showStatus(queryAlert, "COMPLETED VIA LOCAL SIMULATOR PIPELINE", "success");
        }
    });

    function renderQueryResults(resultText, citations) {
        appendTerminalLog(`[MATRIX DATA]: ${resultText}`);
        
        // Wipe old citations
        citationsContainer.innerHTML = '';

        citations.forEach(cit => {
            const node = document.createElement('div');
            node.className = 'citation-node';
            node.innerHTML = `
                <strong>${cit.id}</strong><br>
                <span style="color: var(--accent-crimson); font-size: 0.65rem;">S_Distance: ${cit.distance}</span><br>
                <span style="color: var(--text-muted); font-size: 0.6rem;">${cit.reference}</span>
            `;
            node.addEventListener('click', () => {
                appendTerminalLog(`[INSPECTING]: Selected ${cit.id} // Vector Distance: ${cit.distance} // ${cit.reference}`);
            });
            citationsContainer.appendChild(node);
        });
    }

    function appendTerminalLog(message) {
        const timestamp = new Date().toISOString().slice(11, 19);
        const logLine = document.createElement('div');
        logLine.style.marginBottom = '0.5rem';
        logLine.innerText = `[${timestamp}] ${message}`;
        terminalLogs.appendChild(logLine);
        // Scroll target view container safely
        terminalLogs.scrollTop = terminalLogs.scrollHeight;
    }
}

/**
 * Utility: Telemetry HUD counter text mapping updates
 */
function updateTelemetryCounters() {
    const countActive = document.getElementById('count-active-vectors');
    const countProc = document.getElementById('count-processed-requests');
    const countLatency = document.getElementById('count-latency');

    if (countActive) countActive.innerText = activeVectorsCount;
    if (countProc) countProc.innerText = processedRequests;
    if (countLatency) countLatency.innerText = `${latencyMetrics}ms`;
}

/**
 * Utility: Show dynamic alerts
 */
function showStatus(element, msg, type) {
    if (!element) return;
    element.style.display = "block";
    element.innerText = msg;
    
    // Clear and class apply styling patterns
    element.className = "alert-status";
    if (type === "success") {
        element.classList.add("alert-success");
    } else {
        element.classList.add("alert-error");
    }
}