// ===== GLOBAL STATE =====
let currentVideo = null;
let analysisInProgress = false;

// ===== DOM ELEMENTS =====
const uploadArea = document.getElementById('uploadArea');
const videoInput = document.getElementById('videoInput');
const analysisPanel = document.getElementById('analysisPanel');
const videoPreview = document.getElementById('videoPreview');
const videoName = document.getElementById('videoName');
const videoSize = document.getElementById('videoSize');
const processingStatus = document.getElementById('processingStatus');
const resultsPanel = document.getElementById('resultsPanel');
const progressFill = document.getElementById('progressFill');
const analyzeAnother = document.getElementById('analyzeAnother');
const navbar = document.getElementById('navbar');
const mobileMenuToggle = document.getElementById('mobileMenuToggle');

// ===== NAVIGATION =====
// Smooth scroll and active link handling
document.querySelectorAll('.nav-link').forEach(link => {
    link.addEventListener('click', function (e) {
        e.preventDefault();
        const targetId = this.getAttribute('href');
        const targetSection = document.querySelector(targetId);

        if (targetSection) {
            targetSection.scrollIntoView({ behavior: 'smooth' });

            // Update active link
            document.querySelectorAll('.nav-link').forEach(l => l.classList.remove('active'));
            this.classList.add('active');
        }
    });
});

// Navbar scroll effect
window.addEventListener('scroll', () => {
    if (window.scrollY > 50) {
        navbar.classList.add('scrolled');
    } else {
        navbar.classList.remove('scrolled');
    }
});

// Mobile menu toggle
mobileMenuToggle.addEventListener('click', () => {
    const navMenu = document.querySelector('.nav-menu');
    navMenu.style.display = navMenu.style.display === 'flex' ? 'none' : 'flex';
});

// ===== FILE UPLOAD HANDLING =====
uploadArea.addEventListener('click', () => {
    videoInput.click();
});

uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('drag-over');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('drag-over');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('drag-over');

    const files = e.dataTransfer.files;
    if (files.length > 0 && files[0].type.startsWith('video/')) {
        handleVideoUpload(files[0]);
    }
});

videoInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleVideoUpload(e.target.files[0]);
    }
});

// ===== VIDEO PROCESSING =====
function handleVideoUpload(file) {
    // Validate file size (100MB max)
    const maxSize = 100 * 1024 * 1024;
    if (file.size > maxSize) {
        alert('File size exceeds 100MB limit. Please upload a smaller video.');
        return;
    }

    currentVideo = file;

    // Display video preview
    const videoURL = URL.createObjectURL(file);
    videoPreview.src = videoURL;

    // Update video info
    videoName.textContent = file.name;
    videoSize.textContent = formatFileSize(file.size);

    // Show analysis panel with grid layout
    uploadArea.style.display = 'none';
    analysisPanel.style.display = 'grid';

    // Start analysis after a short delay
    setTimeout(() => {
        startAnalysis();
    }, 1000);
}

function formatFileSize(bytes) {
    if (bytes === 0) return '0 B';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

// ===== ANALYSIS SIMULATION =====
async function startAnalysis() {
    analysisInProgress = true;
    processingStatus.style.display = 'block';
    resultsPanel.style.display = 'none';

    // Start API request immediately in background
    let backendPromise = null;
    if (currentVideo) {
        const formData = new FormData();
        formData.append('video', currentVideo);
        backendPromise = fetch('http://localhost:5000/api/analyze', {
            method: 'POST',
            body: formData
        })
        .then(response => {
            if (!response.ok) {
                throw new Error('Server returned error status ' + response.status);
            }
            return response.json();
        })
        .catch(err => {
            console.warn('Backend API request failed, falling back to simulation:', err);
            return null;
        });
    }

    const steps = [
        { id: 'step1', duration: 1500, progress: 25, text: 'Extracting Acoustic Features (MFCC)...' },
        { id: 'step2', duration: 2000, progress: 50, text: 'Locating Facial Landmarks & Lip ROI...' },
        { id: 'step3', duration: 2500, progress: 75, text: 'Running Multi-Modal Transformer Inference...' },
        { id: 'step4', duration: 1500, progress: 100, text: 'Compiling Authenticity Report...' }
    ];

    for (let i = 0; i < steps.length; i++) {
        const step = steps[i];
        const stepElement = document.getElementById(step.id);

        // Mark step as active
        stepElement.classList.add('active');
        let icon = stepElement.querySelector('.step-icon');
        let text = stepElement.querySelector('.step-text');

        if (icon) icon.textContent = '⚡';
        if (text && step.text) text.textContent = step.text;

        // Update progress bar
        progressFill.style.width = step.progress + '%';

        // Simulate processing time
        await sleep(step.duration);

        // Mark step as completed
        stepElement.classList.remove('active');
        stepElement.classList.add('completed');
        if (icon) icon.innerHTML = '&#10003;'; // Checkmark
    }

    // Wait for the backend response to finish if it hasn't already
    let backendData = null;
    if (backendPromise) {
        try {
            backendData = await backendPromise;
        } catch (e) {
            console.error(e);
        }
    }

    // Show results
    displayResults(backendData);
}

function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

// ===== RESULTS DISPLAY =====
function displayResults(backendData) {
    processingStatus.style.display = 'none';
    resultsPanel.style.display = 'block';

    let isDeepfake;
    let confidence;
    let metrics = {};
    let detailedAnalysis = {};
    let isSimulated = false;

    if (backendData && backendData.success && backendData.results) {
        const res = backendData.results;
        isDeepfake = res.is_deepfake;
        confidence = res.confidence;
        metrics = res.metrics || {};
        detailedAnalysis = res.detailed_analysis || {};
        isSimulated = res.mode === 'simulated';
    } else {
        // Fallback simulation results
        isSimulated = true;
        isDeepfake = Math.random() > 0.5;
        confidence = isDeepfake ?
            (88 + Math.random() * 11) :
            (92 + Math.random() * 7);
        metrics = {
            sync_score: (85 + Math.random() * 14),
            match_score: (82 + Math.random() * 17),
            temporal_score: (88 + Math.random() * 11),
            spectral_score: (86 + Math.random() * 13)
        };
        detailedAnalysis = {
            mfcc_analysis: isDeepfake ? 'High-frequency spectral anomalies detected in range [2-4kHz].' : 'Vocal tract resonance patterns within normal biological variance.',
            lip_analysis: isDeepfake ? 'Viseme-phoneme onset misalignment > 40ms detected.' : 'Lip closure events aligned with plosive phonemes.',
            attention_analysis: isDeepfake ? 'Low cross-modal attention correlation coefficient (0.65).' : 'High cross-modal integrity (0.96) across temporal windows.'
        };
    }

    const resultIcon = document.getElementById('resultIcon');
    const resultTitle = document.getElementById('resultTitle');
    const resultSubtitle = document.getElementById('resultSubtitle');
    const confidenceValue = document.getElementById('confidenceValue');
    const confidenceFill = document.getElementById('confidenceFill');

    // Result logic with Tech Theme Colors
    if (isDeepfake) {
        resultIcon.innerHTML = '⚠️';
        resultTitle.textContent = 'MANIPULATION DETECTED';
        resultTitle.style.color = '#ef4444'; // Red-500
        resultSubtitle.textContent = 'High probability of lip-sync alteration detected by transformer model.' + (isSimulated ? ' (Simulated)' : '');
        confidenceFill.style.background = '#ef4444';
    } else {
        resultIcon.textContent = '🛡️';
        resultTitle.textContent = 'AUTHENTIC CONTENT';
        resultTitle.style.color = '#10b981'; // Emerald-500
        resultSubtitle.textContent = 'Audio-visual synchronization verified. No anomalies found.' + (isSimulated ? ' (Simulated)' : '');
        confidenceFill.style.background = '#10b981';
    }

    // Animate confidence score
    animateValue(confidenceValue, 0, confidence, 1500, '%');
    setTimeout(() => {
        confidenceFill.style.width = confidence + '%';
    }, 100);

    // Generate technical metrics
    document.getElementById('syncScore').textContent = parseFloat(metrics.sync_score).toFixed(2);
    document.getElementById('matchScore').textContent = parseFloat(metrics.match_score).toFixed(2);
    document.getElementById('temporalScore').textContent = parseFloat(metrics.temporal_score).toFixed(2);
    document.getElementById('spectralScore').textContent = parseFloat(metrics.spectral_score).toFixed(2);

    // Detailed analysis messages
    document.getElementById('mfccAnalysis').textContent = detailedAnalysis.mfcc_analysis;
    document.getElementById('lipAnalysis').textContent = detailedAnalysis.lip_analysis;
    document.getElementById('attentionAnalysis').textContent = detailedAnalysis.attention_analysis;

    analysisInProgress = false;
}

function animateValue(element, start, end, duration, suffix = '') {
    const range = end - start;
    const increment = range / (duration / 16);
    let current = start;

    const timer = setInterval(() => {
        current += increment;
        if (current >= end) {
            current = end;
            clearInterval(timer);
        }
        element.textContent = current.toFixed(1) + suffix;
    }, 16);
}

// ===== ANALYZE ANOTHER VIDEO =====
analyzeAnother.addEventListener('click', () => {
    // Reset state
    currentVideo = null;
    analysisInProgress = false;

    // Reset UI
    uploadArea.style.display = 'block';
    analysisPanel.style.display = 'none';
    videoPreview.src = '';
    progressFill.style.width = '0%';
    confidenceFill.style.width = '0%';
    document.getElementById('confidenceValue').textContent = '0%';

    // Reset steps
    document.querySelectorAll('.step').forEach(step => {
        step.classList.remove('active', 'completed');
        let icon = step.querySelector('.step-icon');
        if (icon) icon.textContent = '⚡';
    });

    // Scroll to detection section
    document.getElementById('detection').scrollIntoView({ behavior: 'smooth' });
});

// ===== CHARTS =====
window.addEventListener('load', () => {
    initializeCharts();
});

function initializeCharts() {
    // 1. Accuracy Chart - Blue/Cyan Theme
    const accuracyCtx = document.getElementById('accuracyChart');
    if (accuracyCtx) {
        new Chart(accuracyCtx, {
            type: 'bar',
            data: {
                labels: ['Multi-Modal Transformer', 'Audio-Only (RNN)', 'Video-Only (CNN)', 'Late Fusion'],
                datasets: [{
                    label: 'Accuracy (%)',
                    data: [95.0, 85.0, 87.0, 91.0],
                    backgroundColor: [
                        'rgba(59, 130, 246, 0.9)', // Primary Blue
                        'rgba(30, 41, 59, 0.7)',   // Slate
                        'rgba(30, 41, 59, 0.7)',
                        'rgba(6, 182, 212, 0.7)'   // Cyan accent
                    ],
                    borderColor: [
                        'rgba(59, 130, 246, 1)',
                        'rgba(148, 163, 184, 1)',
                        'rgba(148, 163, 184, 1)',
                        'rgba(6, 182, 212, 1)'
                    ],
                    borderWidth: 1,
                    barPercentage: 0.6
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        backgroundColor: 'rgba(15, 15, 20, 0.95)',
                        borderColor: 'rgba(59, 130, 246, 0.5)',
                        borderWidth: 1,
                        titleFont: { family: "'Space Mono', monospace" }
                    }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 100,
                        grid: { color: 'rgba(148, 163, 184, 0.1)' },
                        ticks: { color: '#94a3b8', font: { family: "'Space Mono', monospace" } }
                    },
                    x: {
                        grid: { display: false },
                        ticks: { color: '#94a3b8' }
                    }
                }
            }
        });
    }

    // 2. Metrics Radar Chart - Tech Theme
    const metricsCtx = document.getElementById('metricsChart');
    if (metricsCtx) {
        new Chart(metricsCtx, {
            type: 'radar',
            data: {
                labels: ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Speed'],
                datasets: [{
                    label: 'Our Model',
                    data: [95, 95, 96, 95, 92],
                    backgroundColor: 'rgba(59, 130, 246, 0.2)',
                    borderColor: '#3b82f6',
                    borderWidth: 2,
                    pointBackgroundColor: '#3b82f6',
                    pointBorderColor: '#fff'
                }, {
                    label: 'Baseline',
                    data: [85, 83, 86, 84, 70],
                    backgroundColor: 'rgba(148, 163, 184, 0.05)',
                    borderColor: '#64748b',
                    borderWidth: 1,
                    pointBackgroundColor: '#64748b',
                    borderDash: [5, 5]
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                plugins: {
                    legend: {
                        labels: { color: '#94a3b8', font: { family: "'Inter', sans-serif" } }
                    }
                },
                scales: {
                    r: {
                        grid: { color: 'rgba(148, 163, 184, 0.1)' },
                        angleLines: { color: 'rgba(148, 163, 184, 0.1)' },
                        pointLabels: { color: '#cbd5e1', font: { size: 11 } },
                        ticks: { display: false, backdropColor: 'transparent' }
                    }
                }
            }
        });
    }
}

// ===== INTERSECTION OBSERVER FOR ANIMATIONS =====
const observerOptions = {
    threshold: 0.1,
    rootMargin: '0px 0px -100px 0px'
};

const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
        if (entry.isIntersecting) {
            entry.target.style.opacity = '1';
            entry.target.style.transform = 'translateY(0)';
        }
    });
}, observerOptions);

document.querySelectorAll('.feature-card, .workflow-step, .metric-card').forEach(el => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(20px)';
    el.style.transition = 'opacity 0.6s ease, transform 0.6s ease';
    observer.observe(el);
});

// ===== CONSOLE WELCOME MESSAGE =====
console.log('%c🛡️ DeepGuard AI System v1.0', 'font-size: 20px; font-weight: bold; color: #3b82f6; font-family: sans-serif;');
console.log('%c[SYSTEM] Initializing Multi-Modal Transformer Core...', 'color: #06b6d4; font-family: monospace;');
console.log('%c[STATUS] Ready for inference. Latency: <100ms', 'color: #10b981; font-family: monospace;');
