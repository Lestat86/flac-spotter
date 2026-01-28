#!/usr/bin/env python3
"""
FlacSpotter - Detect fake FLAC files (transcoded from lossy sources)

Analyzes FLAC files using spectral analysis to detect frequency cutoffs
that indicate the file was converted from MP3 or other lossy formats.
"""

import argparse
import html
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path

import numpy as np

# ============================================================================
# Constants
# ============================================================================

# Frequency cutoff thresholds (in kHz)
# Based on typical encoder behavior:
# - MP3 128 kbps: ~16 kHz
# - MP3 192 kbps: ~18 kHz
# - MP3 256 kbps: ~19-20 kHz
# - MP3 320 kbps / V0: ~20-20.5 kHz
# - Lossless: ~22 kHz (Nyquist for 44.1kHz)

THRESHOLD_FAKE = 17.0      # Below this = almost certainly lossy
THRESHOLD_SUSPICIOUS = 19.5  # Between FAKE and this = suspicious (could be high bitrate MP3)
THRESHOLD_AUTHENTIC = 21.0   # Above this = likely authentic

# Analysis parameters
SEGMENT_DURATION = 10.0  # Analyze 10-second segments
NUM_SEGMENTS = 5         # Sample 5 segments throughout the file
FFT_SIZE = 8192          # FFT window size

# Energy threshold for cutoff detection (dB below peak)
ENERGY_FLOOR_DB = -60


class Verdict(Enum):
    AUTHENTIC = "AUTHENTIC"
    SUSPICIOUS = "SUSPICIOUS"
    FAKE = "FAKE"
    ERROR = "ERROR"


@dataclass
class AnalysisResult:
    path: str
    verdict: Verdict
    cutoff_freq: float | None  # kHz
    sample_rate: int | None
    bit_depth: int | None
    duration: float | None
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "verdict": self.verdict.value,
            "cutoff_khz": round(self.cutoff_freq, 2) if self.cutoff_freq else None,
            "sample_rate": self.sample_rate,
            "bit_depth": self.bit_depth,
            "duration_sec": round(self.duration, 1) if self.duration else None,
            "error": self.error,
        }


# ============================================================================
# FFmpeg interface
# ============================================================================

def get_audio_info(filepath: Path) -> tuple[int, int, float] | None:
    """Get sample rate, bit depth, and duration using ffprobe."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate,bits_per_raw_sample,duration",
        "-of", "json",
        str(filepath)
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        stream = data.get("streams", [{}])[0]

        sample_rate = int(stream.get("sample_rate", 44100))
        bit_depth = int(stream.get("bits_per_raw_sample", 16) or 16)
        duration = float(stream.get("duration", 0))

        return sample_rate, bit_depth, duration
    except (subprocess.CalledProcessError, json.JSONDecodeError, ValueError, IndexError):
        return None


def decode_segment(filepath: Path, start_time: float, duration: float, sample_rate: int) -> np.ndarray | None:
    """Decode a segment of audio to raw PCM using ffmpeg."""
    cmd = [
        "ffmpeg", "-v", "quiet",
        "-ss", str(start_time),
        "-t", str(duration),
        "-i", str(filepath),
        "-f", "f32le",      # 32-bit float, little endian
        "-acodec", "pcm_f32le",
        "-ac", "1",          # Mono (average channels)
        "-ar", str(sample_rate),
        "-"
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, check=True)
        return np.frombuffer(result.stdout, dtype=np.float32)
    except subprocess.CalledProcessError:
        return None


# ============================================================================
# Spectral analysis
# ============================================================================

def compute_spectrum(samples: np.ndarray, sample_rate: int, fft_size: int = FFT_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute averaged power spectrum of audio samples.
    Returns (frequencies, power_db)
    """
    # Use Welch's method: split into overlapping segments, window, FFT, average
    hop_size = fft_size // 2
    window = np.hanning(fft_size)

    num_frames = (len(samples) - fft_size) // hop_size + 1
    if num_frames < 1:
        # Signal too short, pad it
        samples = np.pad(samples, (0, fft_size - len(samples)))
        num_frames = 1

    power_sum = np.zeros(fft_size // 2 + 1)

    for i in range(num_frames):
        start = i * hop_size
        frame = samples[start:start + fft_size] * window
        spectrum = np.fft.rfft(frame)
        power_sum += np.abs(spectrum) ** 2

    power_avg = power_sum / num_frames

    # Convert to dB
    power_db = 10 * np.log10(power_avg + 1e-10)

    # Frequency bins
    freqs = np.fft.rfftfreq(fft_size, 1.0 / sample_rate)

    return freqs, power_db


def find_cutoff_frequency(freqs: np.ndarray, power_db: np.ndarray, sample_rate: int) -> float:
    """
    Find the frequency cutoff point where energy drops significantly.
    Returns cutoff frequency in kHz.

    Uses band-based analysis: divides spectrum into 1kHz bands and looks
    for significant energy drops between adjacent bands.
    """
    nyquist = sample_rate / 2

    # Analyze from 10kHz to Nyquist using 500Hz bands
    band_width = 500  # Hz
    start_freq = 10000

    bands = []
    band_freqs = []

    current_freq = start_freq
    while current_freq + band_width <= nyquist:
        # Get energy in this band
        mask = (freqs >= current_freq) & (freqs < current_freq + band_width)
        if np.any(mask):
            band_energy = np.mean(power_db[mask])
            bands.append(band_energy)
            band_freqs.append(current_freq + band_width / 2)
        current_freq += band_width

    if len(bands) < 4:
        return nyquist / 1000

    bands = np.array(bands)
    band_freqs = np.array(band_freqs)

    # Smooth the bands to reduce noise
    kernel_size = 3
    bands_smooth = np.convolve(bands, np.ones(kernel_size)/kernel_size, mode='valid')
    band_freqs_smooth = band_freqs[kernel_size//2:len(bands_smooth)+kernel_size//2]

    # Calculate the drop between adjacent bands
    drops = np.diff(bands_smooth)

    # Look for significant drops (more than 8dB between adjacent bands)
    # This indicates a sharp cutoff typical of lossy codecs
    significant_drop_threshold = -8.0

    for i, drop in enumerate(drops):
        if drop < significant_drop_threshold:
            # Found a significant drop - check if it's sustained
            # (not just a momentary dip that recovers)
            if i + 1 < len(drops):
                # Check next band doesn't recover significantly
                if drops[i + 1] < 3.0:  # Doesn't jump back up more than 3dB
                    return band_freqs_smooth[i] / 1000
            else:
                return band_freqs_smooth[i] / 1000

    # Method 2: Look at cumulative energy drop from reference band
    # Compare each band's energy to the average of 12-15kHz region (should have good energy)
    ref_mask = (band_freqs >= 12000) & (band_freqs <= 15000)
    if np.any(ref_mask):
        ref_energy = np.mean(bands[ref_mask])

        # Find where energy drops more than 20dB below reference
        energy_drop = bands - ref_energy

        # Look for sustained low energy in upper frequencies
        for i in range(len(bands) - 2):
            if band_freqs[i] >= 15000:  # Only look above 15kHz
                if energy_drop[i] < -20 and energy_drop[i+1] < -20 and energy_drop[i+2] < -20:
                    return band_freqs[i] / 1000

    # No clear cutoff found - likely authentic
    return nyquist / 1000


def analyze_file(filepath: Path) -> AnalysisResult:
    """Analyze a single FLAC file."""

    # Get audio info
    info = get_audio_info(filepath)
    if info is None:
        return AnalysisResult(
            path=str(filepath),
            verdict=Verdict.ERROR,
            cutoff_freq=None,
            sample_rate=None,
            bit_depth=None,
            duration=None,
            error="Failed to read audio info"
        )

    sample_rate, bit_depth, duration = info

    if duration < 1.0:
        return AnalysisResult(
            path=str(filepath),
            verdict=Verdict.ERROR,
            cutoff_freq=None,
            sample_rate=sample_rate,
            bit_depth=bit_depth,
            duration=duration,
            error="File too short for analysis"
        )

    # Select segments to analyze (spread throughout the file)
    segment_duration = min(SEGMENT_DURATION, duration / NUM_SEGMENTS)

    if duration <= SEGMENT_DURATION:
        # Short file - analyze the whole thing
        segments_starts = [0]
        segment_duration = duration
    else:
        # Sample segments from different parts (skip first and last 5%)
        usable_duration = duration * 0.9
        start_offset = duration * 0.05
        segment_spacing = usable_duration / NUM_SEGMENTS
        segments_starts = [start_offset + i * segment_spacing for i in range(NUM_SEGMENTS)]

    # Analyze each segment
    cutoff_frequencies = []

    for start in segments_starts:
        samples = decode_segment(filepath, start, segment_duration, sample_rate)
        if samples is None or len(samples) < FFT_SIZE:
            continue

        freqs, power_db = compute_spectrum(samples, sample_rate)
        cutoff = find_cutoff_frequency(freqs, power_db, sample_rate)
        cutoff_frequencies.append(cutoff)

    if not cutoff_frequencies:
        return AnalysisResult(
            path=str(filepath),
            verdict=Verdict.ERROR,
            cutoff_freq=None,
            sample_rate=sample_rate,
            bit_depth=bit_depth,
            duration=duration,
            error="Failed to decode audio segments"
        )

    # Use median cutoff (more robust to outliers)
    cutoff_khz = np.median(cutoff_frequencies)

    # Determine verdict
    # Adjust thresholds based on sample rate
    nyquist_khz = sample_rate / 2000

    # For high sample rate files (96kHz, etc), the cutoff should be proportionally higher
    # if they're authentic. But if they're upsampled from 44.1kHz lossy, the cutoff
    # will still be around 16-20kHz

    if cutoff_khz < THRESHOLD_FAKE:
        verdict = Verdict.FAKE
    elif cutoff_khz < THRESHOLD_SUSPICIOUS:
        verdict = Verdict.SUSPICIOUS
    elif cutoff_khz >= min(THRESHOLD_AUTHENTIC, nyquist_khz * 0.95):
        verdict = Verdict.AUTHENTIC
    else:
        # Between suspicious and authentic threshold
        # If high sample rate but low cutoff, it's suspicious
        if sample_rate > 48000 and cutoff_khz < 22:
            verdict = Verdict.SUSPICIOUS
        else:
            verdict = Verdict.AUTHENTIC

    return AnalysisResult(
        path=str(filepath),
        verdict=verdict,
        cutoff_freq=cutoff_khz,
        sample_rate=sample_rate,
        bit_depth=bit_depth,
        duration=duration,
    )


# ============================================================================
# HTML Report Generation
# ============================================================================

def generate_html_report(results: list[AnalysisResult], scan_path: str) -> str:
    """Generate a self-contained HTML report with interactive features."""

    # Calculate stats
    total = len(results)
    authentic = sum(1 for r in results if r.verdict == Verdict.AUTHENTIC)
    suspicious = sum(1 for r in results if r.verdict == Verdict.SUSPICIOUS)
    fake = sum(1 for r in results if r.verdict == Verdict.FAKE)
    errors = sum(1 for r in results if r.verdict == Verdict.ERROR)

    # Build table rows
    rows_html = ""
    for r in results:
        verdict_class = r.verdict.value.lower()
        filename = html.escape(Path(r.path).name)
        filepath = html.escape(r.path)

        if r.error:
            cutoff_str = "-"
            specs_str = html.escape(r.error)
        else:
            cutoff_str = f"{r.cutoff_freq:.1f}"
            specs_str = f"{r.sample_rate} Hz / {r.bit_depth} bit"

        duration_str = f"{r.duration:.1f}s" if r.duration else "-"

        rows_html += f"""
            <tr class="verdict-{verdict_class}" data-verdict="{r.verdict.value}">
                <td><span class="verdict-badge {verdict_class}">{r.verdict.value}</span></td>
                <td class="cutoff">{cutoff_str}</td>
                <td class="filename" title="{filepath}">{filename}</td>
                <td class="specs">{specs_str}</td>
                <td class="duration">{duration_str}</td>
            </tr>"""

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>FlacSpotter Report</title>
    <style>
        :root {{
            --bg-primary: #0f0f0f;
            --bg-secondary: #1a1a1a;
            --bg-tertiary: #252525;
            --text-primary: #e0e0e0;
            --text-secondary: #888;
            --accent: #6366f1;
            --authentic: #22c55e;
            --suspicious: #eab308;
            --fake: #ef4444;
            --error: #6b7280;
        }}

        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            line-height: 1.6;
            padding: 2rem;
            min-height: 100vh;
        }}

        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}

        header {{
            margin-bottom: 2rem;
        }}

        h1 {{
            font-size: 2rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }}

        h1 svg {{
            width: 32px;
            height: 32px;
            color: var(--accent);
        }}

        .meta {{
            color: var(--text-secondary);
            font-size: 0.875rem;
        }}

        .stats {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 1rem;
            margin-bottom: 2rem;
        }}

        .stat-card {{
            background: var(--bg-secondary);
            border-radius: 12px;
            padding: 1.25rem;
            border: 1px solid var(--bg-tertiary);
        }}

        .stat-card.authentic {{ border-left: 4px solid var(--authentic); }}
        .stat-card.suspicious {{ border-left: 4px solid var(--suspicious); }}
        .stat-card.fake {{ border-left: 4px solid var(--fake); }}
        .stat-card.error {{ border-left: 4px solid var(--error); }}
        .stat-card.total {{ border-left: 4px solid var(--accent); }}

        .stat-value {{
            font-size: 2rem;
            font-weight: 700;
            line-height: 1;
        }}

        .stat-card.authentic .stat-value {{ color: var(--authentic); }}
        .stat-card.suspicious .stat-value {{ color: var(--suspicious); }}
        .stat-card.fake .stat-value {{ color: var(--fake); }}
        .stat-card.error .stat-value {{ color: var(--error); }}
        .stat-card.total .stat-value {{ color: var(--accent); }}

        .stat-label {{
            font-size: 0.875rem;
            color: var(--text-secondary);
            margin-top: 0.25rem;
        }}

        .controls {{
            display: flex;
            gap: 1rem;
            margin-bottom: 1rem;
            flex-wrap: wrap;
            align-items: center;
        }}

        .search-box {{
            flex: 1;
            min-width: 200px;
            padding: 0.75rem 1rem;
            border: 1px solid var(--bg-tertiary);
            border-radius: 8px;
            background: var(--bg-secondary);
            color: var(--text-primary);
            font-size: 0.875rem;
        }}

        .search-box:focus {{
            outline: none;
            border-color: var(--accent);
        }}

        .filter-buttons {{
            display: flex;
            gap: 0.5rem;
        }}

        .filter-btn {{
            padding: 0.5rem 1rem;
            border: 1px solid var(--bg-tertiary);
            border-radius: 6px;
            background: var(--bg-secondary);
            color: var(--text-secondary);
            cursor: pointer;
            font-size: 0.875rem;
            transition: all 0.2s;
        }}

        .filter-btn:hover {{
            border-color: var(--text-secondary);
        }}

        .filter-btn.active {{
            background: var(--accent);
            border-color: var(--accent);
            color: white;
        }}

        .table-container {{
            background: var(--bg-secondary);
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid var(--bg-tertiary);
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
        }}

        th {{
            text-align: left;
            padding: 1rem;
            background: var(--bg-tertiary);
            font-weight: 600;
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-secondary);
            cursor: pointer;
            user-select: none;
            white-space: nowrap;
        }}

        th:hover {{
            color: var(--text-primary);
        }}

        th .sort-icon {{
            margin-left: 0.5rem;
            opacity: 0.3;
        }}

        th.sorted .sort-icon {{
            opacity: 1;
        }}

        td {{
            padding: 0.875rem 1rem;
            border-top: 1px solid var(--bg-tertiary);
            font-size: 0.875rem;
        }}

        tr:hover {{
            background: var(--bg-tertiary);
        }}

        tr.hidden {{
            display: none;
        }}

        .verdict-badge {{
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
        }}

        .verdict-badge.authentic {{
            background: rgba(34, 197, 94, 0.15);
            color: var(--authentic);
        }}

        .verdict-badge.suspicious {{
            background: rgba(234, 179, 8, 0.15);
            color: var(--suspicious);
        }}

        .verdict-badge.fake {{
            background: rgba(239, 68, 68, 0.15);
            color: var(--fake);
        }}

        .verdict-badge.error {{
            background: rgba(107, 114, 128, 0.15);
            color: var(--error);
        }}

        .filename {{
            max-width: 400px;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }}

        .cutoff {{
            font-family: 'SF Mono', Monaco, 'Courier New', monospace;
            text-align: right;
        }}

        .specs {{
            color: var(--text-secondary);
            font-family: 'SF Mono', Monaco, 'Courier New', monospace;
            font-size: 0.8rem;
        }}

        .duration {{
            color: var(--text-secondary);
            text-align: right;
        }}

        .no-results {{
            text-align: center;
            padding: 3rem;
            color: var(--text-secondary);
        }}

        footer {{
            margin-top: 2rem;
            text-align: center;
            color: var(--text-secondary);
            font-size: 0.75rem;
        }}

        footer a {{
            color: var(--accent);
            text-decoration: none;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/>
                </svg>
                FlacSpotter Report
            </h1>
            <p class="meta">Scanned: {html.escape(scan_path)} &bull; {timestamp}</p>
        </header>

        <div class="stats">
            <div class="stat-card total">
                <div class="stat-value">{total}</div>
                <div class="stat-label">Total Files</div>
            </div>
            <div class="stat-card authentic">
                <div class="stat-value">{authentic}</div>
                <div class="stat-label">Authentic</div>
            </div>
            <div class="stat-card suspicious">
                <div class="stat-value">{suspicious}</div>
                <div class="stat-label">Suspicious</div>
            </div>
            <div class="stat-card fake">
                <div class="stat-value">{fake}</div>
                <div class="stat-label">Fake</div>
            </div>
            <div class="stat-card error">
                <div class="stat-value">{errors}</div>
                <div class="stat-label">Errors</div>
            </div>
        </div>

        <div class="controls">
            <input type="text" class="search-box" id="search" placeholder="Search files...">
            <div class="filter-buttons">
                <button class="filter-btn active" data-filter="all">All</button>
                <button class="filter-btn" data-filter="AUTHENTIC">Authentic</button>
                <button class="filter-btn" data-filter="SUSPICIOUS">Suspicious</button>
                <button class="filter-btn" data-filter="FAKE">Fake</button>
                <button class="filter-btn" data-filter="ERROR">Errors</button>
            </div>
        </div>

        <div class="table-container">
            <table id="results-table">
                <thead>
                    <tr>
                        <th data-sort="verdict">Verdict <span class="sort-icon">↕</span></th>
                        <th data-sort="cutoff">Cutoff (kHz) <span class="sort-icon">↕</span></th>
                        <th data-sort="filename">Filename <span class="sort-icon">↕</span></th>
                        <th data-sort="specs">Specs <span class="sort-icon">↕</span></th>
                        <th data-sort="duration">Duration <span class="sort-icon">↕</span></th>
                    </tr>
                </thead>
                <tbody>
                    {rows_html}
                </tbody>
            </table>
            <div class="no-results" style="display: none;">No files match your search.</div>
        </div>

        <footer>
            Generated by <a href="https://github.com">FlacSpotter</a> &bull; Spectral analysis for FLAC authenticity
        </footer>
    </div>

    <script>
        // Filter functionality
        const filterBtns = document.querySelectorAll('.filter-btn');
        const rows = document.querySelectorAll('tbody tr');
        const searchInput = document.getElementById('search');
        const noResults = document.querySelector('.no-results');

        let currentFilter = 'all';
        let currentSearch = '';

        function updateVisibility() {{
            let visibleCount = 0;
            rows.forEach(row => {{
                const verdict = row.dataset.verdict;
                const filename = row.querySelector('.filename').textContent.toLowerCase();

                const matchesFilter = currentFilter === 'all' || verdict === currentFilter;
                const matchesSearch = filename.includes(currentSearch.toLowerCase());

                if (matchesFilter && matchesSearch) {{
                    row.classList.remove('hidden');
                    visibleCount++;
                }} else {{
                    row.classList.add('hidden');
                }}
            }});

            noResults.style.display = visibleCount === 0 ? 'block' : 'none';
        }}

        filterBtns.forEach(btn => {{
            btn.addEventListener('click', () => {{
                filterBtns.forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                currentFilter = btn.dataset.filter;
                updateVisibility();
            }});
        }});

        searchInput.addEventListener('input', (e) => {{
            currentSearch = e.target.value;
            updateVisibility();
        }});

        // Sort functionality
        const headers = document.querySelectorAll('th[data-sort]');
        let sortColumn = null;
        let sortAsc = true;

        headers.forEach(header => {{
            header.addEventListener('click', () => {{
                const column = header.dataset.sort;

                if (sortColumn === column) {{
                    sortAsc = !sortAsc;
                }} else {{
                    sortColumn = column;
                    sortAsc = true;
                }}

                headers.forEach(h => h.classList.remove('sorted'));
                header.classList.add('sorted');
                header.querySelector('.sort-icon').textContent = sortAsc ? '↑' : '↓';

                const tbody = document.querySelector('tbody');
                const rowsArray = Array.from(rows);

                rowsArray.sort((a, b) => {{
                    let aVal, bVal;

                    switch(column) {{
                        case 'verdict':
                            const order = {{'FAKE': 0, 'SUSPICIOUS': 1, 'AUTHENTIC': 2, 'ERROR': 3}};
                            aVal = order[a.dataset.verdict];
                            bVal = order[b.dataset.verdict];
                            break;
                        case 'cutoff':
                            aVal = parseFloat(a.querySelector('.cutoff').textContent) || 0;
                            bVal = parseFloat(b.querySelector('.cutoff').textContent) || 0;
                            break;
                        case 'filename':
                            aVal = a.querySelector('.filename').textContent.toLowerCase();
                            bVal = b.querySelector('.filename').textContent.toLowerCase();
                            break;
                        case 'duration':
                            aVal = parseFloat(a.querySelector('.duration').textContent) || 0;
                            bVal = parseFloat(b.querySelector('.duration').textContent) || 0;
                            break;
                        default:
                            aVal = a.querySelector('.' + column)?.textContent || '';
                            bVal = b.querySelector('.' + column)?.textContent || '';
                    }}

                    if (aVal < bVal) return sortAsc ? -1 : 1;
                    if (aVal > bVal) return sortAsc ? 1 : -1;
                    return 0;
                }});

                rowsArray.forEach(row => tbody.appendChild(row));
            }});
        }});
    </script>
</body>
</html>'''


# ============================================================================
# CLI
# ============================================================================

def find_flac_files(path: Path, recursive: bool = True) -> list[Path]:
    """Find all FLAC files in directory."""
    if path.is_file():
        return [path] if path.suffix.lower() == ".flac" else []

    pattern = "**/*.flac" if recursive else "*.flac"
    return sorted(path.glob(pattern))


def print_result_terminal(result: AnalysisResult, use_color: bool = True) -> None:
    """Print result to terminal with colors."""

    # ANSI colors
    if use_color:
        colors = {
            Verdict.AUTHENTIC: "\033[92m",  # Green
            Verdict.SUSPICIOUS: "\033[93m",  # Yellow
            Verdict.FAKE: "\033[91m",        # Red
            Verdict.ERROR: "\033[90m",       # Gray
        }
        reset = "\033[0m"
        bold = "\033[1m"
    else:
        colors = {v: "" for v in Verdict}
        reset = ""
        bold = ""

    color = colors[result.verdict]
    verdict_str = f"{color}{bold}{result.verdict.value:10}{reset}"

    if result.error:
        detail = f"Error: {result.error}"
    else:
        detail = f"cutoff: {result.cutoff_freq:5.1f} kHz | {result.sample_rate}Hz/{result.bit_depth}bit"

    # Truncate path if too long
    path_str = result.path
    max_path_len = 60
    if len(path_str) > max_path_len:
        path_str = "..." + path_str[-(max_path_len-3):]

    print(f"{verdict_str} | {detail} | {path_str}")


def main():
    parser = argparse.ArgumentParser(
        description="FlacSpotter - Detect fake FLAC files transcoded from lossy sources",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  flacspotter ~/Music                    # Scan entire music library
  flacspotter album.flac                 # Check single file
  flacspotter ./albums --json            # Output as JSON
  flacspotter ./albums --no-recursive    # Don't scan subdirectories

Verdicts:
  AUTHENTIC  - Frequencies extend to Nyquist limit, likely genuine lossless
  SUSPICIOUS - Cutoff around 19-21 kHz, could be high-bitrate MP3 (320/V0)
  FAKE       - Clear cutoff below 19 kHz, almost certainly from lossy source
"""
    )

    parser.add_argument(
        "path",
        type=Path,
        help="Path to FLAC file or directory to scan"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON"
    )
    parser.add_argument(
        "--html",
        type=Path,
        metavar="FILE",
        help="Generate HTML report to specified file"
    )
    parser.add_argument(
        "--no-recursive", "-n",
        action="store_true",
        help="Don't scan subdirectories"
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable colored output"
    )
    parser.add_argument(
        "--only",
        choices=["fake", "suspicious", "authentic"],
        help="Only show files with this verdict"
    )

    args = parser.parse_args()

    if not args.path.exists():
        print(f"Error: Path does not exist: {args.path}", file=sys.stderr)
        sys.exit(1)

    # Find files
    files = find_flac_files(args.path, recursive=not args.no_recursive)

    if not files:
        print(f"No FLAC files found in {args.path}", file=sys.stderr)
        sys.exit(1)

    # Analyze
    results = []

    if not args.json:
        print(f"Analyzing {len(files)} file(s)...\n")

    for filepath in files:
        result = analyze_file(filepath)

        # Filter if requested
        if args.only:
            if result.verdict.value.lower() != args.only:
                continue

        results.append(result)

        if not args.json:
            print_result_terminal(result, use_color=not args.no_color)

    # Summary / JSON / HTML output
    if args.html:
        html_content = generate_html_report(results, str(args.path))
        args.html.write_text(html_content, encoding="utf-8")
        print(f"HTML report saved to: {args.html}")

    if args.json:
        output = {
            "total_files": len(files),
            "results": [r.to_dict() for r in results],
            "summary": {
                "authentic": sum(1 for r in results if r.verdict == Verdict.AUTHENTIC),
                "suspicious": sum(1 for r in results if r.verdict == Verdict.SUSPICIOUS),
                "fake": sum(1 for r in results if r.verdict == Verdict.FAKE),
                "errors": sum(1 for r in results if r.verdict == Verdict.ERROR),
            }
        }
        print(json.dumps(output, indent=2))
    elif not args.html:
        # Print summary (only if not HTML-only output)
        authentic = sum(1 for r in results if r.verdict == Verdict.AUTHENTIC)
        suspicious = sum(1 for r in results if r.verdict == Verdict.SUSPICIOUS)
        fake = sum(1 for r in results if r.verdict == Verdict.FAKE)
        errors = sum(1 for r in results if r.verdict == Verdict.ERROR)

        print(f"\n{'='*60}")
        print(f"Summary: {len(results)} files analyzed")
        print(f"  \033[92mAuthentic:  {authentic}\033[0m")
        print(f"  \033[93mSuspicious: {suspicious}\033[0m")
        print(f"  \033[91mFake:       {fake}\033[0m")
        if errors:
            print(f"  \033[90mErrors:     {errors}\033[0m")


if __name__ == "__main__":
    main()
