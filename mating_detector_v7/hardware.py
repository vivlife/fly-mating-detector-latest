"""Connect the camera, inference workers, relay, and optogenetic light.

``CameraHandler`` selects a V4L2/GStreamer/OpenCV capture path and returns square
frames at the requested rate. ``ThreadedFrameProcessor`` keeps capture and model
inference off the Tkinter thread and exposes only the newest processed frame.
``PunishmentController`` runs timed relay pulse bouts, while
``OptogeneticController`` sends explicit light-on and light-off commands.

Serial support is optional at import time. On a computer without ``pyserial`` the
controllers log simulated actions, which lets offline tests run. The Jetson must
have a real serial connection before an enabled live stimulus experiment starts.
"""

from __future__ import annotations

import logging
import math
import queue
import random
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import config
from .config import (
    CAMERA_FPS_DEFAULT,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    COOLDOWN_DURATION_SECONDS,
    DEFAULT_PULSES_PER_PUNISHMENT,
    MATING_PAIR_EVERY_N,
    OUTPUT_SIZE,
    PAUSE_DURATION_MAX_MS,
    PAUSE_DURATION_MIN_MS,
    PULSE_DURATION_MAX_MS,
    PULSE_DURATION_MIN_MS,
)
from .detection import synthetic_pair_from_boxes
from .tracking import PairBoxTracker

logger = logging.getLogger(__name__)

# Keep preview and offline workflows usable without pyserial. Hardware output is
# simulated when the import is unavailable.
try:
    import serial
    import serial.tools.list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False
    logger.warning("pyserial not available - punishment/optogenetics will be simulated")


def find_arduino_port() -> Optional[str]:
    """Automatically find Arduino serial port."""
    if not SERIAL_AVAILABLE:
        return None
    
    ports = serial.tools.list_ports.comports()
    for port in ports:
        # Common Arduino identifiers
        if any(x in port.description.lower() for x in ['arduino', 'ch340', 'usb serial', 'usb-serial']):
            return port.device
        if any(x in port.device.lower() for x in ['ttyusb', 'ttyacm', 'com']):
            return port.device
    return None


class PunishmentController:
    """Run a nonblocking relay pulse bout through the Arduino.

    ``trigger_punishment`` starts a bout. Repeated ``update`` calls move through
    pulsing, pausing, cooldown, and idle without sleeping the GUI thread. A bout
    stops after the requested pulse count or, for a during-mating bout, when the
    mating ends. Fixed timings are supported for the live protocol; random ranges
    remain available for older protocols.
    """
    
    def __init__(self, max_pulses: int = DEFAULT_PULSES_PER_PUNISHMENT):
        """Initialize timing, serial, state-machine, and bout-statistic fields."""
        # Pulse timing parameters
        self.pulse_min_ms = PULSE_DURATION_MIN_MS
        self.pulse_max_ms = PULSE_DURATION_MAX_MS
        self.pause_min_ms = PAUSE_DURATION_MIN_MS
        self.pause_max_ms = PAUSE_DURATION_MAX_MS
        self.cooldown_duration = COOLDOWN_DURATION_SECONDS
        self.max_pulses = max_pulses  # Number of pulses per punishment event
        
        # State tracking
        self.is_active = False  # Currently in punishment mode (pulsing or pausing)
        self.is_relay_on = False  # Current relay state
        self.current_phase = "IDLE"  # IDLE, PULSING, PAUSING, COOLDOWN
        
        # Timing for current pulse/pause
        self.phase_start_time: Optional[float] = None
        self.current_phase_duration_ms: float = 0
        
        # Cooldown timing
        self.cooldown_end_time: Optional[float] = None
        
        # Statistics for current bout
        self.bout_pulse_count = 0
        self.bout_total_punishment_ms = 0.0
        self.bout_start_time: Optional[float] = None
        self._current_bout_max_pulses: int = max_pulses  # Pulses for current bout (can be overridden)
        self._fixed_pulse_ms: Optional[float] = None  # If set, use fixed pulse duration instead of random
        self._fixed_pause_ms: Optional[float] = None  # If set, use fixed pause duration instead of random
        
        # Overall statistics
        self.num_bouts = 0
        self.total_pulses = 0
        self.total_punishment_ms = 0.0
        
        # Arduino serial connection
        self.serial_port: Optional[serial.Serial] = None
        self.port_name: Optional[str] = None
        self.connected = False
        
        self._last_elapsed_ms = 0
        
        self.logger = logging.getLogger(f"{__name__}.PunishmentController")
        self.logger.info(f"Variable punishment controller initialized: "
                        f"max_pulses={self.max_pulses}, "
                        f"pulse={self.pulse_min_ms}-{self.pulse_max_ms}ms, "
                        f"pause={self.pause_min_ms}-{self.pause_max_ms}ms, "
                        f"cooldown={self.cooldown_duration}s")
    
    def connect(self, port: Optional[str] = None) -> bool:
        """Connect to Arduino."""
        if not SERIAL_AVAILABLE:
            self.logger.warning("Serial not available - punishment will be simulated only")
            return False
        
        port = port or find_arduino_port()
        if port is None:
            self.logger.warning("Arduino not found - punishment will be simulated only")
            return False
        
        try:
            self.serial_port = serial.Serial(port, 9600, timeout=1)
            self.port_name = port
            time.sleep(2)  # Wait for Arduino to reset
            self.connected = True
            self.logger.info(f"Connected to Arduino on {port}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to connect to Arduino: {e}")
            self.serial_port = None
            return False
    
    def _send_command(self, command: str) -> bool:
        """Send one command to Arduino and report whether the write was accepted."""
        if self.serial_port is not None and self.serial_port.is_open:
            try:
                payload = command.encode()
                written = self.serial_port.write(payload)
                if written != len(payload):
                    raise OSError(f"short serial write ({written}/{len(payload)} bytes)")
                self.logger.debug(f"Sent to Arduino: {command}")
                return True
            except Exception as e:
                self.logger.error(f"Serial write error: {e}")
                self.connected = False
                return False
        self.logger.error("Serial command failed: Arduino connection is not open")
        self.connected = False
        return False
    
    def _relay_on(self) -> bool:
        """Turn relay ON."""
        if not self.is_relay_on:
            if not self._send_command('1'):
                return False
            self.is_relay_on = True
        return True
    
    def _relay_off(self):
        """Turn relay OFF."""
        if self.is_relay_on:
            self._send_command('0')
            self.is_relay_on = False
    
    def _random_pulse_duration(self) -> float:
        """Generate random pulse duration in milliseconds."""
        return random.uniform(self.pulse_min_ms, self.pulse_max_ms)
    
    def _random_pause_duration(self) -> float:
        """Generate random pause duration in milliseconds."""
        return random.uniform(self.pause_min_ms, self.pause_max_ms)
    
    def _start_pulsing(self) -> bool:
        """Start a new pulse."""
        self.current_phase = "PULSING"
        self.phase_start_time = time.time()
        # Use fixed duration if set, otherwise random
        if hasattr(self, '_fixed_pulse_ms') and self._fixed_pulse_ms is not None:
            self.current_phase_duration_ms = self._fixed_pulse_ms
        else:
            self.current_phase_duration_ms = self._random_pulse_duration()
        if not self._relay_on():
            return False
        self.bout_pulse_count += 1
        self.total_pulses += 1
        self.logger.debug(f"Pulse #{self.bout_pulse_count} started ({self.current_phase_duration_ms:.0f}ms)")
        return True
    
    def _start_pausing(self) -> bool:
        """Start a gap, or continue without switching the relay off for a zero gap."""
        # Use fixed pause duration if set, otherwise random.
        if hasattr(self, '_fixed_pause_ms') and self._fixed_pause_ms is not None:
            pause_duration_ms = self._fixed_pause_ms
        else:
            pause_duration_ms = self._random_pause_duration()

        # Waiting for the next GUI update after an OFF command would create a real
        # gap even when the operator selected no gaps. Move directly to the next
        # logical pulse and leave the already-on relay untouched.
        if pause_duration_ms <= 0:
            return self._start_pulsing()

        self.current_phase = "PAUSING"
        self.phase_start_time = time.time()
        self.current_phase_duration_ms = pause_duration_ms
        self._relay_off()
        self.logger.debug(f"Pause started ({self.current_phase_duration_ms:.0f}ms)")
        return True
    
    @property
    def is_punishing(self) -> bool:
        """Return True if punishment is currently active (pulsing or pausing)."""
        return self.is_active and self.current_phase in ("PULSING", "PAUSING")
    
    def trigger_punishment(self, override_max_pulses: Optional[int] = None, 
                           fixed_pulse_ms: Optional[float] = None,
                           fixed_pause_ms: Optional[float] = None) -> bool:
        """
        Start a new punishment bout.
        
        Args:
            override_max_pulses: If provided, use this many pulses instead of self.max_pulses
                                (used for test punishment)
            fixed_pulse_ms: If provided, use this fixed pulse duration instead of random
                           (used for test punishment)
            fixed_pause_ms: If provided, use this fixed pause duration instead of random
                           (used for test punishment: 1000ms gap between pulses)
        
        Returns True if punishment was started, False if in cooldown or already active.
        """
        current_time = time.time()

        if (not self.connected or self.serial_port is None
                or not self.serial_port.is_open):
            self.logger.error("Cannot start punishment: Arduino serial connection is not open")
            self.connected = False
            return False
        
        # Check cooldown
        if self.cooldown_end_time is not None and current_time < self.cooldown_end_time:
            return False
        
        # Already punishing
        if self.is_active:
            return False
        
        # Start new punishment bout
        self.is_active = True
        self.bout_pulse_count = 0
        self.bout_total_punishment_ms = 0.0
        self.bout_start_time = current_time
        self._last_elapsed_ms = 0
        
        # Use override if provided (for test punishment)
        self._current_bout_max_pulses = override_max_pulses if override_max_pulses is not None else self.max_pulses
        self._fixed_pulse_ms = fixed_pulse_ms  # None = random, otherwise fixed duration
        self._fixed_pause_ms = fixed_pause_ms  # None = random, otherwise fixed duration
        
        # Start first pulse
        if not self._start_pulsing():
            self.is_active = False
            self.current_phase = "IDLE"
            self.phase_start_time = None
            self.bout_start_time = None
            return False

        self.num_bouts += 1
        
        pulse_info = f"{self._current_bout_max_pulses} pulses"
        if fixed_pulse_ms:
            pulse_info += f" x {fixed_pulse_ms:.0f}ms"
        if fixed_pause_ms:
            pulse_info += f", {fixed_pause_ms:.0f}ms gap (TEST)"
        self.logger.info(f"Punishment bout #{self.num_bouts} started ({pulse_info})")
        return True
    
    def update(self, mating_active: bool) -> bool:
        """
        Update punishment state. Must be called every frame during active punishment.
        
        Args:
            mating_active: Whether mating is currently ongoing
        
        Returns:
            True if punishment is currently active
        """
        if not self.is_active:
            return False
        
        current_time = time.time()
        
        # During-mating bouts end immediately when their mating is no longer active.
        # Post-mating bouts pass ``mating_active=True`` until their own pulse train ends.
        if not mating_active:
            self._stop_punishment("mating ended")
            return False
        
        # Calculate elapsed time in current phase
        elapsed_ms = (current_time - self.phase_start_time) * 1000
        
        if self.current_phase == "PULSING":
            # Track punishment time
            self.bout_total_punishment_ms += min(elapsed_ms, self.current_phase_duration_ms) - self._last_elapsed_ms
            self._last_elapsed_ms = min(elapsed_ms, self.current_phase_duration_ms)
            
            # Check if pulse duration completed
            if elapsed_ms >= self.current_phase_duration_ms:
                self._last_elapsed_ms = 0
                self.total_punishment_ms += self.current_phase_duration_ms
                
                # Check if we've delivered all pulses for this bout
                if self.bout_pulse_count >= self._current_bout_max_pulses:
                    self._stop_punishment(f"completed {self._current_bout_max_pulses} pulses")
                    return False
                else:
                    self._start_pausing()
        
        elif self.current_phase == "PAUSING":
            # Check if pause duration completed
            if elapsed_ms >= self.current_phase_duration_ms:
                self._start_pulsing()
        
        return True
    
    def _stop_punishment(self, reason: str):
        """Stop punishment and enter cooldown."""
        # Ensure relay is off
        self._relay_off()
        
        # Calculate final stats for this bout
        if self.current_phase == "PULSING" and self.phase_start_time is not None:
            # Add partial pulse time
            partial_ms = (time.time() - self.phase_start_time) * 1000
            self.bout_total_punishment_ms += partial_ms
            self.total_punishment_ms += partial_ms
        
        # Log bout summary
        bout_duration = time.time() - self.bout_start_time if self.bout_start_time else 0
        self.logger.info(f"Punishment stopped ({reason}): "
                        f"{self.bout_pulse_count} pulses, "
                        f"{self.bout_total_punishment_ms:.0f}ms total punishment, "
                        f"bout lasted {bout_duration:.1f}s")
        
        # Enter cooldown
        self.is_active = False
        self.current_phase = "COOLDOWN"
        self.cooldown_end_time = time.time() + self.cooldown_duration
        self._last_elapsed_ms = 0
    
    def force_stop(self):
        """Force stop punishment (e.g., when session ends)."""
        if self.is_active:
            self._stop_punishment("forced stop")
    
    def reset(self):
        """Reset controller state for new session."""
        self._relay_off()
        
        self.is_active = False
        self.is_relay_on = False
        self.current_phase = "IDLE"
        self.phase_start_time = None
        self.cooldown_end_time = None
        
        self.bout_pulse_count = 0
        self.bout_total_punishment_ms = 0.0
        self.bout_start_time = None
        
        self.num_bouts = 0
        self.total_pulses = 0
        self.total_punishment_ms = 0.0
        self._last_elapsed_ms = 0
        self._fixed_pulse_ms = None
        self._fixed_pause_ms = None
        
        self.logger.info("Punishment controller reset")
    
    def get_bout_stats(self) -> Dict:
        """Get statistics for the current/last bout."""
        return {
            'pulse_count': self.bout_pulse_count,
            'total_punishment_ms': self.bout_total_punishment_ms,
            'bout_start_time': self.bout_start_time,
            'max_pulses': self.max_pulses,
            'planned_bout_duration_seconds': self.planned_bout_duration_seconds(),
        }

    def planned_bout_duration_seconds(self) -> float:
        """Return a safe duration for the current bout, including between-pulse pauses.

        Fixed timing is exact. For variable timing, the maximum configured pulse and pause lengths
        provide a conservative initial lock; the GUI shortens it to actual completion + padding when
        the controller finishes.
        """
        pulses = max(1, int(self._current_bout_max_pulses))
        pulse_ms = self._fixed_pulse_ms
        if pulse_ms is None:
            pulse_ms = self.pulse_max_ms
        pause_ms = self._fixed_pause_ms
        if pause_ms is None:
            pause_ms = self.pause_max_ms
        return (
            pulses * max(0.0, float(pulse_ms))
            + max(0, pulses - 1) * max(0.0, float(pause_ms))
        ) / 1000.0
    
    def set_max_pulses(self, max_pulses: int):
        """Set the number of pulses per punishment event."""
        if max_pulses < 1:
            raise ValueError("Pulse count must be at least 1")
        self.max_pulses = max_pulses
        if not self.is_active:
            self._current_bout_max_pulses = max_pulses
        self.logger.info(f"Max pulses set to {max_pulses}")

    def set_timing(self, pulse_duration_ms: float, pause_duration_ms: float) -> None:
        """Set fixed pulse and between-pulse durations for future bouts."""
        pulse_duration_ms = float(pulse_duration_ms)
        pause_duration_ms = float(pause_duration_ms)
        if not math.isfinite(pulse_duration_ms) or pulse_duration_ms <= 0:
            raise ValueError("Pulse duration must be greater than zero")
        if not math.isfinite(pause_duration_ms) or pause_duration_ms < 0:
            raise ValueError("Gap duration cannot be negative")
        if self.is_active:
            raise RuntimeError("Cannot change vibration timing during an active bout")

        self.pulse_min_ms = pulse_duration_ms
        self.pulse_max_ms = pulse_duration_ms
        self.pause_min_ms = pause_duration_ms
        self.pause_max_ms = pause_duration_ms
        self.logger.info(
            "Vibration timing set to %.0fms pulse / %.0fms gap",
            pulse_duration_ms,
            pause_duration_ms,
        )
    
    def get_status(self) -> str:
        """Get human-readable status string."""
        if self.current_phase == "PULSING":
            return f"PULSING ({self.bout_pulse_count}/{self._current_bout_max_pulses})"
        
        if self.current_phase == "PAUSING":
            return f"PAUSING ({self.bout_pulse_count}/{self._current_bout_max_pulses})"
        
        if self.current_phase == "COOLDOWN":
            remaining = self.cooldown_end_time - time.time() if self.cooldown_end_time else 0
            if remaining > 0:
                return f"Cooldown ({remaining:.1f}s)"
        
        return "Ready"
    
    def disconnect(self):
        """Clean up resources."""
        self._relay_off()
        if self.serial_port is not None and self.serial_port.is_open:
            self.serial_port.close()
            self.logger.info("Arduino connection closed")
        self.connected = False


@dataclass
class OptogeneticBlock:
    """One requested light-state transition at a time relative to mating onset."""
    time_seconds: float  # Time into mating when this block starts
    light_on: bool  # Light state for this block
    started: bool = False
    start_session_time: Optional[float] = None
    skipped_reason: Optional[str] = None


class OptogeneticController:
    """Send explicit optogenetic light commands through the shared Arduino."""
    
    def __init__(self, serial_port=None):
        """Start with the light marked off and an optional serial connection."""
        self.serial_port = serial_port
        self.is_active = False
        self.current_block: Optional[OptogeneticBlock] = None
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def set_serial_port(self, serial_port):
        """Update serial port connection."""
        self.serial_port = serial_port
    
    def _send_command(self, payload: bytes, description: str) -> bool:
        """Write one light command and report whether the Arduino accepted it."""
        if self.serial_port is None or not self.serial_port.is_open:
            self.logger.error("Cannot set optogenetic light %s: serial connection is not open",
                              description)
            return False
        try:
            written = self.serial_port.write(payload)
            if written != len(payload):
                raise OSError(f"short serial write ({written}/{len(payload)} bytes)")
            return True
        except Exception as exc:
            self.logger.error("Failed to set optogenetic light %s: %s", description, exc)
            return False

    def start_light(self, block: OptogeneticBlock) -> bool:
        """Turn on optogenetic light, claiming ON only after a successful serial write."""
        if not block.light_on:
            return False
        if self.is_active:
            return True
        if not self._send_command(b'3', "ON"):  # '3' = optogenetic ON
            return False
        self.is_active = True
        self.current_block = block
        self.logger.info("Optogenetic light ON at %.1fs", block.time_seconds)
        return True
    
    def stop_light(self, force: bool = False) -> bool:
        """Turn off optogenetic light.

        ``force`` sends the hardware OFF command even when local state already says OFF.
        Session start, shutdown, and mating-end paths use it so a stale controller state
        cannot leave the light energized.
        """
        if not self.is_active and not force:
            return True
        if not self._send_command(b'2', "OFF"):  # '2' = optogenetic OFF
            return False
        self.is_active = False
        self.current_block = None
        self.logger.info("Optogenetic light OFF")
        return True
    
    def get_status(self) -> str:
        """Get current status."""
        return "ON" if self.is_active else "OFF"


class PipelineType(Enum):
    """Camera backends tried by ``CameraHandler`` in preference order."""

    GSTREAMER_HW_MJPEG = "gstreamer_hw_mjpeg"
    GSTREAMER_SW_MJPEG = "gstreamer_sw_mjpeg"
    GSTREAMER_RAW = "gstreamer_raw"
    V4L2 = "v4l2"
    OPENCV_DEFAULT = "opencv_default"


@dataclass
class CameraCapabilities:
    """Formats, resolutions, and FPS reported by the camera driver."""

    supports_mjpeg: bool = False
    supports_yuyv: bool = False
    supports_raw: bool = False
    preferred_format: str = "mjpeg"
    available_resolutions: List[Tuple[int, int]] = field(default_factory=list)
    max_fps: Optional[float] = None


_V4L2_FORMAT_RE = re.compile(r"^\s*\[\d+\]:\s+'([^']+)'", re.IGNORECASE)
_V4L2_SIZE_RE = re.compile(r"\bSize:\s+(?:Discrete|Stepwise)\s+(\d+)x(\d+)", re.IGNORECASE)
_V4L2_FPS_GROUP_RE = re.compile(r"\(([^)]*?)\s*fps\b[^)]*\)", re.IGNORECASE)
_V4L2_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_V4L2_CURRENT_FPS_RE = re.compile(r"Frames per second:\s*([\d.]+)", re.IGNORECASE)
_V4L2_FORMAT_ALIASES = {
    "mjpeg": {"mjpg", "mjpeg"},
    "yuyv": {"yuyv", "yuy2"},
}


def max_fps_from_v4l2_listing(output: str, width: int, height: int,
                              preferred_format: str) -> Optional[float]:
    """Return the highest advertised FPS for one V4L2 format and resolution.

    ``v4l2-ctl --list-formats-ext`` groups frame intervals beneath a pixel format and
    resolution. Selecting the preferred format matters: a raw stream can advertise a rate that
    the MJPEG pipeline cannot actually open at.
    """
    preferred_codes = _V4L2_FORMAT_ALIASES.get(preferred_format.casefold(), set())
    preferred_rates: List[float] = []
    fallback_rates: List[float] = []
    current_format = ""
    current_size: Optional[Tuple[int, int]] = None

    for line in output.splitlines():
        format_match = _V4L2_FORMAT_RE.match(line)
        if format_match:
            current_format = format_match.group(1).casefold()
            current_size = None
            continue

        size_match = _V4L2_SIZE_RE.search(line)
        if size_match:
            current_size = (int(size_match.group(1)), int(size_match.group(2)))
            continue

        if current_size != (width, height):
            continue
        for fps_group in _V4L2_FPS_GROUP_RE.findall(line):
            for raw_fps in _V4L2_NUMBER_RE.findall(fps_group):
                fps = float(raw_fps)
                if not math.isfinite(fps) or fps <= 0:
                    continue
                fallback_rates.append(fps)
                if current_format in preferred_codes:
                    preferred_rates.append(fps)

    rates = preferred_rates or fallback_rates
    return max(rates) if rates else None


def reported_fps_from_v4l2_status(output: str) -> Optional[float]:
    """Extract the active rate from ``v4l2-ctl --get-parm`` output."""
    match = _V4L2_CURRENT_FPS_RE.search(output)
    if not match:
        return None
    fps = float(match.group(1))
    return fps if math.isfinite(fps) and fps > 0 else None


@dataclass
class ProcessedFrame:
    """Newest frame and normalized detections returned to the GUI."""

    frame: np.ndarray
    detections: List['FlyDetection']
    mating_detections: List['FlyDetection']
    timestamp: float
    frame_number: int
    sustain_detections: List['FlyDetection'] = field(default_factory=list)


class _FrameRateLimiter:
    """Pace processing starts so frame-count timing matches the configured FPS."""

    def __init__(self, fps: float, clock=None, sleeper=None):
        """Create a monotonic pacing clock for the requested processing rate."""
        self.interval = 1.0 / max(1.0, float(fps))
        self._clock = clock or time.monotonic
        self._sleep = sleeper or time.sleep
        self._next_start: Optional[float] = None

    def wait(self) -> None:
        """Wait until the next start time without running catch-up bursts."""
        now = self._clock()
        if self._next_start is None:
            self._next_start = now + self.interval
            return

        delay = self._next_start - now
        if delay > 0:
            self._sleep(delay)
            now = self._clock()

        # If inference overran the target interval, resume immediately without trying to
        # "catch up" in a burst. Otherwise preserve the regular cadence.
        self._next_start = max(self._next_start + self.interval, now + self.interval)


class CameraHandler:
    """Open a USB camera on Jetson with ordered backend fallbacks."""
    
    def __init__(self, camera_index: int = 0, width: int = CAMERA_WIDTH,
                 height: int = CAMERA_HEIGHT, fps: int = CAMERA_FPS_DEFAULT,
                 auto_fps: bool = False):
        """Store capture settings and initialize closed-camera statistics."""
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = max(1, int(fps))
        self.auto_fps = bool(auto_fps)
        self.driver_fps: Optional[float] = None
        
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_open = False
        self.pipeline_type = PipelineType.OPENCV_DEFAULT
        
        self.last_frame_time: Optional[float] = None
        self.consecutive_failures = 0
        self.total_frames_captured = 0
        
        self._lock = threading.Lock()
        self.logger = logging.getLogger(f"{__name__}.CameraHandler")
    
    def _detect_capabilities(self) -> CameraCapabilities:
        """Detect what formats the camera supports using v4l2-ctl"""
        caps = CameraCapabilities()
        
        try:
            result = subprocess.run(
                ['v4l2-ctl', '-d', f'/dev/video{self.camera_index}', '--list-formats-ext'],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            output = result.stdout or ''
            output_lower = output.lower()
            caps.supports_mjpeg = 'mjpeg' in output_lower or 'mjpg' in output_lower
            caps.supports_yuyv = 'yuyv' in output_lower
            caps.supports_raw = 'raw' in output_lower
            
            if caps.supports_mjpeg:
                caps.preferred_format = 'mjpeg'
            elif caps.supports_yuyv:
                caps.preferred_format = 'yuyv'
            else:
                caps.preferred_format = 'auto'

            seen_resolutions = set()
            for size_match in _V4L2_SIZE_RE.finditer(output):
                resolution = (int(size_match.group(1)), int(size_match.group(2)))
                if resolution not in seen_resolutions:
                    caps.available_resolutions.append(resolution)
                    seen_resolutions.add(resolution)
            caps.max_fps = max_fps_from_v4l2_listing(
                output, self.width, self.height, caps.preferred_format
            )
            
            self.logger.info(f"Camera capabilities: MJPEG={caps.supports_mjpeg}, "
                           f"YUYV={caps.supports_yuyv}, preferred={caps.preferred_format}, "
                           f"max_fps={caps.max_fps}")
            
        except Exception as e:
            self.logger.warning(f"Could not detect camera capabilities: {e}")
        
        return caps

    def _select_auto_capture_fps(self, caps: CameraCapabilities) -> None:
        """Use the camera's advertised ceiling before benchmarking the whole pipeline."""
        if not self.auto_fps or caps.max_fps is None:
            return
        if not math.isfinite(caps.max_fps) or caps.max_fps <= 0:
            return
        selected_fps = max(1, int(round(caps.max_fps)))
        if selected_fps != self.fps:
            self.logger.info(
                "Auto capture: camera advertises %.2f FPS at %dx%d; requesting %d FPS",
                caps.max_fps, self.width, self.height, selected_fps,
            )
        self.fps = selected_fps

    def _set_v4l2_controls(self) -> None:
        """Apply optional camera-specific V4L2 controls before opening capture."""
        control_specs = [
            control.strip()
            for control in config.V4L2_CAMERA_CONTROLS.split(";")
            if control.strip()
        ]
        for control_spec in control_specs:
            try:
                result = subprocess.run(
                    ['v4l2-ctl', '-d', f'/dev/video{self.camera_index}',
                     f'--set-ctrl={control_spec}'],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
            except Exception as exc:
                self.logger.warning(
                    "Could not apply V4L2 camera controls %s: %s", control_spec, exc
                )
                continue

            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "unknown V4L2 error").strip()
                self.logger.warning(
                    "V4L2 rejected camera controls %s: %s", control_spec, detail
                )
                continue
            self.logger.info("Applied V4L2 camera controls: %s", control_spec)

    def _set_v4l2_framerate(self) -> None:
        """Set the camera rate before a capture backend opens the device."""
        try:
            result = subprocess.run(
                ['v4l2-ctl', '-d', f'/dev/video{self.camera_index}',
                 '--set-parm', str(self.fps)],
                capture_output=True,
                text=True,
                timeout=2,
            )
        except Exception as exc:
            self.logger.warning("Could not request %d FPS from V4L2: %s", self.fps, exc)
            return

        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "unknown V4L2 error").strip()
            self.logger.warning("V4L2 rejected %d FPS request: %s", self.fps, detail)
            return
        self.logger.info("Requested %d FPS via v4l2-ctl before opening capture", self.fps)

    def _read_v4l2_framerate(self) -> Optional[float]:
        """Return the active driver rate when V4L2 exposes it."""
        try:
            result = subprocess.run(
                ['v4l2-ctl', '-d', f'/dev/video{self.camera_index}', '--get-parm'],
                capture_output=True,
                text=True,
                timeout=2,
            )
        except Exception as exc:
            self.logger.warning("Could not read active V4L2 FPS: %s", exc)
            return None
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "unknown V4L2 error").strip()
            self.logger.warning("Could not read active V4L2 FPS: %s", detail)
            return None

        fps = reported_fps_from_v4l2_status(result.stdout or "")
        if fps is not None:
            self.logger.info("V4L2 reports active capture rate %.2f FPS", fps)
        else:
            self.logger.warning("V4L2 did not report a parseable active FPS")
        return fps
    
    def _build_gstreamer_pipeline(self, use_hw_decode: bool = True, use_mjpeg: bool = True) -> str:
        """Build GStreamer pipeline string"""
        if use_mjpeg and use_hw_decode:
            return (
                f"v4l2src device=/dev/video{self.camera_index} ! "
                f"image/jpeg,width={self.width},height={self.height},framerate={self.fps}/1 ! "
                f"nvv4l2decoder mjpeg=1 ! "
                f"nvvidconv ! "
                f"video/x-raw,format=BGRx ! "
                f"videoconvert ! video/x-raw,format=BGR ! "
                f"appsink drop=1"
            )
        elif use_mjpeg:
            return (
                f"v4l2src device=/dev/video{self.camera_index} ! "
                f"image/jpeg,width={self.width},height={self.height},framerate={self.fps}/1 ! "
                f"jpegdec ! "
                f"videoconvert ! video/x-raw,format=BGR ! "
                f"appsink drop=1"
            )
        else:
            return (
                f"v4l2src device=/dev/video{self.camera_index} ! "
                f"video/x-raw,width={self.width},height={self.height},framerate={self.fps}/1 ! "
                f"videoconvert ! video/x-raw,format=BGR ! "
                f"appsink drop=1"
            )
    
    def open(self) -> bool:
        """Open the camera with automatic fallback"""
        with self._lock:
            caps = self._detect_capabilities()
            self._select_auto_capture_fps(caps)
            if self.auto_fps and caps.max_fps is None:
                self.logger.info(
                    "Auto capture: camera rate unavailable; using %d FPS fallback", self.fps
                )
            self._set_v4l2_controls()
            self._set_v4l2_framerate()
            
            pipelines_to_try = []
            
            if caps.supports_mjpeg:
                pipelines_to_try.append((PipelineType.GSTREAMER_HW_MJPEG, True, True))
                pipelines_to_try.append((PipelineType.GSTREAMER_SW_MJPEG, True, False))
            
            pipelines_to_try.append((PipelineType.V4L2, False, False))
            pipelines_to_try.append((PipelineType.OPENCV_DEFAULT, False, False))
            
            for pipeline_type, use_gst, use_hw in pipelines_to_try:
                self.logger.info(f"Trying: {pipeline_type.value}")
                
                if self.cap is not None:
                    self.cap.release()
                
                try:
                    if use_gst:
                        pipeline = self._build_gstreamer_pipeline(use_hw, caps.supports_mjpeg)
                        self.logger.debug(f"GStreamer pipeline: {pipeline}")
                        self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
                    elif pipeline_type == PipelineType.V4L2:
                        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_V4L2)
                        # Request compressed MJPEG so USB bandwidth does not force
                        # the camera into a much slower uncompressed mode.
                        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
                        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    else:
                        self.cap = cv2.VideoCapture(self.camera_index)
                        # The default OpenCV backend needs the same explicit MJPEG request.
                        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
                    
                    if self.cap.isOpened():
                        ret, frame = self.cap.read()
                        if ret and frame is not None:
                            self.is_open = True
                            self.pipeline_type = pipeline_type
                            self.driver_fps = self._read_v4l2_framerate()
                            
                            self.logger.info(f"SUCCESS: {pipeline_type.value} "
                                           f"(frame: {frame.shape[1]}x{frame.shape[0]})")
                            return True
                        else:
                            self.cap.release()
                    
                except Exception as e:
                    self.logger.warning(f"Failed: {pipeline_type.value} - {e}")
                
                self.logger.warning(f"Failed: {pipeline_type.value}")
            
            self.logger.error("All camera backends failed!")
            return False
    
    def read_frame(self) -> Optional[np.ndarray]:
        """Read, center-crop, and resize one frame; return ``None`` on failure."""
        with self._lock:
            if not self.is_open or self.cap is None:
                return None
            
            ret, frame = self.cap.read()
            
            if ret and frame is not None:
                self.last_frame_time = time.time()
                self.consecutive_failures = 0
                self.total_frames_captured += 1
                
                # Crop to square
                h, w = frame.shape[:2]
                size = min(h, w)
                start_x = (w - size) // 2
                start_y = (h - size) // 2
                frame = frame[start_y:start_y+size, start_x:start_x+size]
                
                # Resize to output size
                if frame.shape[0] != OUTPUT_SIZE:
                    frame = cv2.resize(frame, (OUTPUT_SIZE, OUTPUT_SIZE))
                
                return frame
            else:
                self.consecutive_failures += 1
                if self.consecutive_failures > 30:
                    self.logger.error(f"Too many consecutive frame failures ({self.consecutive_failures})")
                return None
    
    def close(self):
        """Release the capture backend and mark the camera closed."""
        with self._lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.is_open = False
            self.logger.info(f"Camera closed. Total frames: {self.total_frames_captured}")


class ThreadedFrameProcessor:
    """Move camera reads and model inference off the Tkinter thread.

    The camera thread keeps only recent frames. The processing thread runs the
    enabled model or models and keeps only recent results. Dropping stale queue
    entries prevents the GUI from falling farther behind during a slow frame.
    """
    
    def __init__(self, camera: CameraHandler, detector: 'YOLODetector',
                 mating_detector: Optional['YOLODetector'] = None,
                 max_queue_size: int = 2,
                 camera_fps: int = CAMERA_FPS_DEFAULT,
                 pair_every_n: int = None,
                 fly_length_px: float = 32.0):
        """Wire camera, detectors, bounded queues, pacing, and statistics."""
        self.camera = camera
        self.detector = detector  # Fly model
        self.mating_detector = mating_detector  # Mating model (for position tracking)
        
        # Queues for inter-thread communication
        self.frame_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self.result_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        
        # Thread control
        self.running = False
        self.camera_thread: Optional[threading.Thread] = None
        self.processing_thread: Optional[threading.Thread] = None
        
        # Statistics
        self.frames_captured = 0
        self.frames_processed = 0
        self.capture_fps = 0.0
        self.processing_fps = 0.0
        self.target_fps = max(1, int(camera_fps))
        self.fatal_error: Optional[str] = None
        self._camera_failure_started_at: Optional[float] = None
        
        self.pair_every_n = max(1, int(pair_every_n if pair_every_n is not None else MATING_PAIR_EVERY_N))
        self._last_mating_detections = []
        self._last_sustain_detections = []

        # Pair-only mode assigns motion-following IDs before synthesizing the two
        # placeholder flies expected by the monitor. Offline replay does the same.
        self.fly_length_px = float(fly_length_px)
        self._pair_box_tracker = None
        if config.PAIR_ONLY:
            self._pair_box_tracker = PairBoxTracker(
                fly_length_px=self.fly_length_px,
                match_distance_fl=config.PAIR_TRACK_MATCH_FL,
                coast_frames=int(config.PAIR_TRACK_COAST_SECONDS * max(1, int(camera_fps))),
            )

        self.logger = logging.getLogger(f"{__name__}.ThreadedFrameProcessor")
        if config.PAIR_ONLY:
            self.logger.info("Pair-only processing: single model (pair box), fly pair synthesized")
        else:
            self.logger.info("Dual model processing: Fly (ByteTrack) + Pair (every %s frame(s))", self.pair_every_n)
    
    def start(self):
        """Start capture and processing threads."""
        if self.running:
            return
        
        self.running = True
        self.frames_captured = 0
        self.frames_processed = 0
        self.fatal_error = None
        self._camera_failure_started_at = None
        
        # Start camera capture thread
        self.camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.camera_thread.start()
        
        # Start processing thread
        self.processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
        self.processing_thread.start()
        
        self.logger.info("Threaded frame processor started (target=%d fps)", self.target_fps)
    
    def stop(self):
        """Stop all threads."""
        self.running = False
        
        # Clear queues to unblock threads
        self._clear_queue(self.frame_queue)
        self._clear_queue(self.result_queue)
        
        # Wait for threads to finish
        if self.camera_thread and self.camera_thread.is_alive():
            self.camera_thread.join(timeout=1.0)
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=1.0)
        
        self.logger.info(f"Threaded processor stopped: {self.frames_captured} captured, "
                        f"{self.frames_processed} processed")
    
    def _clear_queue(self, q: queue.Queue):
        """Clear all items from a queue."""
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            pass

    @staticmethod
    def _put_latest(q: queue.Queue, item) -> None:
        """Keep the newest item when a bounded queue is full."""
        try:
            q.put_nowait(item)
            return
        except queue.Full:
            pass
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass
    
    def _camera_loop(self):
        """Camera capture loop (runs in separate thread)."""
        last_fps_time = time.time()
        fps_frame_count = 0
        
        while self.running:
            frame = self.camera.read_frame()
            
            if frame is not None:
                self._camera_failure_started_at = None
                self.frames_captured += 1
                fps_frame_count += 1
                
                # Report the rate at which the camera actually supplies frames.
                now = time.time()
                if now - last_fps_time >= 1.0:
                    self.capture_fps = fps_frame_count / (now - last_fps_time)
                    fps_frame_count = 0
                    last_fps_time = now
                
                # Auto mode captures at the camera ceiling and deliberately processes more slowly.
                # Retaining the newest frame prevents a full queue from turning that into video lag.
                self._put_latest(
                    self.frame_queue, (frame, time.time(), self.frames_captured)
                )
            else:
                if self._handle_camera_read_failure():
                    break
                time.sleep(0.01)  # Brief sleep if no frame

    def _handle_camera_read_failure(self, now: Optional[float] = None) -> bool:
        """Fail the live session after a sustained run of empty camera reads."""
        now = time.monotonic() if now is None else now
        if self._camera_failure_started_at is None:
            self._camera_failure_started_at = now
            return False

        elapsed = now - self._camera_failure_started_at
        if elapsed < config.CAMERA_FAILURE_TIMEOUT_SECONDS:
            return False

        if self.fatal_error is None:
            self.fatal_error = (
                "Camera stopped returning frames for "
                f"{elapsed:.1f}s (timeout {config.CAMERA_FAILURE_TIMEOUT_SECONDS:.1f}s)"
            )
            self.logger.error(self.fatal_error)
        self.running = False
        return True
    
    def _detect_frame(self, frame):
        """Run enabled models and return fly, strong-pair, and sustain-pair views.

        Pair-only mode runs one model and synthesizes two placeholder fly detections
        from each pair box. The offline runner does the same transformation, which
        keeps the monitor inputs consistent between recorded and live experiments.
        In the legacy two-model path, the sustain and strong pair views are identical.
        """
        if config.PAIR_ONLY:
            if self.mating_detector is None or getattr(self.mating_detector, "model", None) is None:
                raise RuntimeError("Pair-only processing requires a loaded mating-pair model")
            # Detect down to the lower sustain threshold once, then split the result.
            # Strong boxes may start or confirm a mating; sustain-only boxes may only
            # keep an existing mating alive. Equal thresholds disable this hysteresis.
            floor = min(config.MATING_PAIR_CONF, config.MATING_PAIR_SUSTAIN_CONF)
            pair_all = self.mating_detector.detect(frame, conf=floor)
            _raise_if_inference_failed(self.mating_detector, "pair model")
            self._last_sustain_detections = [d for d in pair_all
                                             if d.confidence >= config.MATING_PAIR_SUSTAIN_CONF]
            self._last_mating_detections = [d for d in pair_all
                                            if d.confidence >= config.MATING_PAIR_CONF]
            mating_detections = list(self._last_mating_detections)
            sustain_detections = list(self._last_sustain_detections)
            self._pair_box_tracker.assign(mating_detections, self.frames_processed)
            detections = synthetic_pair_from_boxes(mating_detections)
            return detections, mating_detections, sustain_detections

        # The legacy path tracks individual flies and runs the pair model at its
        # configured sampling interval.
        detections = []
        if self.detector and self.detector.model:
            detections = self.detector.track(frame)
            _raise_if_inference_failed(self.detector, "fly model")
        should_run_pair = (
            self.mating_detector
            and self.mating_detector.model
            and (self.frames_processed % self.pair_every_n == 0)
        )
        if should_run_pair:
            self._last_mating_detections = self.mating_detector.detect(frame)
            _raise_if_inference_failed(self.mating_detector, "pair model")
        mating_detections = list(self._last_mating_detections)
        return detections, mating_detections, mating_detections

    def _processing_loop(self):
        """Run enabled inference in a worker thread and publish the newest result."""
        last_fps_time = time.time()
        fps_frame_count = 0
        limiter = _FrameRateLimiter(self.target_fps)
        
        while self.running:
            try:
                # Get frame from queue (with timeout to check running flag)
                frame, timestamp, frame_num = self.frame_queue.get(timeout=0.1)

                limiter.wait()
                # A newer capture may have arrived while pacing. Use it so inference and the saved
                # video stay close to real time instead of working through stale queued frames.
                try:
                    while True:
                        frame, timestamp, frame_num = self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
                
                detections, mating_detections, sustain_detections = self._detect_frame(frame)

                self.frames_processed += 1
                fps_frame_count += 1
                
                # Report completed inference iterations, not camera capture speed.
                now = time.time()
                if now - last_fps_time >= 1.0:
                    self.processing_fps = fps_frame_count / (now - last_fps_time)
                    fps_frame_count = 0
                    last_fps_time = now
                
                # Put result in queue
                result = ProcessedFrame(
                    frame=frame,
                    detections=detections,
                    mating_detections=mating_detections,
                    timestamp=timestamp,
                    frame_number=frame_num,
                    sustain_detections=sustain_detections,
                )
                
                self._put_latest(self.result_queue, result)
                        
            except queue.Empty:
                continue  # No frame available, try again
            except Exception as exc:
                self.fatal_error = str(exc)
                self.running = False
                self.logger.exception("Frame processing stopped after inference failure")
                break
    
    def get_result(self) -> Optional[ProcessedFrame]:
        """Get latest processed frame (non-blocking)."""
        try:
            return self.result_queue.get_nowait()
        except queue.Empty:
            return None
    
    def get_stats(self) -> Dict:
        """Get processing statistics."""
        return {
            'frames_captured': self.frames_captured,
            'frames_processed': self.frames_processed,
            'capture_fps': self.capture_fps,
            'processing_fps': self.processing_fps,
            'frame_queue_size': self.frame_queue.qsize(),
            'result_queue_size': self.result_queue.qsize(),
            'fatal_error': self.fatal_error,
        }


def _raise_if_inference_failed(detector, label: str) -> None:
    """Raise the detector's saved backend error after an empty inference result."""
    error = getattr(detector, "last_inference_error", None)
    if error:
        raise RuntimeError(f"{label} inference failed: {error}")


def benchmark_processing_fps(camera, detector, mating_detector, pair_every_n,
                             measure_seconds: float = 3.0, warmup_frames: int = 5,
                             logger: Optional[logging.Logger] = None) -> float:
    """Measure the sustainable processing rate of the real two-model pipeline on this
    machine, so the live session can run at the fps the hardware actually delivers.

    Runs the same per-frame work as the processing thread -- fly model every frame, pair
    model every `pair_every_n` frames -- on freshly captured frames, and returns the achieved
    frames per second. The first `warmup_frames` inferences are discarded: CUDA/cuDNN autotune
    makes them unrepresentatively slow and they must not land inside the timed window. Returns
    0.0 if no frames could be read.

    Call this from the main thread with nothing else reading the camera, so the measurement
    sees the full frame rate instead of competing for frames. Raises RuntimeError if either model
    reports an inference error; a failed inference is not a successful benchmark frame.
    """
    log = logger or logging.getLogger(f"{__name__}.benchmark_processing_fps")

    if config.PAIR_ONLY and (
        mating_detector is None or getattr(mating_detector, "model", None) is None
    ):
        raise RuntimeError("Pair-only benchmark requires a loaded mating-pair model")

    def _infer(frame, count: int):
        """Run the same enabled-model work as one live processing iteration."""
        # Pair-only benchmarking runs exactly the one-model workload used live.
        if not config.PAIR_ONLY and detector is not None and getattr(detector, "model", None) is not None:
            detector.track(frame)
            _raise_if_inference_failed(detector, "fly model")
        run_pair = (mating_detector is not None
                    and getattr(mating_detector, "model", None) is not None
                    and (config.PAIR_ONLY or count % max(1, int(pair_every_n)) == 0))
        if run_pair:
            mating_detector.detect(frame)
            _raise_if_inference_failed(mating_detector, "pair model")

    # Warmup. Bound the read attempts so a dead camera can't spin here forever.
    warmed = attempts = 0
    while warmed < warmup_frames and attempts < warmup_frames * 20:
        attempts += 1
        frame = camera.read_frame()
        if frame is None:
            continue
        _infer(frame, warmed)
        warmed += 1

    frames = 0
    start = time.monotonic()
    while time.monotonic() - start < measure_seconds:
        frame = camera.read_frame()
        if frame is None:
            continue
        _infer(frame, frames)
        frames += 1
    elapsed = time.monotonic() - start

    fps = frames / elapsed if (elapsed > 0 and frames > 0) else 0.0
    has_pair = mating_detector is not None and getattr(mating_detector, "model", None) is not None
    log.info("FPS benchmark: %d frames in %.2fs -> %.1f fps sustainable "
             "(fly model=%s, pair model=%s every %s frame(s))",
             frames, elapsed, fps,
             detector is not None and getattr(detector, "model", None) is not None,
             has_pair, pair_every_n)
    return fps
