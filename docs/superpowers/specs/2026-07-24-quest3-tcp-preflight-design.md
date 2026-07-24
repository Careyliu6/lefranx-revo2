# Quest 3 TCP Preflight Connection Design

## Goal

Allow the official Hand Tracking Streamer TCP connectivity probe to complete
before the real telemetry connection, without weakening strict failure handling
after telemetry begins.

## Root Cause

The VR application opens a short-lived TCP client in `OnStartStreaming()` to
verify that the configured server is reachable. It closes that empty connection
before `HandLandmarkStreamer` opens the connection that sends HTS lines.

`_StrictTCPServerLineReceiver` currently treats every client disconnect as
terminal. It therefore terminates calibration on the empty probe disconnect,
before the telemetry client can send its first line.

## Connection State

A TCP client is not a telemetry stream until the receiver has yielded its first
newline-terminated HTS line.

- Before the first line, an empty client disconnect is a connectivity probe.
  The receiver continues waiting for the telemetry client within the existing
  connection/calibration deadline.
- After the first line, a disconnect remains terminal and is propagated
  immediately.
- Parse errors remain terminal under `ErrorPolicy.STRICT`.
- The existing 250 ms read timeout remains terminal once a client is connected.
- The existing 30 second connection/calibration deadline remains unchanged.
- Cancellation must still wake a blocked receiver promptly.

No reconnect behavior is added after telemetry has started.

## Implementation Boundary

Only the LeRobot Quest receiver and its tests change. The VR application,
`vendor/hand-tracking-sdk`, robot code, public action schema, retargeting,
calibration thresholds, and hardware behavior remain unchanged.

## Verification

The localhost TCP tests must demonstrate:

1. an empty probe connection may connect and close before a real right-hand
   stream completes calibration;
2. a disconnect after the first HTS line remains a terminal background error;
3. existing cancellation, timeout, strict parsing, calibration, and integration
   tests continue to pass.
