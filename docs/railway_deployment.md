# Railway Deployment Preparation

## Status

- Integration commit: 48281fa
- Branch: feat/final-side-integration
- Local HTTP health check: PASS (200)
- WebSocket router registration: PASS
- Full WebSocket inference: NOT VERIFIED
- Linux container build: NOT VERIFIED
- Railway deployment: NOT STARTED

## Server Startup

Run from the repository root.

    python -m pip install -r requirements.txt
    python -m pip install -e .
    python -m uvicorn server.main:app --host 0.0.0.0 --port $PORT

The existing requirements file is for local development.
A separate CPU-only Linux runtime dependency file should
be validated before production deployment.

## API

- GET /health
- /sessions
- /sessions/{id}/steps
- WebSocket /ws/frames?design=D01&device=phone

The WebSocket accepts binary JPEG frames and returns JSON.
The current stream endpoint supports TOP-only devices.

## Required Phone Runtime Assets

- runs/heads/dinov2_vits14_joint_strict_s0_261204_0737.pt
- data/registry/base6_dinov2_vits14_phone.npz
- data/d1 registration crops
- ~/.cache/assembleguide/hand_landmarker.task
- DINOv2 backbone weights
- configs/device_phone.yaml
- configs/calibration/d2.yaml
- designs and board configuration

The legacy head is available on Hugging Face.
The phone-specific registry was not found there.
Registration crops and hand model are not tracked by Git.

## Webcam Track

The current WebSocket endpoint does not support dual-camera
webcam streaming.

Local webcam inference additionally requires:

- runs/heads/resnet18_webmix_r3_s0_261210_0426.pt
- data/registry/base6_resnet18_webcam.npz
- data/d1_fixed
- data/d1_fixed_base (registry preparation)

These assets remain pending from the recognition owner.

## Deployment Checklist

- [x] Server import
- [x] HTTP health check
- [x] WebSocket route registration
- [x] Identify runtime assets
- [ ] Confirm final server branch with team
- [ ] Prepare Linux CPU-only dependencies
- [ ] Verify model downloads and cache paths
- [ ] Prepare phone registry and registration assets
- [ ] Validate OpenCV and MediaPipe Linux compatibility
- [ ] Check GUI dependencies in headless execution
- [ ] Build and test container
- [ ] Verify full WebSocket inference locally
- [ ] Measure memory, CPU usage and latency
- [ ] Configure persistent storage if required
- [ ] Review authentication and resource limits
- [ ] Confirm Railway plan and costs
- [ ] Deploy after team approval
- [ ] Verify HTTPS and WSS endpoints

## Environment

- PORT: provided by hosting environment
- ASSEMBLEGUIDE_DB: SQLite database path
- HF_HOME: optional model cache location
- HF_TOKEN: only if private assets require authentication

SQLite and stream output persistence must be configured
if results need to survive container replacement.

## Limitations

The phone calibration is provisional.
Health endpoint success does not establish inference readiness.
Local Windows dependency versions are not a validated Linux lockfile.
No public deployment URL or hosting cost has been confirmed.
