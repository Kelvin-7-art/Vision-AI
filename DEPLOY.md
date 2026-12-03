# Streamlit Community Cloud deployment

The application is in VisionAI/ on branch main. Keep .streamlit/config.toml and packages.txt at the repository root. Application dependencies are in VisionAI/requirements.txt.

In Streamlit Community Cloud choose Create app and deploy an existing GitHub repository.

| Setting | Value |
| --- | --- |
| Repository | Kelvin-7-art/Vision-AI |
| Branch | main |
| Main file | VisionAI/app.py |
| Advanced settings → Python | 3.12 |

Select Deploy and inspect the build logs. This package uses Linux CPU PyTorch wheels and packages.txt for OpenCV and MediaPipe system libraries. The model cache retains at most two entries to limit idle model memory. Active sessions and video processing also consume memory.

After startup, test Industrial inspection → Surface contrast demo → Example surface → Run analysis, then download a report. Test YOLO11 nano on a small photo. Model weights download on first use. Large models, simultaneous users and long videos can exceed Community Cloud resources.

Cloud inputs are processed on the hosted server. Remote live webcam streaming may need a TURN server. Uploaded images and camera snapshots are the simplest first deployment checks. Custom weed, defect and MRI weights still require the setup described in README.md. The repository contains no validated MRI model.
