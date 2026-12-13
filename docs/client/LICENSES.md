# Licences

HBU Fall Monitor bundles Python 3.12 (PSF License) and open-source packages. The full list
with each package's licence (read from the package metadata at build time) is in
`THIRD_PARTY_LICENSES.md` next to the installer files.

## IMPORTANT: Ultralytics YOLOv8 is AGPL-3.0

The person and pose detection uses **Ultralytics YOLOv8** (`ultralytics`,
`ultralytics-thop`, `ultralytics-platform`) and the **YOLOv8 model weights**
(`yolov8n.pt`, `yolov8n-pose.pt`), licensed under the **GNU Affero General Public License
v3.0 (AGPL-3.0)**.

What this means for the client (not legal advice; ask a lawyer):

- **Private or internal, non-commercial use** of this unmodified package: allowed under
  AGPL-3.0.
- **If you distribute HBU** (give or sell it to others) or **let others use it over a
  network**, AGPL-3.0 requires you to offer them the **complete source code of the whole
  application** (including your changes) under AGPL-3.0.
- **For commercial use without releasing your source code**, you need an **Ultralytics
  Enterprise License** (https://www.ultralytics.com/license), or replace the YOLO models
  with a model under a permissive licence (e.g. a pose model under Apache-2.0) and remove
  the `ultralytics` packages.

### Decision for this project (December 2026)

HBU is an **academic final-year project** and keeps Ultralytics YOLOv8 under AGPL-3.0. Its
own code is MIT-licensed, which is compatible: the combined application is distributed under
the terms of AGPL-3.0, with its complete source code. Anyone who receives the installer or the
portable zip may ask for that source; keep the project folder (or a public repository)
available for that. **A commercial, closed-source version** would need a separate Ultralytics
licence or a different, permissively licensed pose and object model.

## Other main components

| component | licence |
|---|---|
| PyTorch (torch) | BSD-style (Apache-2.0, BSD and others; see its metadata) |
| torchvision | BSD |
| OpenCV (opencv-python-headless) | Apache-2.0 |
| MediaPipe (hand landmarks) | Apache-2.0 |
| Streamlit | Apache-2.0 |
| FastAPI | MIT |
| Uvicorn | BSD-3-Clause |
| scikit-learn | BSD-3-Clause |
| NumPy, pandas | BSD-3-Clause |
| Matplotlib | PSF-based (Matplotlib licence) |
| pyttsx3 (offline voice) | MPL-2.0 |

Weak-copyleft (MPL-2.0) components such as pyttsx3 are used unmodified; if you modify their
files you must publish those files' changes.
