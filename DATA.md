# Dataset

EPFL CVLab "Multi-camera pedestrians" — Laboratory, 6 people. 4 synchronized,
calibrated cameras, indoor, 6 people, ~2.5 min, 25 fps, MPEG-4 `.avi`.
Source: https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/

`scripts/setup.sh` downloads these automatically if `data/` is missing. To fetch
manually instead:

| File | URL | Target path |
|---|---|---|
| Camera 0 video | https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c0.avi | `data/video/6p-c0.avi` |
| Camera 1 video | https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c1.avi | `data/video/6p-c1.avi` |
| Camera 2 video | https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c2.avi | `data/video/6p-c2.avi` |
| Camera 3 video | https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c3.avi | `data/video/6p-c3.avi` |
| Calibration (2 homographies/camera) | https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/calibration-6p.txt | `data/calib/calibration-6p.txt` |
| Ground truth | https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/gt_lab_6p.txt | `data/gt/gt_lab_6p.txt` |

```bash
mkdir -p data/video data/calib data/gt
curl -fL -o data/video/6p-c0.avi https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c0.avi
curl -fL -o data/video/6p-c1.avi https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c1.avi
curl -fL -o data/video/6p-c2.avi https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c2.avi
curl -fL -o data/video/6p-c3.avi https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c3.avi
curl -fL -o data/calib/calibration-6p.txt https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/calibration-6p.txt
curl -fL -o data/gt/gt_lab_6p.txt https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/gt_lab_6p.txt
```

GT/calibration file layout quirks (row-index-is-frame-index, the missing
head-plane homography on cams 2/3, etc.) are documented in `CLAUDE.md` and in
the docstrings of `src/prep/make_tracklets_epfl.py`.
