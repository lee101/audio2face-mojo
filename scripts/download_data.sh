#!/usr/bin/env bash
# Download the training data. Nothing here is redistributed by this repo.
#  * Teacher labels: myned-ai/audio2face-emotion-arkit-teacher (Apache-2.0),
#    ARKit-52 blendshapes produced by NVIDIA Audio2Face-3D-v2.3.1-James.
#  * Audio: CREMA-D (Open Database License / ODbL 1.0), HF mirror myleslinder/crema-d.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/teacher data/raw
HF=https://huggingface.co/datasets
for f in train validation test; do
  [ -f data/teacher/$f.parquet ] || curl -fL -o data/teacher/$f.parquet \
    $HF/myned-ai/audio2face-emotion-arkit-teacher/resolve/main/data/$f.parquet
done
if [ ! -d data/raw/data/AudioWAV ]; then
  curl -fL -o data/raw/crema_d.tar.gz $HF/myleslinder/crema-d/resolve/main/data/crema_d.tar.gz
  tar -xzf data/raw/crema_d.tar.gz -C data/raw
fi
echo "CREMA-D wavs: $(ls data/raw/data/AudioWAV | wc -l)"
