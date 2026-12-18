# AI Clipper site, v2

Same idea as the v1 site (`site/app.py`), but scored with the XGBoost model trained on 50 videos
(`training/`, stage S5: 18 raw features + context ±2 + temporal = 146 inputs), and it can cut the
best moments into clips. v1 and its 380-video model are not touched; both can run side by side.

## Run

```
pip install -r site/v2/requirements.txt
python site/v2/app.py --port 8091
```

Open http://127.0.0.1:8091, upload a video (.mp4 / .webm / .mov / .mkv, up to 3 GB). The page
shows the predicted replay curve and the top moments, then "Make clips" cuts 1-10 clips,
vertical 9:16 (framed on the face) or original frame, with or without burned-in subtitles.

The first run downloads the Whisper "small" model (~460 MB). If ffmpeg/ffprobe are not on PATH
(a Windows laptop), the ffmpeg binary from imageio-ffmpeg is used and copied to `site/v2/bin/`.

## Files

| file | what it does |
|---|---|
| `app.py` | HTTP server and job queue: upload, status, video, clip, clip files |
| `model.py` | loads `model/` and scores a video with `fable.features.stage_matrix` |
| `clips.py` | moments from scores, the heat curve, cutting clips with `pipeline/clip.py` helpers |
| `media.py` | ffmpeg/ffprobe fallback for machines without them |
| `export_model.py` | turns the training pickle into `model/model.json` + `meta.json` |
| `check_model.py` | scores the 50 training videos through this code as a sanity check |

`export_model.py` exists because the training pickle was saved on the GPU box with
`device=cuda`, and xgboost on a CPU machine refuses to unpickle it. The trees are copied out
unchanged; only the first `best_iteration + 1` = 5 trees are used, as with early stopping in training.

## Check

`python site/v2/check_model.py` on the 50 training videos (in-sample, so a bit above CV):

| metric | v2 code | random | CV in the report |
|---|---|---|---|
| PR-AUC | 0.202 | 0.117 | 0.190 |
| ROC-AUC | 0.618 | 0.507 | 0.609 |
| moment F1 | 0.358 | 0.313 | 0.344 |
| Spearman | 0.209 | 0.000 | 0.203 |

End to end on a 3:20 test video (laptop CPU): analysis 86 s, 2 clips cut in 15 s (vertical,
subtitles) and 7 s (original).

The model is weak: its scores stay close to 0.5 (threshold 0.504). On the test video no piece passed
the threshold, so the clips were the highest-scoring peaks, at least 60 s apart.
