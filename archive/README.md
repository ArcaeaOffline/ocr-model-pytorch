# Archive

Components retired from the active workflow, kept for reference.

Restore by moving files back and updating imports if ever needed.

## `classify.py`, `classifier/`

Tkinter GUI for manually labelling `samples/` crops into `labels.db`.

Superseded by [ArcaeaOffline/ocr-dataset-manager](https://github.com/ArcaeaOffline/ocr-dataset-manager).

## `inference_samples.py`

Evaluates the trained model against `samples/` + `labels.db`. Only useful
with the legacy dataset layout.

## `docker/`

Docker / docker-compose setup for GPU training sessions.
