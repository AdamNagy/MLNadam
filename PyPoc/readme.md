
## Env related commands
Create workspace/environment
python -m venv venv

Activate workspace/environment
Scripts/activate.bat
Scripts/deactivate.bat

Install dependencies
pip install -r requirements.txt

Running the server
uvicorn src.main:app --reload --port 8000
.\.venv\Scripts\python.exe -m uvicorn src.main:app --reload --port 8000

## Run with Docker

Install Docker Desktop (or Docker Engine with Compose), start it, and run from
the `PyPoc` folder:

```powershell
docker compose up --build
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/). Stop the app with
Ctrl+C or `docker compose down`. The image uses CPU inference and training.
Compose mounts `models` and `onnx-models` for published models and exports,
`datasets` read-only for labeled images, and `training-runs` for training
checkpoints, progress, and logs.
Ensure `models\yolo26n.pt` exists before starting: the legacy `/detect` endpoint
loads it on startup. Add other trusted `.pt` files to `models` as needed.
Restart the container after replacing weights with the same filename.

## Model tester

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) after starting the
server. Use the **Predict** tab to select a model, choose an image, and click
**Run prediction**. The **Train** tab contains dataset selection, fine-tuning,
run history, and checkpoint publishing. Switching tabs preserves your inputs
and results; training continues while you use Predict.
Detection models show labeled bounding boxes. Classification models (such as
`yolo11n-cls.pt`) show up to five ranked labels and confidence scores for the
whole image, without boxes. Pose models (such as `yolo11n-pose.pt`) show
labeled boxes and keypoints. The overlay hides keypoints with confidence below
0.5; keypoints without a confidence score are shown. Models for other tasks
can be selected for export, but not for prediction. FastAPI serves the UI
without a separate frontend setup.

`GET /models/details` returns each model's `name` and `task` (read from the
weights). `POST /predict` accepts multipart fields `model_name` and `file`.
All prediction responses include `task`, `model_name`, `filename`, and `image` dimensions
in pixels. `task: "detect"` adds `count` and `detections` (with boxes in image
pixels); `task: "classify"` adds `classifications`, a ranked list of
`class_id`, `class`, and `confidence` (0 to 1). `task: "pose"` adds `count` and
`poses`. Each pose contains a `class`, box `confidence`, `box`, and `keypoints`.
Each keypoint has pixel coordinates `x` and `y`, and `confidence` is `null`
when the model doesn't supply it. The typed variants are
documented in FastAPI's `/docs`. An unknown model returns `404`, an unsupported
task returns `422`, and an unreadable image returns `400`.

The classification fields use Ultralytics'
[YOLO classification results](https://docs.ultralytics.com/tasks/classify/#predict)
(`probs.top5`, `probs.top5conf`, and `names`).
Pose fields follow Ultralytics'
[YOLO pose results](https://docs.ultralytics.com/tasks/pose/#predict)
(`boxes`, `keypoints.xy`, and `keypoints.conf`). Keypoints retain the model's
order: the bundled `yolo11n-pose.pt` uses 17 COCO keypoints, while custom models
may use other layouts.

Only place trusted `.pt` weights in `models`. Loaded weights are cached; restart
the server after replacing a weights file with the same name.

## List available models

`GET /models` returns the sorted filenames of YOLO `.pt` files directly in the
project's `models` folder. It scans the folder on every request without loading
the listed weights. `POST /detect` still uses `yolo26n.pt`.

Example response:

```json
{"models": ["yolo11n-cls.pt", "yolo11n-pose.pt", "yolo26n.pt"]}
```

## Export a model to ONNX

In the model tester, select a model and click **Export to ONNX**. No image is
required. The page shows where the file was saved or tells you if it already
exists.

Send `POST /export` with this JSON body (the `.pt` extension is optional):

```json
{"model_name": "yolo26n.pt"}
```

The endpoint saves the result as `onnx-models\yolo26n.onnx` in the project root
and returns:

```json
{"onnx_file": "yolo26n.onnx", "reused": false}
```

If the ONNX file already exists, it is left unchanged and `reused` is `true`.
Unknown model names return `404`; use `GET /models` to see valid names.

## Fine-tune a classifier

Create `datasets\<name>\labels.json` and place images inside that dataset
folder. For example:

```text
datasets\
  products\
    labels.json
    images\
      apple-train.jpg
      orange-train.jpg
      apple-val.jpg
      orange-val.jpg
```

Use this JSON manifest format:

```json
{
  "images": [
    {"file": "images/apple-train.jpg", "label": "apple", "split": "train"},
    {"file": "images/orange-train.jpg", "label": "orange", "split": "train"},
    {"file": "images/apple-val.jpg", "label": "apple", "split": "val"},
    {"file": "images/orange-val.jpg", "label": "orange", "split": "val"}
  ]
}
```

Image paths are relative to the dataset folder; use `/` separators in JSON on
all operating systems. Each image has exactly one whole-image class. Dataset
and class names use letters, digits, `_`, or `-`, start with a letter or digit,
and are at most 64 characters. At least two classes are required, with images
from every class in both splits. Repeated paths and identical images across
train/val are rejected. Also keep near-duplicates and images of the same subject
or capture session in the same split. Four images are only a format example,
not a useful training dataset.

In **Train a classifier**, click **Refresh datasets and runs**, select the
base classifier and dataset, set epochs/image size, then **Start training**.
By default the feature-extraction layers are frozen and only the classification
head is trained. Uncheck the option to fine-tune all layers. Ultralytics adjusts
the classifier output to the dataset's classes automatically. This does not
preserve the original ImageNet class set.

Training uses a separate CPU process (two compute threads, batch size 8) and
never trains the cached inference model. The worker converts images to RGB and
creates a snapshot of the dataset and base weights in `training-runs\<job-id>`.
The UI shows completed epochs, validation top-1/top-5 accuracy, and recent logs.
Top-5 accuracy is not informative for datasets with five or fewer classes;
review top-1 and test on independent images. CPU training can be slow.

Only one training job runs at a time. Refreshing the page preserves job history.
Local API reloads do not cancel the separate worker; stopping the Docker
container interrupts its worker. Interrupted jobs are marked failed when read,
and can be started again as new runs (automatic resume is not implemented).

After reviewing the results, enter a unique name **without `.pt`** and click
**Add to models**. It copies the best checkpoint into `models`, never overwrites
existing weights, and refreshes the tester's model selection. You can test and
export it like any other classifier. Keep the app local: these training and
publishing endpoints have no authentication.

API: `GET /datasets`, `GET/POST /training/jobs`,
`GET /training/jobs/{id}`, `GET /training/jobs/{id}/log`, and
`POST /training/jobs/{id}/publish` (body `{"name": "products-cls"}`).
Training requests contain `model_name`, `dataset`, `epochs`, `imgsz`, and
`head_only`. Typed requests, jobs, and dataset details are documented in `/docs`.
See the [Ultralytics classification dataset format](https://docs.ultralytics.com/datasets/classify/)
and [training options](https://docs.ultralytics.com/modes/train/).