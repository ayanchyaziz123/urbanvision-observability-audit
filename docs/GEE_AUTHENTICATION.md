# Google Earth Engine authentication

The Sentinel-2 and NAIP collectors need an Earth Engine–enabled Google Cloud project. No credentials ship with this repository.

## 1. One-time project setup

1. Create (or choose) a Google Cloud project at https://console.cloud.google.com/.
2. Register the project for Earth Engine at https://code.earthengine.google.com/register (choose noncommercial/research use if that applies to you).
3. Enable the **Earth Engine API** for the project (APIs & Services → Library → "Google Earth Engine API").
4. Note the project ID, for example `my-urbanvision-project`.

## 2. Local machine (macOS, Linux, Windows)

```bash
pip install earthengine-api
earthengine authenticate          # opens a browser and stores a refresh token locally
export EE_PROJECT=my-urbanvision-project
python -c "import ee; ee.Initialize(project='$EE_PROJECT'); print(ee.Number(1).getInfo())"   # prints 1
```

Instead of the environment variable, you can set `gee.project` in `configs/default.yaml` or pass `--set gee.project=my-urbanvision-project`. The collectors can also run the browser flow themselves with `--authenticate`.

## 3. Google Colab

```python
import ee
ee.Authenticate()                                  # uses Colab's built-in auth flow
ee.Initialize(project="my-urbanvision-project")
import os; os.environ["EE_PROJECT"] = "my-urbanvision-project"
```

See `notebooks/01_data_collection_colab.ipynb`.

## 4. Service account (servers and scheduled jobs)

1. In the Cloud project, create a service account and a JSON key. Keep the key out of the repository: `.gitignore` excludes `service-account*.json`.
2. Register the service account for Earth Engine and give it the *Earth Engine Resource Viewer* role (or higher) in the project.
3. Configure:

```yaml
gee:
  project: my-urbanvision-project
  service_account: urbanvision@my-urbanvision-project.iam.gserviceaccount.com
  private_key_file: ~/keys/urbanvision-ee.json
```

## 5. Check that everything works

```bash
python -m src.data_collection.download_satellite --probe-only   # writes data/metadata/sentinel2_availability.json
python -m src.data_collection.download_naip --probe-only        # writes data/metadata/naip_availability.json
```

If initialisation fails, the error message names the missing piece (package, project or credentials).
