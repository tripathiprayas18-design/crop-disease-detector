# 🌿 Crop Disease Detector

Streamlit app that identifies plant leaf diseases (38 classes, 14 crops) from a photo.
Model: MobileNetV2 fine-tuned on PlantVillage (transfer learning), exported to TensorFlow Lite.

## Files
- `app.py` - the Streamlit app
- `crop_model.tflite` + `labels.txt` - trained model and class names (from the Colab notebook)
- `requirements.txt` - dependencies

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy free on Streamlit Community Cloud
1. Push this repo to GitHub (make sure `crop_model.tflite` and `labels.txt` are included).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. New app -> pick this repo, branch `main`, main file `app.py`.
4. Advanced settings -> Python version **3.12** (or 3.11) -> Deploy.

You get a permanent `https://<name>.streamlit.app` link.
