@echo off
rem Downloads the GPU speech model, then builds the offline EN->VI draft translation model (opus-mt-en-vi, CTranslate2 int8)
rem into models\opus-mt-en-vi. Needs torch only for the conversion, so it uses a
rem throw-away environment (about 1 GB download) that is deleted afterwards.
cd /d "%~dp0"
rem Speech recognition on the Intel GPU: Intel's ready-made OpenVINO export of Whisper
rem small.en (about 0.5 GB). Without it the app recognises speech on the CPU, slower.
if not exist "models\whisper-small.en-fp16-ov\openvino_encoder_model.xml" (
  if not exist ".venv\Scripts\python.exe" (
    echo Run run.bat once first, so the app environment exists.
    exit /b 1
  )
  ".venv\Scripts\python.exe" -c "from huggingface_hub import snapshot_download as d; d('OpenVINO/whisper-small.en-fp16-ov', local_dir='models/whisper-small.en-fp16-ov')" || goto :error
)
if exist "models\opus-mt-en-vi\model.bin" (
  echo Model already present: models\opus-mt-en-vi
  exit /b 0
)
set CONV=%TEMP%\meet-translator-convert
python -m venv "%CONV%" || goto :error
"%CONV%\Scripts\python.exe" -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu || goto :error
"%CONV%\Scripts\python.exe" -m pip install -q ctranslate2 transformers sentencepiece sacremoses || goto :error
"%CONV%\Scripts\ct2-transformers-converter.exe" --model Helsinki-NLP/opus-mt-en-vi ^
  --output_dir models\opus-mt-en-vi --quantization int8 --copy_files source.spm target.spm || goto :error
rmdir /s /q "%CONV%"
echo Done: models\opus-mt-en-vi
exit /b 0
:error
echo Building the model failed.
exit /b 1
