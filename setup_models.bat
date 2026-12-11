@echo off
rem Builds the offline EN->VI draft translation model (opus-mt-en-vi, CTranslate2 int8)
rem into models\opus-mt-en-vi. Needs torch only for the conversion, so it uses a
rem throw-away environment (about 1 GB download) that is deleted afterwards.
cd /d "%~dp0"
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
