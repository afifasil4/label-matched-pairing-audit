@echo off
REM Makes the lesion crops, image tables and splits of BUSI (ultrasound) and CBIS-DDSM (mammography).
REM Run from breast_fusion/ with the project environment activated. Stops with exit code 1 if a step fails.
REM Before running, set --raw_dir and --dicom_dir below to the folders of your own downloads.
REM --dicom_dir is the folder CBIS-DDSM inside the manifest-* folder of the download from The Cancer Imaging Archive.

echo Step 1 of 2: BUSI (ultrasound)
python src/data/preprocess_busi.py ^
    --raw_dir "data/raw/BUSI/Dataset_BUSI_with_GT" ^
    --out_dir "data/processed/busi" ^
    --split_csv "data/splits/busi_splits.csv" ^
    --target_size 384 ^
    --seed 2026

if %ERRORLEVEL% NEQ 0 (
    echo BUSI preprocessing FAILED
    pause
    exit /b 1
)

echo Step 2 of 2: CBIS-DDSM (mammography)
python src/data/preprocess_cbis.py ^
    --dicom_dir "data/raw/CBIS-DDSM/manifest-ZkhPvrLo5216730872708713142/CBIS-DDSM" ^
    --csv_dir "data/raw/CBIS-DDSM-csv" ^
    --out_dir "data/processed" ^
    --splits_dir "data/splits" ^
    --target_size 384 ^
    --seed 2026

if %ERRORLEVEL% NEQ 0 (
    echo CBIS-DDSM preprocessing FAILED
    pause
    exit /b 1
)

echo Preprocessing finished
pause
