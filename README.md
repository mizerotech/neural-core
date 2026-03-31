# NeuralCore (Academic Risk Assessment)

NeuralCore is a C99 command-line tool for predicting student exam performance, pass probability, and risk clusters from continuous assessment data. It trains a hybrid model (linear regression + logistic regression + k-means) and provides both a CLI and an interactive terminal UI.

## Features
- Train a hybrid model from CSV or PDF datasets
- Predict exam scores, pass probability, and risk cluster labels
- Batch scoring to CSV
- Interactive terminal UI for training, predictions, and data management
- Automatic evaluation reports and narrative summaries

## Quick Start

Build:
```bash
make
```

Train from the sample dataset:
```bash
make train
```

Predict with a trained model:
```bash
make predict
```

Or run the interactive menu (no arguments):
```bash
./neural
```

## CLI Usage

Training:
```bash
./neural --train <data.(csv|pdf)> <model.bin>
```

Single prediction:
```bash
./neural --predict <model.bin> <cat_total> <formative> <attendance> [--demo]
```

Model information:
```bash
./neural --info <model.bin>
```

Batch prediction:
```bash
./neural --batch <model.bin> <input.csv> <results.csv>
```

## Data Format

CSV inputs may include a header row. The expected columns are:
- `reg_no`
- `cat_total`
- `formative`
- `exam`
- `total` (optional)
- `attendance` (optional, default 100)

Minimal CSV example (header optional):
```csv
reg_no,cat_total,formative,exam,attendance
25RP001,18,22,45,90
25RP002,25,20,40,80
```

PDF inputs are parsed using `pdftotext` and must match the column layout used in the provided sample PDF.

## Outputs

Training produces:
- Model binary at the path you provide (e.g. `build/model.bin`)
- Evaluation report: `evaluation_report_YYYYMMDD_HHMMSS.txt`
- Narrative report: `narrative_report_YYYYMMDD_HHMMSS.txt`
- Demo summary (only if demo mode is enabled in the UI)

Prediction outputs include:
- Predicted exam score
- Projected total (scaled to 100)
- Pass probability and classification
- Risk cluster label (High/Medium/Low)

## Pass/Fail Rule

The default rule for pass classification is:
- `scaled_total >= 50` and `attendance >= 80`

These thresholds are defined in `src/config.h`.

## Configuration

Defaults are stored in `src/config.h` and can be adjusted in the interactive UI:
- Learning rate
- Epochs
- Pass probability threshold
- Train/test split ratio
- K-means cluster count and iterations

## Dependencies

- `gcc` (C99)
- `make`
- `pdftotext` (from Poppler) for PDF dataset loading

On Debian/Ubuntu:
```bash
sudo apt-get install build-essential poppler-utils
```

## Project Layout
- `src/` C sources
- `data/` sample CSV and PDF
- `build/` output artifacts (model files)

## Notes
- Attendance is clamped to `0..100`.
- CSV fields can be comma- or semicolon-delimited; quoted fields are supported.

## License
No license specified. Add one if you plan to distribute this publicly.
