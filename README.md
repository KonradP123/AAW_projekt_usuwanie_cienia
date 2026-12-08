# Usuwanie cieni z obrazów o wyskoiej rozdzielczości

Aplikacja usuwa cienie ze skanów na jednolitym tle z wykorzystaniem akceleracji filtracji Mean Shift w OpenCL.

## Struktura projektu

- `src/` – finalny kod źródłowy.
- `kernels/` – kernele OpenCL.
- `prototypes/` –  wersje prototypowe CPU:
- `references/` – oryginalne kernele referencyjne (OpenCV/OpenCL) użyte jako punkt odniesienia.
- `bin/` – pliki wynikowe (`EXE`, `DLL`).
- `data/input/` – zbiór obrazów wejściowych.
- `data/output/` –  wyniki przetwarzania oraz pomiary czasów.
- `docs/` – dokumentacja i raport końcowy.

## Wymagania wstępne

- Python 3.10–3.12 (64-bit).
- Sterowniki karty graficznej ze wsparciem OpenCL ICD (w razie braku OpenCL aplikacja automatycznie przełącza się na CPU).

## Instalacja środowiska wirtualnego `AAW_projekt`

### Windows (PowerShell)

```powershell
python -m venv AAW_projekt
.\AAW_projekt\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name=AAW_projekt --display-name="Python (AAW_projekt)"
```

### Linux / macOS

```bash
python3 -m venv AAW_projekt
source AAW_projekt/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name=AAW_projekt --display-name="Python (AAW_projekt)"
```
