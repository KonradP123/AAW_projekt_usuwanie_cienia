<<<<<<< HEAD
# Shadow Removal in High-Resolution Scans (GPU / OpenCL)

Projekt realizowany w ramach przedmiotu **Akceleracja algorytmów wizyjnych w GPU i OpenCL** (AGH).
Aplikacja usuwa cienie ze skanów na jednolitym tle (m.in. arkusze zielnikowe) z wykorzystaniem akceleracji filtracji Mean Shift w OpenCL oraz automatycznego fallbacku na CPU.

## Struktura projektu

- `src/` – finalny kod źródłowy w Pythonie (`pipeline.py`, notebook testowy, docelowo `gui.py`).
- `kernels/` – kernele OpenCL (`meanShift.cl`).
- `prototypes/` – kluczowe wersje prototypowe CPU:
  - `prototypes/v1_cpu_basic/` – pierwsza wersja z pojedynczym progowaniem.
  - `prototypes/v2_cpu_hysteresis/` – wersja z progowaniem z histerezą i zestawami parametrów.
- `references/` – oryginalne kernele referencyjne (OpenCV/OpenCL) użyte jako punkt odniesienia.
- `bin/` – pliki wynikowe (`EXE`, `DLL`) oraz opcjonalne paczki offline w wersji na nośnik.
- `data/input/` – zbiór obrazów wejściowych (np. `BG_0005.tif`).
- `data/output/` – posegregowane wyniki przetwarzania, mapy różnic oraz pomiary czasów (`v1_cpu/`, `v2_hysteresis/`, `v3_opencl/`).
- `docs/doxygen/` – konfiguracja i zasoby generatora dokumentacji Doxygen.
- `docs/report/` – raport końcowy, prezentacja i wykaz promptów Generative AI.

## Wymagania wstępne

- Python 3.10–3.12 (64-bit).
- Sterowniki karty graficznej ze wsparciem OpenCL ICD (w razie braku OpenCL aplikacja automatycznie przełącza się na CPU).
- Na systemach Linux (Ubuntu/Debian) w razie braku loadera OpenCL należy zainstalować pakiet `ocl-icd-libopencl1` oraz odpowiedni pakiet ICD dla posiadanego GPU.

## Instalacja środowiska wirtualnego `AAW_projekt`

### Windows (PowerShell)

```powershell
python -m venv AAW_projekt
.\AAW_projekt\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name=AAW_projekt --display-name="Python (AAW_projekt)"
```

Jeśli PowerShell zablokuje uruchomienie skryptu aktywacyjnego, jednorazowo wykonaj:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### Windows (CMD)

```bat
python -m venv AAW_projekt
AAW_projekt\Scripts\activate.bat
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

## Uruchomienie testów

Po aktywacji środowiska `AAW_projekt` uruchom Jupyter Lab w katalogu `src/` i wybierz kernel **Python (AAW_projekt)**:

```bash
jupyter lab src/
```
=======
# Shadow Removal in High-Resolution Scans (GPU / OpenCL)

Projekt realizowany w ramach przedmiotu **Akceleracja algorytmów wizyjnych w GPU i OpenCL** (AGH).
Aplikacja usuwa cienie ze skanów na jednolitym tle (m.in. arkusze zielnikowe) z wykorzystaniem akceleracji filtracji Mean Shift w OpenCL oraz automatycznego fallbacku na CPU.

## Struktura projektu

- `src/` – finalny kod źródłowy w Pythonie (`pipeline.py`, notebook testowy, docelowo `gui.py`).
- `kernels/` – kernele OpenCL (`meanShift.cl`).
- `prototypes/` – kluczowe wersje prototypowe CPU:
  - `prototypes/v1_cpu_basic/` – pierwsza wersja z pojedynczym progowaniem.
  - `prototypes/v2_cpu_hysteresis/` – wersja z progowaniem z histerezą i zestawami parametrów.
- `references/` – oryginalne kernele referencyjne (OpenCV/OpenCL) użyte jako punkt odniesienia.
- `bin/` – pliki wynikowe (`EXE`, `DLL`) oraz opcjonalne paczki offline w wersji na nośnik.
- `data/input/` – zbiór obrazów wejściowych (np. `BG_0005.tif`).
- `data/output/` – posegregowane wyniki przetwarzania, mapy różnic oraz pomiary czasów (`v1_cpu/`, `v2_hysteresis/`, `v3_opencl/`).
- `docs/doxygen/` – konfiguracja i zasoby generatora dokumentacji Doxygen.
- `docs/report/` – raport końcowy, prezentacja i wykaz promptów Generative AI.

## Wymagania wstępne

- Python 3.10–3.12 (64-bit).
- Sterowniki karty graficznej ze wsparciem OpenCL ICD (w razie braku OpenCL aplikacja automatycznie przełącza się na CPU).
- Na systemach Linux (Ubuntu/Debian) w razie braku loadera OpenCL należy zainstalować pakiet `ocl-icd-libopencl1` oraz odpowiedni pakiet ICD dla posiadanego GPU.

## Instalacja środowiska wirtualnego `AAW_projekt`

### Windows (PowerShell)

```powershell
python -m venv AAW_projekt
.\AAW_projekt\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name=AAW_projekt --display-name="Python (AAW_projekt)"
```

Jeśli PowerShell zablokuje uruchomienie skryptu aktywacyjnego, jednorazowo wykonaj:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### Windows (CMD)

```bat
python -m venv AAW_projekt
AAW_projekt\Scripts\activate.bat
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

## Uruchomienie testów

Po aktywacji środowiska `AAW_projekt` uruchom Jupyter Lab w katalogu `src/` i wybierz kernel **Python (AAW_projekt)**:

```bash
jupyter lab src/
```
>>>>>>> 18c3f6ad1f95f7c45929375fa356d963dbd0a32e
