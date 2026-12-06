## @file pipeline.py
#  @brief Potok przetwarzania do usuwania cieni ze skanow na jednolitym tle z akceleracja OpenCL.
#  @details Modul udostepnia gotowe zestawy parametrow, inicjalizacje kernela Mean Shift w OpenCL
#  z automatycznym fallbackiem na CPU oraz 6 niezaleznych funkcji odpowiadajacych kolejnym etapom
#  algorytmu. Kazdy etap zwraca dane potrzebne w dalszych krokach, obraz podgladowy BGR po przejsciu
#  danego etapu oraz zaktualizowany slownik logow czasowych.

import os
import sys
import time
import cv2
import numpy as np

try:
    import pyopencl as cl
    HAS_PYOPENCL = True
except ImportError:
    cl = None
    HAS_PYOPENCL = False


## @var PRESETS
#  @brief Slownik predefiniowanych zestawow parametrow (bezpieczny, sredni, agresywny).
PRESETS = {
    "bezpieczny": {
        "MS_SP": 12,
        "MS_SR": 22,
        "MS_MAX_ITER": 5,
        "MS_EPS": 1.0,
        "SIGMA_STRONG": 3.3,
        "SIGMA_WEAK": 2.5,
        "MAX_GAIN": 3.2,
        "CHROMA_STRENGTH": 0.65,
        "MIN_SIGMA_V": 1.5,
        "MIN_SIGMA_C": 2.0,
        "MIN_SIGMA_G": 2.0,
        "BG_RIGHT_SIGMA_MULT": 2.0,
        "V_DARK_OBJ_RATIO": 0.36,
        "V_STRONG_LOW_RATIO": 0.65,
        "C_STRONG_SIGMA_MULT": 4.5,
        "C_STRONG_V_RATIO": 0.07,
        "C_OBJ_SIGMA_MULT": 10.0,
        "C_OBJ_V_RATIO": 0.12,
        "C_WEAK_MARGIN": 5.0,
        "GRAD_OBJ_SIGMA_MULT": 15.0,
        "GRAD_OBJ_V_RATIO": 0.25,
        "HYST_ITERS_RATIO": 0.006,
        "HYST_ITERS_MIN": 8,
        "HYST_ITERS_MAX": 18,
        "ALPHA_DILATE_K": 16,
        "ALPHA_BLUR_K": 21,
        "MIN_SHADOW_AREA_RATIO": 0.0004,
        "DARK_SHADOW_V_RATIO": 0.0,
        "DARK_SHADOW_GRAD_RATIO": 0.0,
        "DARK_SHADOW_NEARBY_PX": 0,
        "OBJECT_PROTECT_K": 11,
        "DARK_SHADOW_FEATHER_K": 15,
    },
    "sredni": {
        "MS_SP": 15,
        "MS_SR": 25,
        "MS_MAX_ITER": 5,
        "MS_EPS": 1.0,
        "SIGMA_STRONG": 3.0,
        "SIGMA_WEAK": 2.2,
        "MAX_GAIN": 3.0,
        "CHROMA_STRENGTH": 0.9,
        "MIN_SIGMA_V": 1.5,
        "MIN_SIGMA_C": 2.0,
        "MIN_SIGMA_G": 2.0,
        "BG_RIGHT_SIGMA_MULT": 2.0,
        "V_DARK_OBJ_RATIO": 0.18,
        "V_STRONG_LOW_RATIO": 0.68,
        "C_STRONG_SIGMA_MULT": 5.0,
        "C_STRONG_V_RATIO": 0.08,
        "C_OBJ_SIGMA_MULT": 10.0,
        "C_OBJ_V_RATIO": 0.12,
        "C_WEAK_MARGIN": 6.0,
        "GRAD_OBJ_SIGMA_MULT": 15.0,
        "GRAD_OBJ_V_RATIO": 0.25,
        "HYST_ITERS_RATIO": 0.006,
        "HYST_ITERS_MIN": 8,
        "HYST_ITERS_MAX": 20,
        "ALPHA_DILATE_K": 16,
        "ALPHA_BLUR_K": 21,
        "MIN_SHADOW_AREA_RATIO": 0.0001,
        "DARK_SHADOW_V_RATIO": 0.45,
        "DARK_SHADOW_GRAD_RATIO": 0.08,
        "DARK_SHADOW_NEARBY_PX": 20,
        "OBJECT_PROTECT_K": 15,
        "DARK_SHADOW_FEATHER_K": 21,
    },
    "agresywny": {
        "MS_SP": 15,
        "MS_SR": 25,
        "MS_MAX_ITER": 5,
        "MS_EPS": 1.0,
        "SIGMA_STRONG": 2.8,
        "SIGMA_WEAK": 2.0,
        "MAX_GAIN": 6.0,
        "CHROMA_STRENGTH": 0.9,
        "MIN_SIGMA_V": 1.5,
        "MIN_SIGMA_C": 2.0,
        "MIN_SIGMA_G": 2.0,
        "BG_RIGHT_SIGMA_MULT": 2.0,
        "V_DARK_OBJ_RATIO": 0.10,
        "V_STRONG_LOW_RATIO": 0.50,
        "C_STRONG_SIGMA_MULT": 5.5,
        "C_STRONG_V_RATIO": 0.09,
        "C_OBJ_SIGMA_MULT": 10.0,
        "C_OBJ_V_RATIO": 0.12,
        "C_WEAK_MARGIN": 8.0,
        "GRAD_OBJ_SIGMA_MULT": 15.0,
        "GRAD_OBJ_V_RATIO": 0.25,
        "HYST_ITERS_RATIO": 0.012,
        "HYST_ITERS_MIN": 15,
        "HYST_ITERS_MAX": 40,
        "ALPHA_DILATE_K": 20,
        "ALPHA_BLUR_K": 25,
        "MIN_SHADOW_AREA_RATIO": 0.00003,
        "DARK_SHADOW_V_RATIO": 0.50,
        "DARK_SHADOW_GRAD_RATIO": 0.18,
        "DARK_SHADOW_NEARBY_PX": 25,
        "OBJECT_PROTECT_K": 5,
        "DARK_SHADOW_FEATHER_K": 15,
    },
}


def get_params(preset_name="bezpieczny", overrides=None):
    """!
    @brief Zwraca slownik parametrow na bazie wybranego presetu z opcjonalnym nadpisaniem wartosci.

    @param preset_name Nazwa zestawu parametrow ("bezpieczny", "sredni" lub "agresywny").
    @param overrides Opcjonalny slownik pojedynczych parametrow do nadpisania.
    @return Slownik z pelnym zestawem parametrow potoku.
    @throws KeyError Jesli podana nazwa presetu nie istnieje w PRESETS.
    """
    if preset_name not in PRESETS:
        raise KeyError(f"Nieznany preset: {preset_name}. Dostepne: {list(PRESETS.keys())}")
    params = PRESETS[preset_name].copy()
    if overrides is not None:
        params.update(overrides)
    return params


def resolve_kernel_path(kernel_filename="meanShift.cl"):
    """!
    @brief Wyznacza bezwzgledna sciezke do pliku kernela OpenCL.
    @details Obsluguje zarowno uruchomienie ze zrodel Pythona, jak i aplikacje spakowana
    przez PyInstaller (atrybut sys._MEIPASS).

    @param kernel_filename Nazwa pliku kernela lub pelna sciezka do pliku .cl.
    @return Bezwzgledna sciezka do istniejacego pliku kernela.
    @throws FileNotFoundError Jesli pliku nie uda sie odnalezc w katalogu modulu ani biezacym.
    """
    if os.path.isabs(kernel_filename) and os.path.isfile(kernel_filename):
        return kernel_filename

    search_dirs = []
    if hasattr(sys, "_MEIPASS"):
        search_dirs.append(sys._MEIPASS)
    search_dirs.append(os.path.dirname(os.path.abspath(__file__)))
    search_dirs.append(os.getcwd())

    for base_dir in search_dirs:
        candidate = os.path.join(base_dir, kernel_filename)
        if os.path.isfile(candidate):
            return candidate

    raise FileNotFoundError(f"Nie znaleziono pliku kernela OpenCL: {kernel_filename}")


def load_image(img_path):
    """!
    @brief Wczytuje obraz z dysku w formacie BGR (8-bit, 3 kanaly).

    @param img_path Sciezka do pliku graficznego (np. TIFF, PNG, JPG).
    @return Tablica NumPy (H, W, 3) typu uint8 w przestrzeni BGR.
    @throws FileNotFoundError Jesli OpenCV nie moglo wczytac obrazu.
    """
    img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Nie udalo sie wczytac pliku: {img_path}")
    return img_bgr


def init_opencl_meanshift(kernel_path="meanShift.cl", prefer_gpu=True):
    """!
    @brief Inicjalizuje kontekst OpenCL, kolejke polecen oraz kompiluje kernel meanshift_kernel.
    @details Automatycznie wybiera pierwsze dostepne urzadzenie GPU (lub CPU, gdy brak GPU
    albo prefer_gpu=False), bez interaktywnego pytania uzytkownika w konsoli.

    @param kernel_path Sciezka lub nazwa pliku .cl zawierajacego meanshift_kernel.
    @param prefer_gpu Jesli True, preferuje urzadzenia typu GPU przed CPU.
    @return Slownik stanu OpenCL (klucze: ctx, queue, kernel, device, device_name, kernel_path).
    @throws RuntimeError Jesli PyOpenCL nie jest zainstalowane lub brak urzadzen OpenCL.
    """
    if not HAS_PYOPENCL:
        raise RuntimeError("Biblioteka pyopencl nie jest zainstalowana.")

    resolved_path = resolve_kernel_path(kernel_path)
    with open(resolved_path, "r", encoding="utf-8") as f:
        kernel_src = f.read()

    platforms = cl.get_platforms()
    device = None
    order = (
        [cl.device_type.GPU, cl.device_type.CPU]
        if prefer_gpu
        else [cl.device_type.CPU, cl.device_type.GPU]
    )

    for dev_type in order:
        for platform in platforms:
            try:
                devices = platform.get_devices(device_type=dev_type)
            except cl.LogicError:
                devices = []
            if devices:
                device = devices[0]
                break
        if device is not None:
            break

    if device is None:
        raise RuntimeError("Nie znaleziono zadnego urzadzenia obslugujacego OpenCL.")

    ctx = cl.Context([device])
    queue = cl.CommandQueue(ctx)
    prg = cl.Program(ctx, kernel_src).build()
    kernel = cl.Kernel(prg, "meanshift_kernel")

    return {
        "ctx": ctx,
        "queue": queue,
        "kernel": kernel,
        "device": device,
        "device_name": device.name.strip(),
        "kernel_path": resolved_path,
    }


def _run_meanshift_opencl_buffer(img_bgr, sp, sr, max_iter, eps, cl_state):
    """!
    @brief Funkcja pomocnicza wykonujaca filtracje Mean Shift na GPU/CPU przez OpenCL.
    @details Konwertuje obraz BGR do ciaglego BGRA (uchar4), alokuje bufory w pamieci
    urzadzenia, uruchamia kernel meanshift_kernel i zwraca wyjsciowy obraz BGR.

    @param img_bgr Obraz wejsciowy (H, W, 3) typu uint8 w formacie BGR.
    @param sp Promien przestrzenny okna (MS_SP).
    @param sr Promien kolorystyczny okna (MS_SR).
    @param max_iter Maksymalna liczba iteracji Mean Shift.
    @param eps Prog zbieznosci zatrzymujacy iteracje.
    @param cl_state Slownik stanu OpenCL zwrocony przez init_opencl_meanshift().
    @return Przefiltrowany obraz (H, W, 3) typu uint8 w formacie BGR.
    """
    ctx = cl_state["ctx"]
    queue = cl_state["queue"]
    kernel = cl_state["kernel"]

    img_bgra = np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2BGRA))
    rows, cols = img_bgra.shape[:2]

    mf = cl.mem_flags
    in_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=img_bgra)
    out_buf = cl.Buffer(ctx, mf.WRITE_ONLY, img_bgra.nbytes)

    kernel(
        queue,
        (cols, rows),
        None,
        out_buf,
        in_buf,
        np.int32(cols),
        np.int32(rows),
        np.int32(sp),
        np.int32(sr),
        np.int32(max_iter),
        np.float32(eps),
    )

    out_bgra = np.empty_like(img_bgra)
    cl.enqueue_copy(queue, out_bgra, out_buf).wait()
    in_buf.release()
    out_buf.release()

    return np.ascontiguousarray(out_bgra[:, :, :3])


def step_mean_shift(img_bgr, params, cl_state=None, use_opencl=True, kernel_path="meanShift.cl", timings=None):
    """!
    @brief Etap 1: Filtracja Mean Shift z zachowaniem krawedzi (OpenCL lub fallback CPU).
    @details Wygladza fakture papieru i drobny szum przed ekstrakcja cech. Jesli OpenCL
    jest niedostepne lub zglosi blad, automatycznie przelacza sie na cv2.pyrMeanShiftFiltering.

    @param img_bgr Obraz wejsciowy (H, W, 3) uint8 w formacie BGR.
    @param params Slownik parametrow (wymagane: MS_SP, MS_SR; opcjonalne: MS_MAX_ITER, MS_EPS).
    @param cl_state Opcjonalny, wczesniej zainicjalizowany stan OpenCL z init_opencl_meanshift().
    @param use_opencl Jesli True, probuje wykonac filtracje w OpenCL; jesli False, wymusza CPU.
    @param kernel_path Sciezka do pliku meanShift.cl (uzywana tylko gdy cl_state is None).
    @param timings Opcjonalny slownik logow czasowych do zaktualizowania.
    @return Krotka (data, stage_img, timings):
            - data: slownik z kluczami "img_ms", "backend", "cl_state",
            - stage_img: obraz BGR po filtracji Mean Shift (H, W, 3) uint8,
            - timings: slownik logow czasowych z wpisem "mean_shift".
    """
    timings = {} if timings is None else dict(timings)
    active_cl = cl_state
    backend = "CPU (OpenCV pyrMeanShiftFiltering)"

    if use_opencl and active_cl is None:
        try:
            t_init = time.perf_counter()
            active_cl = init_opencl_meanshift(kernel_path=kernel_path)
            timings["opencl_init"] = time.perf_counter() - t_init
        except Exception as exc:
            active_cl = None
            backend = f"CPU fallback ({exc})"

    sp = int(params["MS_SP"])
    sr = int(params["MS_SR"])
    max_iter = int(params.get("MS_MAX_ITER", 5))
    eps = float(params.get("MS_EPS", 1.0))

    t0 = time.perf_counter()
    if use_opencl and active_cl is not None:
        try:
            img_ms = _run_meanshift_opencl_buffer(img_bgr, sp, sr, max_iter, eps, active_cl)
            backend = f"OpenCL ({active_cl['device_name']})"
        except Exception as exc:
            img_ms = cv2.pyrMeanShiftFiltering(img_bgr, sp=sp, sr=sr)
            backend = f"CPU fallback ({exc})"
    else:
        img_ms = cv2.pyrMeanShiftFiltering(img_bgr, sp=sp, sr=sr)
    timings["mean_shift"] = time.perf_counter() - t0

    stage_img = img_ms.copy()
    data = {
        "img_ms": img_ms,
        "backend": backend,
        "cl_state": active_cl,
    }
    return data, stage_img, timings


def step_extract_features(img_ms, timings=None):
    """!
    @brief Etap 2: Ekstrakcja cech barwnych (HSV) oraz modulu gradientu Sobela.
    @details Wydziela kanal nasycenia (C_ms) i jasnosci (V_ms) z obrazu po Mean Shifcie
    oraz oblicza gradient jasnosci wykrywajacy ostre krawedzie obiektow.

    @param img_ms Obraz BGR po filtracji Mean Shift (H, W, 3) uint8.
    @param timings Opcjonalny slownik logow czasowych do zaktualizowania.
    @return Krotka (data, stage_img, timings):
            - data: slownik z kluczami "hsv_ms", "C_ms", "V_ms", "grad_mag",
            - stage_img: kolorowa mapa znormalizowanego gradientu Sobela (BGR uint8),
            - timings: slownik logow czasowych z wpisem "kolory".
    """
    timings = {} if timings is None else dict(timings)

    t0 = time.perf_counter()
    hsv_ms = cv2.cvtColor(img_ms, cv2.COLOR_BGR2HSV)
    C_ms = hsv_ms[:, :, 1]
    V_ms = hsv_ms[:, :, 2]

    gx = cv2.Sobel(V_ms, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(V_ms, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    timings["kolory"] = time.perf_counter() - t0

    grad_norm = cv2.normalize(grad_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    stage_img = cv2.applyColorMap(grad_norm, cv2.COLORMAP_INFERNO)

    data = {
        "hsv_ms": hsv_ms,
        "C_ms": C_ms,
        "V_ms": V_ms,
        "grad_mag": grad_mag,
    }
    return data, stage_img, timings


def step_histogram_thresholds(img_bgr, V_ms, C_ms, grad_mag, params, timings=None):
    """!
    @brief Etap 3: Analiza histogramu jasnosci, estymacja statystyk tla i wyznaczenie progow adaptacyjnych.
    @details Wyznacza prog Otsu, dominante jasnosci tla v_bg oraz odchylenie sigma_v z prawego ogona
    rozkladu (odporne na cien). Na wycinku czystego papieru clean_bg mierzy statystyki nasycenia,
    gradientu i barwe referencyjna bg_bgr, a nastepnie oblicza wszystkie progi segmentacji.

    @param img_bgr Oryginalny obraz wejsciowy (H, W, 3) uint8 w formacie BGR.
    @param V_ms Kanal jasnosci V po Mean Shifcie (H, W) uint8.
    @param C_ms Kanal nasycenia S po Mean Shifcie (H, W) uint8.
    @param grad_mag Modul gradientu Sobela na V_ms (H, W) float32.
    @param params Slownik parametrow potoku.
    @param timings Opcjonalny slownik logow czasowych do zaktualizowania.
    @return Krotka (data, stage_img, timings):
            - data: slownik ze statystykami tla, maska clean_bg i wszystkimi wyliczonymi progami,
            - stage_img: obraz BGR z podswietlonym na zielono obszarem czystego tla clean_bg,
            - timings: slownik logow czasowych z wpisem "progi_histogram".
    """
    timings = {} if timings is None else dict(timings)

    t0 = time.perf_counter()
    otsu_v, _ = cv2.threshold(V_ms, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_v = int(otsu_v)

    hist_v = np.bincount(V_ms.ravel(), minlength=256)
    v_bg = int(np.argmax(hist_v[otsu_v:]) + otsu_v)

    right_tail = V_ms[V_ms >= v_bg].astype(np.float32)
    sigma_v = (
        max(float(np.sqrt(np.mean((right_tail - v_bg) ** 2))), float(params["MIN_SIGMA_V"]))
        if right_tail.size > 10
        else 3.0
    )

    clean_bg = (V_ms >= v_bg - sigma_v) & (V_ms <= v_bg + float(params["BG_RIGHT_SIGMA_MULT"]) * sigma_v)

    if np.any(clean_bg):
        c_bg_vals = C_ms[clean_bg].astype(np.float32)
        g_bg_vals = grad_mag[clean_bg]

        c_bg = float(np.mean(c_bg_vals))
        sigma_c = max(float(np.std(c_bg_vals)), float(params["MIN_SIGMA_C"]))

        g_bg = float(np.mean(g_bg_vals))
        sigma_g = max(float(np.std(g_bg_vals)), float(params["MIN_SIGMA_G"]))

        bg_bgr = np.mean(img_bgr[clean_bg], axis=0).astype(np.float32)
    else:
        c_bg = 4.0
        sigma_c = 2.5
        g_bg = 5.0
        sigma_g = 5.0
        bg_bgr = np.array([v_bg, v_bg, v_bg], dtype=np.float32)

    v_strong_high = v_bg - float(params["SIGMA_STRONG"]) * sigma_v
    v_weak_high = v_bg - float(params["SIGMA_WEAK"]) * sigma_v
    V_DARK_OBJ = int(float(params["V_DARK_OBJ_RATIO"]) * v_bg)
    V_WEAK_LOW = V_DARK_OBJ
    V_STRONG_LOW = int(float(params["V_STRONG_LOW_RATIO"]) * v_bg)

    C_STRONG_MAX = max(
        c_bg + float(params["C_STRONG_SIGMA_MULT"]) * sigma_c,
        float(params["C_STRONG_V_RATIO"]) * v_bg,
    )
    C_OBJ_THRESH = max(
        c_bg + float(params["C_OBJ_SIGMA_MULT"]) * sigma_c,
        float(params["C_OBJ_V_RATIO"]) * v_bg,
    )
    C_WEAK_MAX = C_OBJ_THRESH + float(params["C_WEAK_MARGIN"])
    GRAD_OBJ_THRESH = max(
        g_bg + float(params["GRAD_OBJ_SIGMA_MULT"]) * sigma_g,
        float(params["GRAD_OBJ_V_RATIO"]) * v_bg,
    )
    HYST_ITERS = int(
        np.clip(
            min(V_ms.shape[:2]) * float(params["HYST_ITERS_RATIO"]),
            int(params["HYST_ITERS_MIN"]),
            int(params["HYST_ITERS_MAX"]),
        )
    )
    timings["progi_histogram"] = time.perf_counter() - t0

    stage_img = (img_bgr.astype(np.float32) * 0.45).astype(np.uint8)
    green_tint = np.array([80, 220, 80], dtype=np.float32)
    stage_img[clean_bg] = np.clip(
        img_bgr[clean_bg].astype(np.float32) * 0.65 + green_tint * 0.35, 0, 255
    ).astype(np.uint8)

    data = {
        "otsu_v": otsu_v,
        "v_bg": v_bg,
        "sigma_v": sigma_v,
        "clean_bg": clean_bg,
        "c_bg": c_bg,
        "sigma_c": sigma_c,
        "g_bg": g_bg,
        "sigma_g": sigma_g,
        "bg_bgr": bg_bgr,
        "v_strong_high": v_strong_high,
        "v_weak_high": v_weak_high,
        "V_DARK_OBJ": V_DARK_OBJ,
        "V_WEAK_LOW": V_WEAK_LOW,
        "V_STRONG_LOW": V_STRONG_LOW,
        "C_STRONG_MAX": C_STRONG_MAX,
        "C_OBJ_THRESH": C_OBJ_THRESH,
        "C_WEAK_MAX": C_WEAK_MAX,
        "GRAD_OBJ_THRESH": GRAD_OBJ_THRESH,
        "HYST_ITERS": HYST_ITERS,
    }
    return data, stage_img, timings


def step_object_mask(V_ms, C_ms, grad_mag, thresholds, timings=None):
    """!
    @brief Etap 4: Budowa binarnej maski obiektow chronionych przed korekcja cienia.
    @details Laczy trzy skladniki: obiekty barwne (liscie), bardzo ciemne elementy
    neutralne (druk etykiety, linijka) oraz ostre nasycone krawedzie, a nastepnie
    domyka drobne dziury morfologicznie (elipsa 5x5).

    @param V_ms Kanal jasnosci V po Mean Shifcie (H, W) uint8.
    @param C_ms Kanal nasycenia S po Mean Shifcie (H, W) uint8.
    @param grad_mag Modul gradientu Sobela na V_ms (H, W) float32.
    @param thresholds Slownik progow zwrocony przez step_histogram_thresholds().
    @param timings Opcjonalny slownik logow czasowych do zaktualizowania.
    @return Krotka (data, stage_img, timings):
            - data: slownik z kluczami "maska_obiektow", "maska_liscie", "maska_ciemne", "maska_ostre",
            - stage_img: kolorowy podglad maski obiektow BGR (zielony: liscie, niebieski: ciemne,
                         czerwony: ostre krawedzie, bialy: piksele dodane przez domkniecie),
            - timings: slownik logow czasowych z wpisem "maska_obiektow".
    """
    timings = {} if timings is None else dict(timings)

    t0 = time.perf_counter()
    maska_liscie = C_ms > thresholds["C_OBJ_THRESH"]
    maska_ciemne = V_ms < thresholds["V_DARK_OBJ"]
    maska_ostre = (
        (grad_mag > thresholds["GRAD_OBJ_THRESH"])
        & (V_ms < thresholds["v_strong_high"])
        & (C_ms > thresholds["C_STRONG_MAX"])
    )

    maska_raw = maska_liscie | maska_ciemne | maska_ostre
    k_obj = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    maska_obiektow = cv2.morphologyEx(maska_raw.astype(np.uint8), cv2.MORPH_CLOSE, k_obj) > 0
    timings["maska_obiektow"] = time.perf_counter() - t0

    stage_img = np.zeros((V_ms.shape[0], V_ms.shape[1], 3), dtype=np.uint8)
    stage_img[maska_obiektow] = (220, 220, 220)
    stage_img[maska_liscie] = (60, 200, 60)
    stage_img[maska_ciemne] = (230, 140, 40)
    stage_img[maska_ostre] = (50, 50, 230)

    data = {
        "maska_obiektow": maska_obiektow,
        "maska_liscie": maska_liscie,
        "maska_ciemne": maska_ciemne,
        "maska_ostre": maska_ostre,
    }
    return data, stage_img, timings


def step_shadow_mask(V_ms, C_ms, grad_mag, maska_obiektow, thresholds, params, timings=None):
    """!
    @brief Etap 5: Segmentacja cienia przez podwojne progowanie z histereza i budowa mapy alpha.
    @details Wyznacza ziarna cienia (strong_mask) oraz maske dopuszczalna (weak_mask), rozlewa je
    iteracyjnie, opcjonalnie odzyskuje gladki bardzo ciemny cien w poblizu maski glownej, usuwa
    drobne artefakty ponizej progu powierzchni i wyznacza miekka mape alpha z buforem object_protect.

    @param V_ms Kanal jasnosci V po Mean Shifcie (H, W) uint8.
    @param C_ms Kanal nasycenia S po Mean Shifcie (H, W) uint8.
    @param grad_mag Modul gradientu Sobela na V_ms (H, W) float32.
    @param maska_obiektow Maska obiektow (H, W) bool ze step_object_mask().
    @param thresholds Slownik progow i statystyk tla ze step_histogram_thresholds().
    @param params Slownik parametrow potoku.
    @param timings Opcjonalny slownik logow czasowych do zaktualizowania.
    @return Krotka (data, stage_img, timings):
            - data: slownik z kluczami "shadow_mask", "alpha", "strong_mask", "weak_mask",
                    "dark_shadow_mask", "object_protect",
            - stage_img: wizualizacja mapy alpha w palecie COLORMAP_MAGMA (BGR uint8),
            - timings: slownik logow czasowych z wpisem "maska_cienia+morfologia".
    """
    timings = {} if timings is None else dict(timings)

    t0 = time.perf_counter()
    v_bg = thresholds["v_bg"]
    g_bg = thresholds["g_bg"]
    sigma_g = thresholds["sigma_g"]

    strong_mask = (
        (~maska_obiektow)
        & (V_ms < thresholds["v_strong_high"])
        & (V_ms >= thresholds["V_STRONG_LOW"])
        & (C_ms <= thresholds["C_STRONG_MAX"])
    ).astype(np.uint8)

    weak_mask = (
        (~maska_obiektow)
        & (V_ms < thresholds["v_weak_high"])
        & (V_ms >= thresholds["V_WEAK_LOW"])
        & (C_ms <= thresholds["C_WEAK_MAX"])
    ).astype(np.uint8)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    strong_mask = cv2.morphologyEx(strong_mask, cv2.MORPH_OPEN, k3)

    cur = strong_mask.copy()
    for _ in range(thresholds["HYST_ITERS"]):
        nxt = cv2.dilate(cur, k3) & weak_mask
        if np.array_equal(nxt, cur):
            break
        cur = nxt

    shadow_mask = cur
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_CLOSE, k_close)
    shadow_mask[maska_obiektow] = 0

    min_shadow_area = max(1000, int(V_ms.size * float(params["MIN_SHADOW_AREA_RATIO"])))
    dark_grad_max = max(g_bg + 2.0 * sigma_g, float(params["DARK_SHADOW_GRAD_RATIO"]) * v_bg)
    dark_candidate = (
        maska_obiektow
        & (V_ms < float(params["DARK_SHADOW_V_RATIO"]) * v_bg)
        & (grad_mag < dark_grad_max)
    ).astype(np.uint8)

    num_dark, dark_labels, dark_stats, _ = cv2.connectedComponentsWithStats(dark_candidate, connectivity=8)
    dark_shadow_mask = np.zeros_like(shadow_mask)
    if num_dark > 1 and float(params["DARK_SHADOW_NEARBY_PX"]) > 0.0:
        distance_to_shadow = cv2.distanceTransform((shadow_mask == 0).astype(np.uint8), cv2.DIST_L2, 3)
        for label in range(1, num_dark):
            if dark_stats[label, cv2.CC_STAT_AREA] < min_shadow_area:
                continue
            ys, xs = np.where(dark_labels == label)
            if float(np.min(distance_to_shadow[ys, xs])) <= float(params["DARK_SHADOW_NEARBY_PX"]):
                dark_shadow_mask[ys, xs] = 1

    shadow_mask = np.maximum(shadow_mask, dark_shadow_mask)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(shadow_mask, connectivity=8)
    filtered_shadow = np.zeros_like(shadow_mask)
    for label in range(1, num_labels):
        if stats[label, cv2.CC_STAT_AREA] >= min_shadow_area:
            filtered_shadow[labels == label] = 1
    shadow_mask = filtered_shadow

    dil_k = max(1, int(params["ALPHA_DILATE_K"]) | 1)
    blur_k = max(1, int(params["ALPHA_BLUR_K"]) | 1)
    k_ext = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))
    shadow_ext = cv2.dilate(shadow_mask, k_ext)
    alpha = cv2.GaussianBlur(shadow_ext.astype(np.float32), (blur_k, blur_k), 0)

    feather_k = max(1, int(params["DARK_SHADOW_FEATHER_K"]) | 1)
    dark_zone = cv2.dilate(
        dark_shadow_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (feather_k, feather_k)),
    ) > 0

    protect_k = max(1, int(params["OBJECT_PROTECT_K"]) | 1)
    object_protect = cv2.dilate(
        maska_obiektow.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (protect_k, protect_k)),
    ) > 0
    object_protect &= ~dark_zone & (shadow_mask == 0)

    alpha[object_protect] = 0.0
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
    alpha[object_protect] = 0.0
    timings["maska_cienia+morfologia"] = time.perf_counter() - t0

    alpha_u8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    stage_img = cv2.applyColorMap(alpha_u8, cv2.COLORMAP_MAGMA)

    data = {
        "shadow_mask": shadow_mask,
        "alpha": alpha,
        "strong_mask": strong_mask,
        "weak_mask": weak_mask,
        "dark_shadow_mask": dark_shadow_mask,
        "object_protect": object_protect,
    }
    return data, stage_img, timings


def step_remove_shadow(img_bgr, alpha, thresholds, params, timings=None):
    """!
    @brief Etap 6: Korekcja jasnosci cienia i neutralizacja zafarbu barwnego.
    @details Oblicza iloraz jasnosci docelowej tla do jasnosci piksela na oryginalnym obrazie,
    moduluje wzmocnienie mapa alpha i czesciowo miesza wynik z neutralnym kolorem papieru bg_bgr.

    @param img_bgr Oryginalny obraz wejsciowy (H, W, 3) uint8 w formacie BGR.
    @param alpha Miekka mapa wag cienia z zakresu [0, 1] (H, W) float32 ze step_shadow_mask().
    @param thresholds Slownik statystyk tla (wymagane: v_bg, bg_bgr).
    @param params Slownik parametrow (wymagane: MAX_GAIN, CHROMA_STRENGTH).
    @param timings Opcjonalny slownik logow czasowych do zaktualizowania.
    @return Krotka (data, stage_img, timings):
            - data: slownik z kluczami "res_bgr", "gain_map", "diff_x10",
            - stage_img: koncowy obraz po usunieciu cienia (H, W, 3) uint8 w formacie BGR,
            - timings: slownik logow czasowych z wpisem "ratio".
    """
    timings = {} if timings is None else dict(timings)

    t0 = time.perf_counter()
    orig_f = img_bgr.astype(np.float32)
    V_orig = np.max(orig_f, axis=2)

    raw_gain = float(thresholds["v_bg"]) / np.maximum(V_orig, 1.0)
    raw_gain = np.clip(raw_gain, 1.0, float(params["MAX_GAIN"]))
    gain_map = 1.0 + alpha * (raw_gain - 1.0)

    corr_bgr = orig_f * gain_map[:, :, None]

    chroma_strength = float(params["CHROMA_STRENGTH"])
    if chroma_strength > 0.0:
        lum_corr = np.mean(corr_bgr, axis=2, keepdims=True)
        bg_bgr = thresholds["bg_bgr"]
        bg_norm = bg_bgr / max(float(np.mean(bg_bgr)), 1.0)
        neutral_bgr = lum_corr * bg_norm[None, None, :]
        bleed_w = np.clip((gain_map - 1.0) / 0.4, 0.0, 1.0)[:, :, None] * chroma_strength
        corr_bgr = corr_bgr * (1.0 - bleed_w) + neutral_bgr * bleed_w

    res_bgr = np.clip(corr_bgr, 0, 255).astype(np.uint8)
    timings["ratio"] = time.perf_counter() - t0

    diff_x10 = np.clip(cv2.absdiff(res_bgr, img_bgr).astype(np.uint16) * 10, 0, 255).astype(np.uint8)
    stage_img = res_bgr

    data = {
        "res_bgr": res_bgr,
        "gain_map": gain_map,
        "diff_x10": diff_x10,
    }
    return data, stage_img, timings


def format_diagnostics(timings, thresholds, backend=""):
    """!
    @brief Formatuje czytelny raport logow czasowych oraz wyznaczonych progow adaptacyjnych.

    @param timings Slownik czasow wykonania poszczegolnych etapow (w sekundach).
    @param thresholds Slownik statystyk tla i progow ze step_histogram_thresholds().
    @param backend Opcjonalna nazwa wykorzystanego urzadzenia/backendu Mean Shift.
    @return Sformatowany ciag tekstowy gotowy do wypisania w konsoli, notebooku lub GUI.
    """
    lines = []
    if backend:
        lines.append(f"Backend Mean Shift          : {backend}")
    for key, val in timings.items():
        lines.append(f"{key:<27} : {val:.3f} s")

    lines.append("")
    lines.append(
        f"Dominanta V tla: {thresholds['v_bg']}, sigma (prawy ogon): {thresholds['sigma_v']:.2f}"
    )
    lines.append(
        f"Seed (pojedynczy cien): V < {thresholds['v_strong_high']:.1f}, "
        f"V >= {thresholds['V_STRONG_LOW']}, C <= {thresholds['C_STRONG_MAX']:.1f}"
    )
    lines.append(
        f"Weak (podwojny cien)  : V < {thresholds['v_weak_high']:.1f}, "
        f"V >= {thresholds['V_WEAK_LOW']}, C <= {thresholds['C_WEAK_MAX']:.1f}"
    )
    return "\n".join(lines)


def run_pipeline(img_bgr, params=None, cl_state=None, use_opencl=True, kernel_path="meanShift.cl"):
    """!
    @brief Uruchamia kompletny 6-etapowy potok usuwania cienia i zwraca wszystkie wyniki posrednie.
    @details Wywoluje po kolei wszystkie funkcje etapowe, gromadzac obrazy wynikowe po kazdym
    kroku, dane posrednie oraz laczne logi czasowe.

    @param img_bgr Obraz wejsciowy (H, W, 3) uint8 w formacie BGR.
    @param params Slownik parametrow (jesli None, uzywany jest preset "bezpieczny").
    @param cl_state Opcjonalny stan OpenCL z init_opencl_meanshift() (unika rekompilacji miedzy zdjeciami).
    @param use_opencl Jesli True, uzywa OpenCL dla Mean Shifta z fallbackiem na CPU.
    @param kernel_path Sciezka do pliku meanShift.cl.
    @return Slownik wynikowy z kluczami:
            - "result_bgr": koncowy obraz po usunieciu cienia (BGR uint8),
            - "stage_images": slownik obrazow podgladowych BGR po kazdym z 6 etapow,
            - "stages": slownik surowych wynikow z kazdego etapu,
            - "timings": slownik czasow wykonania poszczegolnych etapow i "RAZEM",
            - "backend": informacja o uzytym backendzie Mean Shift,
            - "diagnostics": gotowy raport tekstowy z czasami i progami.
    """
    active_params = get_params("bezpieczny") if params is None else params
    timings = {}
    t_total_start = time.perf_counter()

    ms_data, img_stage1, timings = step_mean_shift(
        img_bgr,
        active_params,
        cl_state=cl_state,
        use_opencl=use_opencl,
        kernel_path=kernel_path,
        timings=timings,
    )

    feat_data, img_stage2, timings = step_extract_features(
        ms_data["img_ms"],
        timings=timings,
    )

    thresh_data, img_stage3, timings = step_histogram_thresholds(
        img_bgr,
        feat_data["V_ms"],
        feat_data["C_ms"],
        feat_data["grad_mag"],
        active_params,
        timings=timings,
    )

    obj_data, img_stage4, timings = step_object_mask(
        feat_data["V_ms"],
        feat_data["C_ms"],
        feat_data["grad_mag"],
        thresh_data,
        timings=timings,
    )

    shadow_data, img_stage5, timings = step_shadow_mask(
        feat_data["V_ms"],
        feat_data["C_ms"],
        feat_data["grad_mag"],
        obj_data["maska_obiektow"],
        thresh_data,
        active_params,
        timings=timings,
    )

    res_data, img_stage6, timings = step_remove_shadow(
        img_bgr,
        shadow_data["alpha"],
        thresh_data,
        active_params,
        timings=timings,
    )

    timings["RAZEM"] = time.perf_counter() - t_total_start

    stage_images = {
        "1_mean_shift": img_stage1,
        "2_kolory": img_stage2,
        "3_progi_histogram": img_stage3,
        "4_maska_obiektow": img_stage4,
        "5_maska_cienia": img_stage5,
        "6_wynik": img_stage6,
    }

    stages = {
        "mean_shift": ms_data,
        "features": feat_data,
        "thresholds": thresh_data,
        "objects": obj_data,
        "shadow": shadow_data,
        "removal": res_data,
    }

    diagnostics = format_diagnostics(timings, thresh_data, backend=ms_data["backend"])

    return {
        "result_bgr": res_data["res_bgr"],
        "stage_images": stage_images,
        "stages": stages,
        "timings": timings,
        "backend": ms_data["backend"],
        "diagnostics": diagnostics,
    }
