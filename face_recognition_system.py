#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sistema de reconhecimento facial em tempo real.
Usa OpenCV para captura de vídeo e a biblioteca face_recognition para codificação e comparação.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import face_recognition
import numpy as np

# ---------------------------------------------------------------------------
# Caminhos e constantes
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
UNKNOWN_FACES_DIR = BASE_DIR / "unknown_faces"

# Extensões aceites para imagens conhecidas
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Redimensionar frame para acelerar deteção (factor < 1 = mais rápido, menos preciso)
PROCESS_SCALE = 0.25

# Tolerância para comparação de faces (menor = mais estrito)
MATCH_TOLERANCE = 0.6

# Intervalo mínimo entre gravações automáticas de rostos desconhecidos (segundos)
UNKNOWN_SAVE_COOLDOWN_SEC = 3.0

# Se True, guarda automaticamente recortes de faces não reconhecidas (com cooldown).
# Por defeito use a tecla U para guardar manualmente e evitar muitos ficheiros.
AUTO_SAVE_UNKNOWN_FACES = False


def ensure_directories() -> None:
    """Garante que as pastas necessárias existem."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    UNKNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)


def load_known_faces() -> tuple[list[np.ndarray], list[str]]:
    """
    Carrega todas as imagens do dataset, codifica as faces e devolve encodings e nomes.
    O nome da pessoa é o nome do ficheiro sem extensão (ex.: maria.jpg -> maria).
    """
    known_encodings: list[np.ndarray] = []
    known_names: list[str] = []

    if not DATASET_DIR.is_dir():
        print(f"Erro: pasta do dataset não encontrada: {DATASET_DIR}")
        return known_encodings, known_names

    files = sorted(
        f
        for f in DATASET_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not files:
        print(
            f"Aviso: nenhuma imagem encontrada em {DATASET_DIR}. "
            "Adicione fotos (.jpg, .png, etc.) com uma face visível por ficheiro."
        )
        return known_encodings, known_names

    for image_path in files:
        try:
            image = face_recognition.load_image_file(str(image_path))
        except Exception as exc:  # noqa: BLE001 — queremos reportar qualquer falha de I/O
            print(f"Erro ao ler {image_path.name}: {exc}")
            continue

        encodings = face_recognition.face_encodings(image)
        if not encodings:
            print(
                f"Aviso: nenhuma face detetada na imagem '{image_path.name}'. "
                "Esta imagem será ignorada."
            )
            continue

        if len(encodings) > 1:
            print(
                f"Aviso: várias faces em '{image_path.name}'. "
                "A usar apenas a primeira face detetada."
            )

        known_encodings.append(encodings[0])
        known_names.append(image_path.stem)

    print(f"Carregadas {len(known_names)} face(s) conhecida(s): {', '.join(known_names) or '(nenhuma)'}")
    return known_encodings, known_names


def reload_known_faces() -> tuple[list[np.ndarray], list[str]]:
    """Recarrega encodings do disco (útil após adicionar nova face)."""
    return load_known_faces()


def draw_label(
    frame: np.ndarray,
    top: int,
    right: int,
    bottom: int,
    left: int,
    label: str,
    color: tuple[int, int, int],
) -> None:
    """Desenha retângulo e texto acima da face (OpenCV usa BGR)."""
    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
    # Fundo para o texto ficar legível
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    y_text = max(top - 10, th + 10)
    cv2.rectangle(
        frame,
        (left, y_text - th - baseline - 4),
        (left + tw + 4, y_text + baseline),
        color,
        -1,
    )
    cv2.putText(
        frame,
        label,
        (left + 2, y_text - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def save_unknown_face(frame_rgb: np.ndarray, location: tuple[int, int, int, int]) -> Path:
    """Guarda o recorte de uma face desconhecida em unknown_faces/."""
    top, right, bottom, left = location
    pad = 20
    h, w = frame_rgb.shape[:2]
    top = max(0, top - pad)
    left = max(0, left - pad)
    bottom = min(h, bottom + pad)
    right = min(w, right + pad)
    crop_bgr = cv2.cvtColor(frame_rgb[top:bottom, left:right], cv2.COLOR_RGB2BGR)
    filename = UNKNOWN_FACES_DIR / f"unknown_{int(time.time() * 1000)}.jpg"
    cv2.imwrite(str(filename), crop_bgr)
    return filename


def add_face_from_frame(
    frame_bgr: np.ndarray,
    locations: list[tuple[int, int, int, int]],
    name: str,
) -> bool:
    """
    Guarda o frame atual (ou recorte da maior face) como nova entrada no dataset.
    O nome deve ser seguro para nome de ficheiro.
    """
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip())
    if not safe:
        print("Nome inválido.")
        return False

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if locations:
        # Maior face por área
        def area(loc: tuple[int, int, int, int]) -> int:
            t, r, b, l = loc
            return (r - l) * (b - t)

        best = max(locations, key=area)
        top, right, bottom, left = best
        pad = 30
        h, w = rgb.shape[:2]
        top = max(0, top - pad)
        left = max(0, left - pad)
        bottom = min(h, bottom + pad)
        right = min(w, right + pad)
        crop = rgb[top:bottom, left:right]
    else:
        print("Nenhuma face detetada no frame atual — a guardar imagem completa.")
        crop = rgb

    out_path = DATASET_DIR / f"{safe}.jpg"
    try:
        cv2.imwrite(str(out_path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        print(f"Nova face guardada: {out_path}")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"Erro ao guardar imagem: {exc}")
        return False


def run() -> None:
    ensure_directories()
    known_encodings, known_names = load_known_faces()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erro: não foi possível abrir a webcam (índice 0).")
        print("Verifique se a câmara está ligada e não está a ser usada por outra aplicação.")
        sys.exit(1)

    # Opcional: reduzir resolução para melhor desempenho
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    fps_smooth = 0.0
    last_unknown_save_time = 0.0

    print("\nControles:")
    print("  Q — sair")
    print("  R — recarregar faces do dataset")
    print("  A — modo adicionar face (escreva o nome na consola e prima Enter)")
    print("  U — guardar face desconhecida atual (recorte da 1.ª face)")
    if AUTO_SAVE_UNKNOWN_FACES:
        print("  (Auto-save de desconhecidos: ATIVO — ver constante no código)")
    print("\nIniciando vídeo…\n")

    while True:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok or frame is None:
            print("Aviso: falha ao ler frame da webcam.")
            time.sleep(0.05)
            continue

        # Processamento em escala reduzida (face_recognition espera RGB)
        small = cv2.resize(frame, (0, 0), fx=PROCESS_SCALE, fy=PROCESS_SCALE)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small, model="hog")
        face_encodings = (
            face_recognition.face_encodings(rgb_small, face_locations)
            if face_locations
            else []
        )

        # Mensagem quando não há faces no frame (requisito: tratamento explícito)
        status_msg = ""
        if not face_locations:
            status_msg = "Nenhuma face detetada"

        # Converter localizações de volta ao tamanho original
        scale = 1.0 / PROCESS_SCALE
        full_locations: list[tuple[int, int, int, int]] = []
        for top, right, bottom, left in face_locations:
            full_locations.append(
                (
                    int(top * scale),
                    int(right * scale),
                    int(bottom * scale),
                    int(left * scale),
                )
            )

        rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        first_unknown_box: Optional[Tuple[int, int, int, int]] = None

        for encoding, (top, right, bottom, left) in zip(face_encodings, full_locations):
            name = "Desconhecido"
            color = (0, 0, 255)  # vermelho BGR

            if known_encodings:
                distances = face_recognition.face_distance(known_encodings, encoding)
                best_idx = int(np.argmin(distances))
                best_dist = float(distances[best_idx])
                if best_dist <= MATCH_TOLERANCE:
                    name = known_names[best_idx]
                    color = (0, 200, 0)  # verde

            if name == "Desconhecido" and first_unknown_box is None:
                first_unknown_box = (top, right, bottom, left)

            draw_label(frame, top, right, bottom, left, name, color)

        # Opcional: uma gravação automática por intervalo, só para a primeira face desconhecida no frame
        if (
            AUTO_SAVE_UNKNOWN_FACES
            and first_unknown_box is not None
            and (time.time() - last_unknown_save_time) >= UNKNOWN_SAVE_COOLDOWN_SEC
        ):
            try:
                fp = save_unknown_face(rgb_full, first_unknown_box)
                last_unknown_save_time = time.time()
                print(f"Rosto desconhecido guardado (auto): {fp}")
            except Exception as exc:  # noqa: BLE001
                print(f"Falha ao guardar rosto desconhecido: {exc}")

        # FPS suavizado (bonus)
        dt = time.perf_counter() - t0
        if dt > 0:
            inst_fps = 1.0 / dt
            fps_smooth = 0.9 * fps_smooth + 0.1 * inst_fps if fps_smooth > 0 else inst_fps

        cv2.putText(
            frame,
            f"FPS: {fps_smooth:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if status_msg:
            cv2.putText(
                frame,
                status_msg,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 165, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow("Reconhecimento facial", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == ord("Q"):
            break
        if key == ord("r") or key == ord("R"):
            known_encodings, known_names = reload_known_faces()
        if key == ord("a") or key == ord("A"):
            new_name = input("Nome da pessoa (ficheiro sem extensão): ").strip()
            if new_name:
                ok2, frame2 = cap.read()
                if ok2 and frame2 is not None:
                    small2 = cv2.resize(frame2, (0, 0), fx=PROCESS_SCALE, fy=PROCESS_SCALE)
                    rgb_s2 = cv2.cvtColor(small2, cv2.COLOR_BGR2RGB)
                    locs2 = face_recognition.face_locations(rgb_s2, model="hog")
                    scale2 = 1.0 / PROCESS_SCALE
                    full_locs2 = [
                        (
                            int(t * scale2),
                            int(r * scale2),
                            int(b * scale2),
                            int(l * scale2),
                        )
                        for t, r, b, l in locs2
                    ]
                    if add_face_from_frame(frame2, full_locs2, new_name):
                        known_encodings, known_names = reload_known_faces()
        if key == ord("u") or key == ord("U"):
            if full_locations:
                try:
                    # Guarda a primeira face detetada como “desconhecida” para arquivo manual
                    t, r, b, l = full_locations[0]
                    fp = save_unknown_face(rgb_full, (t, r, b, l))
                    print(f"Guardado manualmente: {fp}")
                except Exception as exc:  # noqa: BLE001
                    print(f"Erro ao guardar: {exc}")
            else:
                print("Tecla U: nenhuma face no frame para guardar.")

    cap.release()
    cv2.destroyAllWindows()
    print("Aplicação terminada.")


if __name__ == "__main__":
    run()
