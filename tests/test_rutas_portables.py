"""Los artefactos publicables no deben llevar rutas absolutas de la máquina."""

from pathlib import Path

from bermguard.io.artifacts import comando_portable, ruta_portable


def test_ruta_relativa_se_conserva_con_barra_normal() -> None:
    assert ruta_portable(Path("data") / "raw") == "data/raw"


def test_ruta_absoluta_dentro_de_la_base_se_relativiza(tmp_path: Path) -> None:
    assert ruta_portable(tmp_path / "output" / "video", base=tmp_path) == "output/video"


def test_ruta_absoluta_fuera_de_la_base_deja_solo_el_nombre(tmp_path: Path) -> None:
    fuera = tmp_path / "usuario" / "salida"
    assert ruta_portable(fuera, base=tmp_path / "repo") == "salida"


def test_comando_portable_limpia_argumentos_sueltos_y_con_igual(tmp_path: Path) -> None:
    argv = [
        str(tmp_path / "main.py"),
        "--input",
        str(tmp_path / "data" / "raw"),
        f"--output={tmp_path / 'output'}",
        "--method",
        "all",
    ]
    assert comando_portable(argv, base=tmp_path) == (
        "main.py --input data/raw --output=output --method all"
    )
