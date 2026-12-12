import csv
from pathlib import Path


DATA_PATH = (
    Path(__file__).resolve().parent
    / "EPEN_Ciudades_2026_T3"
    / "Lima Metropolitana.csv"
)
LABELS_PATH = DATA_PATH.with_name("etiquetas_variables.csv")


def main() -> None:
    with DATA_PATH.open(encoding="cp1252", newline="") as csv_file:
        variables = next(csv.reader(csv_file), [])

    if not variables:
        raise SystemExit(f"No se encontró el encabezado en {DATA_PATH}")

    with LABELS_PATH.open(encoding="utf-8-sig", newline="") as labels_file:
        labels = {
            row["variable"]: row["etiqueta"]
            for row in csv.DictReader(labels_file)
        }

    missing_labels = [variable for variable in variables if variable not in labels]
    if missing_labels:
        raise SystemExit(
            "Faltan etiquetas para estas variables: " + ", ".join(missing_labels)
        )

    print(f"Variables de Lima Metropolitana ({len(variables)}):")
    for variable in variables:
        print(f"{variable}: {labels[variable]}")


if __name__ == "__main__":
    main()