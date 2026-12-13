import csv
import math
import statistics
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


def _linear_quantile(sorted_values: list[float], probability: float) -> float:
    position = (len(sorted_values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] + (
        sorted_values[upper] - sorted_values[lower]
    ) * fraction


def descriptive_whoraT_by_city() -> None:
    city_files = sorted(
        path
        for path in DATA_PATH.parent.glob("*.csv")
        if path.name != LABELS_PATH.name
    )
    if not city_files:
        raise SystemExit(f"No se encontraron bases de ciudades en {DATA_PATH.parent}")

    print("Estadísticas no ponderadas de whoraT (horas)")
    print("| Ciudad | n válido | Vacíos (%) | Media | DE | Mediana | Q1-Q3 | Rango |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")

    for path in city_files:
        values: list[float] = []
        missing = 0
        with path.open(encoding="cp1252", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            if "whoraT" not in (reader.fieldnames or []):
                raise ValueError(f"No se encontró whoraT en {path.name}")

            for line_number, row in enumerate(reader, start=2):
                raw_value = (row.get("whoraT") or "").strip()
                if not raw_value:
                    missing += 1
                    continue
                try:
                    value = float(raw_value)
                except ValueError as error:
                    raise ValueError(
                        f"Valor no numérico en {path.name}, línea "
                        f"{line_number}: {raw_value!r}"
                    ) from error
                if not math.isfinite(value):
                    raise ValueError(
                        f"Valor no finito en {path.name}, línea {line_number}"
                    )
                values.append(value)

        if not values:
            raise ValueError(f"No hay valores válidos de whoraT en {path.name}")

        values.sort()
        row_count = len(values) + missing
        missing_percent = missing / row_count * 100
        standard_deviation = statistics.stdev(values) if len(values) > 1 else 0.0
        q1 = _linear_quantile(values, 0.25)
        q3 = _linear_quantile(values, 0.75)
        print(
            f"| {path.stem} | {len(values)} | {missing_percent:.2f} "
            f"| {statistics.mean(values):.2f} | {standard_deviation:.2f} "
            f"| {statistics.median(values):.2f} | {q1:.2f}-{q3:.2f} "
            f"| {values[0]:g}-{values[-1]:g} |"
        )


if __name__ == "__main__":
    main()
    descriptive_whoraT_by_city()
