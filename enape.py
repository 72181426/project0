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
PDF_PATH = Path(__file__).resolve().parent / "analisis_whoraT_por_ciudad.pdf"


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


def _create_whoraT_pdf(rows: list[list[str]]) -> None:
    import matplotlib.pyplot as plt

    column_labels = [
        "Ciudad",
        "n válido",
        "Vacíos (%)",
        "Media",
        "DE",
        "Mediana",
        "Q1-Q3",
        "Rango",
    ]
    figure, axis = plt.subplots(figsize=(11.7, 8.3))
    axis.axis("off")
    figure.suptitle(
        "Análisis descriptivo de whoraT por ciudad",
        fontsize=15,
        fontweight="bold",
        y=0.97,
    )
    table = axis.table(
        cellText=rows,
        colLabels=column_labels,
        cellLoc="center",
        colLoc="center",
        colWidths=[0.20, 0.08, 0.10, 0.09, 0.09, 0.10, 0.19, 0.15],
        bbox=[0.015, 0.13, 0.97, 0.80],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)

    for (row_index, _), cell in table.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if row_index == 0:
            cell.set_facecolor("#1F4E78")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("#EAF2F8" if row_index % 2 == 0 else "white")

    figure.text(
        0.02,
        0.055,
        "Fuente: EPEN 2026, Trimestre 3. Estadísticas no ponderadas; vacíos excluidos. "
        "Q1 y Q3 calculados por interpolación lineal.",
        fontsize=8,
    )
    figure.savefig(PDF_PATH, format="pdf")
    plt.close(figure)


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

    table_rows: list[list[str]] = []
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
        row = [
            path.stem,
            str(len(values)),
            f"{missing_percent:.2f}",
            f"{statistics.mean(values):.2f}",
            f"{standard_deviation:.2f}",
            f"{statistics.median(values):.2f}",
            f"{q1:.2f}-{q3:.2f}",
            f"{values[0]:g}-{values[-1]:g}",
        ]
        table_rows.append(row)
        print(
            "| " + " | ".join(row) + " |"
        )

    _create_whoraT_pdf(table_rows)
    print(f"\nPDF creado en: {PDF_PATH}")

if __name__ == "__main__":
    main()
    descriptive_whoraT_by_city()
