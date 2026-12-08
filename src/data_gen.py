"""Create deterministic synthetic exam records for the benchmark."""

import csv
import math
from pathlib import Path


class _StableRandom:
    """Small Park-Miller generator for reproducible data across runtimes."""

    def __init__(self, seed=42):
        self.seed = seed

    def uniform(self):
        self.seed = (self.seed * 48271) % 2147483647
        return self.seed / 2147483647

    def normal(self, mean=0.0, sd=1.0):
        u1 = 1.0 - self.uniform()
        u2 = 1.0 - self.uniform()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return mean + sd * z


def _clip(value, lower, upper):
    return max(lower, min(upper, value))


def generate_historical_data(students_per_cohort=500, cohort_years=(2022, 2023, 2024, 2025), seed=42):
    """Return synthetic student records with a modest year-to-year shift."""
    rng = _StableRandom(seed)
    records = []
    first_year = min(cohort_years)

    for year in cohort_years:
        for i in range(1, students_per_cohort + 1):
            study_hours = round(_clip(rng.normal(4.5, 2.0), 0, 12), 1)
            attendance = round(_clip(rng.normal(82, 12), 40, 100), 1)
            previous = round(_clip(rng.normal(65, 15), 0, 100), 1)
            assignment = round(_clip(
                0.35 * previous
                + 0.20 * (study_hours / 12 * 100)
                + 0.20 * attendance
                + 0.25 * rng.normal(65, 15)
                + rng.normal(0, 8),
                0, 100,
            ), 1)
            participation = round(_clip(rng.normal(65, 15), 0, 100), 1)
            missed = int(_clip(round((100 - attendance) / 2.5 + rng.normal(0, 2)), 0, 30))
            year_effect = (year - first_year) * 0.5
            exam = round(_clip(
                0.25 * previous
                + 0.25 * assignment
                + 0.15 * participation
                + 2.0 * study_hours
                + 0.15 * attendance
                - 0.15 * missed
                + year_effect
                + rng.normal(0, 6),
                0, 100,
            ), 1)
            records.append({
                "student_id": f"{year}_ST{i:04d}",
                "cohort_year": year,
                "study_hours": study_hours,
                "attendance_rate": attendance,
                "previous_score": previous,
                "assignment_score": assignment,
                "participation_score": participation,
                "missed_classes": missed,
                "exam_score": exam,
            })
    return records


def save_historical_data(records, path=None):
    """Save generated rows under data/raw and return the resulting path."""
    project_root = Path(__file__).resolve().parents[1]
    output = Path(path) if path else project_root / "data" / "raw" / "synthetic_exam_data.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(records[0])
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    return output


if __name__ == "__main__":
    target = save_historical_data(generate_historical_data())
    print(f"Generated 2,000 synthetic records: {target}")
