"""Regenerate the benchmark's fixed-seed synthetic cohort dataset."""

from src.data_gen import generate_historical_data, save_historical_data


if __name__ == "__main__":
    output = save_historical_data(generate_historical_data())
    print(f"Generated 2,000 synthetic records: {output}")
