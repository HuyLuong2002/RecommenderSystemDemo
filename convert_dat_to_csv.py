import os
import csv


def convert_file(dat_path, csv_path, header=None, sep="::"):
    if os.path.exists(csv_path):
        print(f"Skipping existing {csv_path}")
        return

    print(f"Converting {dat_path} -> {csv_path}")
    # If header provided, use streaming write with that header
    if header is not None:
        with open(dat_path, "r", encoding="latin-1") as fin, open(
            csv_path, "w", newline="", encoding="utf-8"
        ) as fout:
            writer = csv.writer(fout)
            writer.writerow(header)
            for line in fin:
                parts = line.rstrip("\n").split(sep)
                writer.writerow(parts)
        return

    # Otherwise infer number of columns from first non-empty line
    with open(dat_path, "r", encoding="latin-1") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            parts = line.split(sep)
            ncols = len(parts)
            break

    header = [f"col{i+1}" for i in range(ncols)]
    with open(dat_path, "r", encoding="latin-1") as fin, open(
        csv_path, "w", newline="", encoding="utf-8"
    ) as fout:
        writer = csv.writer(fout)
        writer.writerow(header)
        for line in fin:
            parts = line.rstrip("\n").split(sep)
            # pad if needed
            if len(parts) < ncols:
                parts += [""] * (ncols - len(parts))
            writer.writerow(parts)


def convert_all(data_root="data"):
    if not os.path.isdir(data_root):
        raise FileNotFoundError(f"Data directory not found: {data_root}")

    for root, dirs, files in os.walk(data_root):
        for f in files:
            if not f.lower().endswith(".dat"):
                continue
            dat_path = os.path.join(root, f)
            csv_name = f[:-4] + ".csv"
            csv_path = os.path.join(root, csv_name)

            fname = f.lower()
            if "ratings" in fname:
                header = ["userId", "movieId", "rating", "timestamp"]
            elif "movies" in fname:
                header = ["movieId", "title", "genres"]
            elif "tags" in fname:
                header = ["userId", "movieId", "tag", "timestamp"]
            else:
                header = None

            convert_file(dat_path, csv_path, header=header)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert MovieLens .dat files to .csv")
    parser.add_argument("--data-dir", default="data", help="Root data directory")
    args = parser.parse_args()

    convert_all(args.data_dir)
