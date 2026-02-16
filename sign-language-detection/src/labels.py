def load_labels(path: str):
    # labels.txt lines are like: "0 Hello"
    labels = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # split only once to keep label text intact
            parts = line.split(" ", 1)
            labels.append(parts[1] if len(parts) > 1 else parts[0])
    return labels