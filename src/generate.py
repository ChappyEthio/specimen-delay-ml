"""Generate synthetic lab-specimen shipment events.

Each event is one specimen sent from a health facility to a reference lab.
The label `late` is 1 when delivery took more than 24 hours.

Send to Kafka:   python -m src.generate --kafka localhost:9092 --n 20000
Write to a file: python -m src.generate --out data/events.jsonl --n 20000
"""
import argparse
import json
import math
import random
from datetime import datetime, timedelta
from pathlib import Path

SAMPLE_TYPES = ["sputum", "blood", "urine", "swab"]
COURIERS = ["motorbike", "car", "public_transport"]
TOPIC = "specimen-events"


def make_facilities(rng, n=99):
    return [
        {
            "facility_id": f"F{i:03d}",
            "distance_km": round(rng.uniform(5, 400), 1),
            "rural": rng.random() < 0.6,
        }
        for i in range(n)
    ]


def make_event(rng, facility, start):
    collected_at = start + timedelta(minutes=rng.randint(0, 60 * 24 * 330))
    courier = rng.choices(COURIERS, weights=[0.5, 0.3, 0.2])[0]
    rain_mm = round(max(0.0, rng.gauss(2, 6)), 1)
    backlog = rng.randint(0, 40)

    # Hidden "true" delivery time in hours. The model has to learn this shape.
    speed = {"motorbike": 45, "car": 60, "public_transport": 30}[courier]
    hours = facility["distance_km"] / speed
    hours += 0.4 * backlog
    hours += 0.8 * rain_mm if facility["rural"] else 0.2 * rain_mm
    if collected_at.weekday() >= 5:  # weekend pickups wait
        hours += 18
    if collected_at.hour >= 16:  # missed the same-day courier
        hours += 12
    hours += rng.gauss(0, 4)

    return {
        "specimen_id": f"S{rng.getrandbits(40):010x}",
        "facility_id": facility["facility_id"],
        "distance_km": facility["distance_km"],
        "rural": int(facility["rural"]),
        "sample_type": rng.choice(SAMPLE_TYPES),
        "courier": courier,
        "rain_mm": rain_mm,
        "backlog": backlog,
        "collected_at": collected_at.isoformat(timespec="minutes"),
        "delivery_hours": round(max(0.5, hours), 2),
        "late": int(hours > 24),
    }


def generate(n, seed=42):
    rng = random.Random(seed)
    facilities = make_facilities(rng)
    start = datetime(2026, 1, 1)
    for _ in range(n):
        yield make_event(rng, rng.choice(facilities), start)


def to_file(events, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
            count += 1
    return count


def to_kafka(events, bootstrap):
    from kafka import KafkaProducer

    producer = KafkaProducer(
        bootstrap_servers=bootstrap,
        key_serializer=str.encode,
        value_serializer=lambda v: json.dumps(v).encode(),
    )
    count = 0
    for e in events:
        producer.send(TOPIC, key=e["facility_id"], value=e)
        count += 1
    producer.flush()
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--seed", type=int, default=42)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--kafka", help="Kafka bootstrap server, e.g. localhost:9092")
    target.add_argument("--out", help="Path of a JSON Lines file to write")
    args = p.parse_args()

    events = generate(args.n, args.seed)
    if args.kafka:
        count = to_kafka(events, args.kafka)
        print(f"Sent {count} events to Kafka topic '{TOPIC}'")
    else:
        count = to_file(events, args.out)
        print(f"Wrote {count} events to {args.out}")


if __name__ == "__main__":
    main()
