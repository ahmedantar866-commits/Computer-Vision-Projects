from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.parking import ParkingLotMonitor
from src.traffic import JunctionVehicleCounter, build_vehicle_classifier


def _build_base_scene(w: int, h: int, bays: list[tuple[int, int, int, int]], occupied_now: list[bool]) -> np.ndarray:
    frame = np.full((h, w, 3), (58, 62, 66), dtype=np.uint8)
    cv2.rectangle(frame, (0, 0), (w, 125), (72, 76, 80), -1)
    for bx, by, bw, bh in bays:
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (220, 220, 220), 2)
    for occ, (bx, by, bw, bh) in zip(occupied_now, bays):
        if occ:
            cv2.rectangle(frame, (bx + 14, by + 12), (bx + bw - 14, by + bh - 12), (185, 65, 55), -1)
            cv2.rectangle(frame, (bx + 24, by + 22), (bx + bw - 24, by + bh - 26), (40, 40, 40), -1)
            cv2.line(frame, (bx + 18, by + 40), (bx + bw - 18, by + 40), (235, 235, 235), 2)
    cv2.line(frame, (0, 128), (w, 128), (240, 240, 240), 2)
    for y_dash in range(145, h, 36):
        cv2.line(frame, (w // 2, y_dash), (w // 2, y_dash + 18), (200, 200, 200), 2)
    return frame


def generate_synthetic_scene_frames(
    n_frames: int = 55,
) -> tuple[list[np.ndarray], list[tuple[int, int, int, int]], np.ndarray]:
    """Simulate a fixed camera watching 4 top parking bays + 4 vehicles crossing the road line."""
    w, h = 640, 420
    bays = [(40 + i * 145, 25, 115, 85) for i in range(4)]
    empty_road = _build_base_scene(w, h, bays, [True, False, True, False])

    vehicles = [
        {"x": 150, "y": 140, "w": 46, "h": 34, "vy": 5, "color": (210, 80, 60)},   # car
        {"x": 240, "y": 136, "w": 58, "h": 52, "vy": 5, "color": (180, 140, 60)},  # truck
        {"x": 360, "y": 136, "w": 68, "h": 72, "vy": 5, "color": (50, 150, 230)},  # bus
        {"x": 490, "y": 145, "w": 32, "h": 28, "vy": 7, "color": (70, 210, 180)},  # motorcycle
    ]

    frames = []
    for t in range(n_frames):
        occupied_now = [True, t >= 20, True, t >= 34]
        frame = _build_base_scene(w, h, bays, occupied_now)
        for v in vehicles:
            vy_pos = v["y"] + t * v["vy"]
            if vy_pos >= h:
                continue
            cv2.rectangle(frame, (v["x"], vy_pos), (v["x"] + v["w"], vy_pos + v["h"]), v["color"], -1)
            cv2.rectangle(frame, (v["x"] + 6, vy_pos + 6), (v["x"] + v["w"] - 6, vy_pos + v["h"] - 8), (30, 30, 35), 2)
        frames.append(frame)
    return frames, bays, empty_road


def save_occupancy_chart(rates: list[float], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 3))
    plt.plot(rates, color="#1f77b4", linewidth=2)
    plt.ylim(-5, 105)
    plt.xlabel("Frame Index")
    plt.ylabel("Parking Occupancy (%)")
    plt.title("Smart Parking Occupancy Rate Over Time")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Smart City Traffic & Parking AI")
    parser.add_argument("--video", type=str, default=None, help="Optional path to fixed-camera video")
    parser.add_argument("--weights", type=str, default="weights/vehicle_cnn.pth")
    parser.add_argument("--make-demo", action="store_true", help="Run synthetic traffic+parking demo & save GIF")
    args = parser.parse_args()

    model = None
    w_path = Path(args.weights)
    if w_path.exists():
        import torch
        ckpt = torch.load(w_path, map_location="cpu", weights_only=True)
        model = build_vehicle_classifier(num_classes=ckpt["num_classes"], pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

    empty_road = None
    if args.video and Path(args.video).exists():
        cap = cv2.VideoCapture(args.video)
        frames = []
        while len(frames) < 120:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(cv2.resize(fr, (640, 420)))
        cap.release()
        bays = [(40 + i * 145, 25, 115, 85) for i in range(4)]
    else:
        frames, bays, empty_road = generate_synthetic_scene_frames(55)

    parking = ParkingLotMonitor(bays)
    counter = JunctionVehicleCounter(line_y=275)
    lr = -1.0
    if empty_road is not None:
        counter.warmup(empty_road, steps=10)
        lr = 0.001

    gif_frames = []
    for frame in frames:
        states, occ_rate = parking.update(frame)
        vis, _ = counter.process_frame(frame, model=model, learning_rate=lr)
        vis = parking.draw(vis, states)

        hud = f"Parking: {sum(states)}/{len(states)} ({occ_rate:.0f}%) | Crossed: {counter.total_crossed}"
        cv2.rectangle(vis, (0, 386), (640, 420), (15, 15, 15), -1)
        cv2.putText(vis, hud, (12, 409), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
        gif_frames.append(Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)))

    Path("assets").mkdir(exist_ok=True)
    save_occupancy_chart(parking.occupancy_log, Path("assets/occupancy_chart.png"))
    if args.make_demo or not args.video:
        gif_frames[0].save("assets/demo.gif", save_all=True, append_images=gif_frames[1:], duration=110, loop=0)
        print("Generated assets/demo.gif and assets/occupancy_chart.png")

    print(f"Final Occupancy: {parking.occupancy_log[-1]:.1f}% | Total Crossed: {counter.total_crossed} | Breakdown: {counter.counts}")


if __name__ == "__main__":
    main()
