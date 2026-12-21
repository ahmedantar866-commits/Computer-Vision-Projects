from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from src.lanes import HoughLaneDetector, generate_road_frames
from src.sports_view import SportsTacticalTracker, generate_broadcast_frames


def add_banner(img_bgr: np.ndarray, title: str) -> np.ndarray:
    out = cv2.resize(img_bgr, (640, 420))
    cv2.rectangle(out, (0, 0), (640, 40), (16, 16, 16), -1)
    cv2.putText(out, title, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)
    return out


def main():
    parser = argparse.ArgumentParser(description="Hough Lane Detector & Sports Bird's-Eye View")
    parser.add_argument("--make-demo", action="store_true", help="Generate comparison PNGs and animated demo GIF")
    args = parser.parse_args()

    Path("assets").mkdir(exist_ok=True)

    # 1. Highway lane detection sequence
    road_frames = generate_road_frames(20)
    lane_det = HoughLaneDetector(history_len=5)
    lane_vis_list = []
    offsets = []
    for fr in road_frames:
        vis, off = lane_det.detect(fr)
        lane_vis_list.append(vis)
        offsets.append(off)

    lane_comp = np.hstack([cv2.resize(road_frames[5], (320, 210)), cv2.resize(lane_vis_list[5], (320, 210))])
    cv2.imwrite("assets/lanes_output.png", lane_comp)
    print(f"Lane detection complete | Offset range: {min(offsets):+.2f}m to {max(offsets):+.2f}m")

    # 2. Sports broadcast -> Bird's-Eye View tactical radar
    bcast_frames = generate_broadcast_frames(20)
    tracker = SportsTacticalTracker()
    sports_vis_list = []
    last_counts = {}
    for fr in bcast_frames:
        comp, counts = tracker.process_frame(fr)
        sports_vis_list.append(comp)
        last_counts = counts

    cv2.imwrite("assets/sports_bev.png", sports_vis_list[-1])
    print(f"Sports Bird's-Eye View complete | Final counts: {last_counts}")

    if args.make_demo:
        pil_frames = []
        for idx, vis in enumerate(lane_vis_list):
            fr = add_banner(vis, f"1. Canny + Hough Lane Tracking ({idx + 1}/20)")
            pil_frames.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        for idx, vis in enumerate(sports_vis_list):
            fr = add_banner(vis, f"2. Sports Homography -> Bird's-Eye Radar ({idx + 1}/20)")
            pil_frames.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))

        pil_frames[0].save("assets/demo.gif", save_all=True, append_images=pil_frames[1:], duration=120, loop=0)
        print("Generated assets/lanes_output.png, assets/sports_bev.png, and assets/demo.gif successfully.")


if __name__ == "__main__":
    main()
