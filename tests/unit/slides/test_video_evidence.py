from pathlib import Path

import cv2
import numpy as np

from lecturelog.infrastructure.slides.alignment.video_evidence import (
    VisualMatch,
    aggregate_temporal_runs,
    match_slide_to_frame,
)


def test_orb_homography_matches_synthetic_perspective_slide(tmp_path: Path) -> None:
    slide = np.full((480, 640), 255, dtype=np.uint8)
    lines = (
        "Dijkstra Shortest Paths",
        "Heap Extract-Min O(log V)",
        "Relax Edge (u,v) w>=0",
        "Bellman-Ford |V|-1 Passes",
        "DAG Topological Order",
        "Johnson Potential h(v)",
    )
    for index, text in enumerate(lines):
        cv2.putText(
            slide,
            text,
            (24, 48 + index * 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            0,
            2,
        )
    cv2.rectangle(slide, (420, 40), (610, 170), 0, 3)
    cv2.circle(slide, (520, 270), 65, 0, 3)
    triangle = np.array([[420, 440], [505, 360], [610, 450]], dtype=np.int32)
    cv2.polylines(slide, [triangle], True, 0, 3)
    cv2.line(slide, (420, 40), (610, 170), 0, 2)
    cv2.line(slide, (460, 220), (585, 315), 0, 2)
    cv2.circle(slide, (475, 105), 18, 0, -1)
    cv2.rectangle(slide, (545, 75), (585, 135), 0, -1)
    slide_path = tmp_path / "slide.png"
    cv2.imwrite(str(slide_path), slide)
    source = np.float32([[0, 0], [639, 0], [639, 479], [0, 479]])
    target = np.float32([[80, 60], [700, 20], [740, 530], [30, 560]])
    transform = cv2.getPerspectiveTransform(source, target)
    frame = cv2.warpPerspective(slide, transform, (800, 600))
    match = match_slide_to_frame(1, slide_path, frame, 12.0, min_inliers=8)
    assert match is not None
    assert match.inliers >= 8


def test_temporal_runs_reject_single_false_positive() -> None:
    matches = [
        VisualMatch(1, 1, 0.9, 20),
        VisualMatch(1, 4, 0.8, 18),
        VisualMatch(2, 20, 0.95, 30),
    ]
    runs = aggregate_temporal_runs(matches)
    assert [match.slide_num for match in runs] == [1]
