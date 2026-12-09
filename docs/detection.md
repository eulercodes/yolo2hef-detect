# Detection specifics

- Start from `yolov8n/s/m.pt` or `yolo11n/s/m.pt`. For reference, the Model Zoo lists YOLOv8 and YOLO11 detectors for Hailo-8, 8L, 10H, 15H and 15L (`docs/PUBLIC_MODELS.rst`, Object Detection row).
- Head contract the pipeline expects (verified against the Ultralytics Hailo exporter's documented outputs): per stride a box branch with `4*reg_max = 64` channels and a class branch with `nc` channels, so 6 end nodes. Class convs get a compiled sigmoid (`change_output_activation(..., sigmoid)`).
- `nms.mode: packed` output tensor name: `<name>/yolov8_nms_postprocess`. The Ultralytics-measured shape for COCO is `(80, 5, 100)` (classes x attributes x boxes); the raw flat buffer HailoRT gives you is the count-prefixed per-class layout described in section 4, and `post.parse_nms_by_class` handles both that and a per-class list.
- `nms.mode: unpacked` gives `post.py` full control (`--conf`, `--iou` at runtime, no 100-per-class cap).
